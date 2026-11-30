"""
trainer/main.py
===============
The trainer Space: carries out "Train a new model" from the website's Admin page on Hugging
Face hardware, so the team laptop doesn't have to be on.

It runs the same steps as scripts/train_worker.py, with the data kept in a PRIVATE dataset
repository instead of on a laptop:
  1. pull the training data (scripts/training_data.py),
  2. bring in the approved videos and keep their clean repetitions, then push the new clips
     back to the repository at once, so they are kept even if training fails,
  3. retrain (five models), then the report's test: each team member held out in turn
     (20 more runs); roughly 13 hours on the Space's 2 CPUs,
  4. publish the new model only if that average is at least as good as the live one's
     (in the model repository's model_info.json).

The web page shows only whether it is idle or working. Visiting it wakes the Space, and the
website does that when an admin queues a run.

Variables: SUPABASE_URL, CLOUDINARY_CLOUD_NAME, ETHSL_SPACE, ETHSL_MODEL_REPO, ETHSL_DATA_REPO.
Secrets:   SUPABASE_SECRET_KEY, CLOUDINARY_API_KEY, CLOUDINARY_API_SECRET, HF_TOKEN (write),
           and optionally TEAM_EMAILS (JSON: {"email": "first name"}).
"""

import json
import os
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from fastapi import FastAPI  # noqa: E402

import train_worker as tw  # noqa: E402
from src.local_env import need  # noqa: E402

SETTINGS = ["SUPABASE_URL", "SUPABASE_SECRET_KEY", "CLOUDINARY_CLOUD_NAME", "CLOUDINARY_API_KEY",
            "CLOUDINARY_API_SECRET", "ETHSL_SPACE", "ETHSL_MODEL_REPO", "ETHSL_DATA_REPO", "HF_TOKEN"]
STATE = {"status": "starting", "since": datetime.now(timezone.utc).isoformat(timespec="seconds"), "error": None}


def live_scores(api, model_repo: str) -> dict:
    """The live model's held-out score, from model_info.json in the model repository."""
    from huggingface_hub import hf_hub_download
    try:
        path = hf_hub_download(model_repo, "model_info.json", force_download=True, token=os.environ.get("HF_TOKEN"))
        info = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}
    return {"unseen_signer": info.get("test_accuracy"), "test_signer": info.get("test_signer"),
            "loso_top1": info.get("loso_top1"), "clips": info.get("clips")}


def cloud_steps(s: dict):
    from huggingface_hub import HfApi
    from publish_model import publish
    from src import contributions as contrib
    from src import retrain
    from sync_contributions import cloudinary_download, sync as sync_once
    from training_data import pull, push

    api = HfApi(token=s["HF_TOKEN"])
    remote = tw.make_remote(s["SUPABASE_URL"], s["SUPABASE_SECRET_KEY"])
    download = cloudinary_download(s)

    def sync():
        pull(api, s["ETHSL_DATA_REPO"], ROOT)                     # the latest data, every run
        team = os.environ.get("TEAM_EMAILS")
        if team:
            contrib.CONTRIB_DIR.mkdir(parents=True, exist_ok=True)
            (contrib.CONTRIB_DIR / "team_emails.json").write_text(team, encoding="utf-8")
        return sync_once(remote, download)

    def keep(upload_ids):
        videos, clips = tw.keep_clean(upload_ids)
        # Save the new clips (and any withdrawals) now, so they survive a failed training
        push(api, s["ETHSL_DATA_REPO"], ROOT, f"Website videos: {videos} added, {clips} repetitions", delete=True)
        return videos, clips

    return dict(
        sync=sync,
        keep=keep,
        train=lambda: retrain.run(loso=True),
        scores=lambda which: (retrain.scores(retrain.CANDIDATE_DIR) if which == "candidate"
                              else live_scores(api, s["ETHSL_MODEL_REPO"])),
        promote=lambda: None,                                     # nothing local to switch here
        data_clips=tw.count_clips,
        publish=lambda note: publish(api, s["ETHSL_MODEL_REPO"], retrain.CANDIDATE_DIR / "best_model.h5",
                                     note, s["ETHSL_SPACE"], results_dir=retrain.CANDIDATE_DIR),
    ), remote


def worker():
    try:
        s = need(*SETTINGS)
    except SystemExit as e:
        STATE.update(status="not set up", error=str(e))
        return
    try:
        steps, remote = cloud_steps(s)
        remote.fail_stuck()
    except Exception as e:
        STATE.update(status="error", error=str(e)[:300])
        return
    STATE.update(status="idle", error=None)
    while True:
        try:
            remote.heartbeat()
            run = remote.next_queued()
            if run and remote.claim(run["id"]):
                STATE.update(status="training", since=datetime.now(timezone.utc).isoformat(timespec="seconds"))
                result = tw.process(run, remote, **steps)
                STATE.update(status="idle", last_result=result)
                remote.heartbeat()
        except Exception:
            traceback.print_exc()
        time.sleep(tw.POLL_SECONDS)


app = FastAPI(title="EthSL trainer")
threading.Thread(target=worker, daemon=True).start()


@app.get("/")
def status():
    """Whether the trainer is idle or working; visiting it also wakes the Space."""
    return {"trainer": STATE["status"], "since": STATE["since"], "problem": STATE.get("error")}
