"""
scripts/train_worker.py
=======================
Runs on the team laptop and carries out "Train a new model" requests from the website's
Admin page. Training stays on this laptop: it uses data that must never be uploaded.

  python scripts/train_worker.py          # keep running; check for requests every 30 s
  python scripts/train_worker.py --once   # handle at most one waiting request, then stop

For each request it:
  1. brings in the videos admins approved (scripts/sync_contributions.py),
  2. keeps the repetitions the splitter didn't flag (an admin already watched the video)
     and adds them to the training data,
  3. retrains: five models, then the report's test (each team member held out in turn, 20 more
     runs; src/retrain.py with loso=True), about 2 hours on the laptop,
  4. compares the new model with the live one on that average, and makes it live only if it
     is at least as accurate (promote + scripts/publish_model.py),
reporting each step on the Admin page's Training tab.

Settings (.env, see .env.example): SUPABASE_URL, SUPABASE_SECRET_KEY, the three CLOUDINARY_*
values, ETHSL_SPACE and ETHSL_MODEL_REPO; and a Hugging Face login with write access.
"""

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src import contributions as contrib  # noqa: E402
from src.local_env import load_env, need  # noqa: E402

POLL_SECONDS = 30
STEP_EVERY = 20          # s between progress updates while training


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_remote(url: str, key: str):
    """sync_contributions.Supabase plus the training calls."""
    from sync_contributions import Supabase

    class Remote(Supabase):
        def heartbeat(self) -> None:
            r = self.http.post(f"{self.base}/training_worker", json={"id": 1, "last_seen": now()},
                               headers={"Prefer": "resolution=merge-duplicates"}, timeout=30)
            r.raise_for_status()

        def next_queued(self) -> Optional[dict]:
            rows = self._get("training_runs", {"status": "eq.queued", "order": "requested_at.asc", "limit": "1"})
            return rows[0] if rows else None

        def claim(self, run_id: str) -> bool:
            r = self.http.patch(f"{self.base}/training_runs", params={"id": f"eq.{run_id}", "status": "eq.queued"},
                                json={"status": "running", "started_at": now(), "step": "Starting"},
                                headers={"Prefer": "return=representation"}, timeout=30)
            r.raise_for_status()
            return bool(r.json())                      # empty: cancelled just now

        def update(self, run_id: str, **fields) -> None:
            r = self.http.patch(f"{self.base}/training_runs", params={"id": f"eq.{run_id}"}, json=fields, timeout=30)
            r.raise_for_status()

        def fail_stuck(self) -> None:
            """A run left 'running' means this laptop stopped mid-training."""
            r = self.http.patch(f"{self.base}/training_runs", params={"status": "eq.running"},
                                json={"status": "failed", "finished_at": now(),
                                      "message": "Training stopped before it finished (the trainer or the team laptop restarted). Please try again."},
                                timeout=30)
            r.raise_for_status()

    return Remote(url, key)


def count_clips(landmarks_dir: Path = ROOT / "data" / "landmarks") -> int:
    return sum(1 for _ in landmarks_dir.glob("*/*_kp.npy"))


def keep_clean(upload_ids: List[str], approve=contrib.approve, reject=contrib.reject, load=contrib.load):
    """Approve each upload's unflagged repetitions (reject it if none are clean). Returns (videos, clips)."""
    videos = clips = 0
    for uid in upload_ids:
        upload = load(uid)
        keep = [n for n, rep in enumerate(upload.reps, 1) if not rep.flags]
        if keep:
            approve(uid, keep)
            videos, clips = videos + 1, clips + len(keep)
        else:
            reject(uid)
    return videos, clips


LOSO_BASIS = "s01-s04"


def measure(sc: dict):
    """(accuracy, what it was measured on): the average with each team member held out in turn
    (the report's method). A single held-out member never decides: (None, None) without the average."""
    if sc.get("loso_top1") is not None:
        return sc["loso_top1"], LOSO_BASIS
    return None, None


def process(run: dict, remote, *, sync: Callable[[], dict], keep: Callable[[List[str]], tuple],
            train: Callable[[], Iterator[str]], scores: Callable[[str], Optional[dict]],
            promote: Callable[[], None], publish: Callable[[str], None], log=print,
            data_clips: Optional[Callable[[], int]] = None) -> str:
    """
    Carry out one claimed run; returns its final status. `data_clips` counts the clips in the
    training data: when it differs from the live model's count, clips brought in by an earlier,
    interrupted run are still waiting, so it trains even if this run added none.
    """
    rid = run["id"]
    try:
        remote.update(rid, step="Bringing in the approved videos")
        synced = sync()
        remote.update(rid, step="Keeping the clean repetitions")
        videos, clips = keep(synced.get("uploads", []))
        remote.update(rid, videos_added=videos, clips_added=clips)
        live_clips = (scores("live") or {}).get("clips")
        if clips == 0 and (data_clips is None or live_clips is None or data_clips() == live_clips):
            remote.update(rid, status="nothing_new", finished_at=now(), step=None,
                          message="No new approved videos with clean repetitions since the last training.")
            return "nothing_new"

        remote.update(rid, step="Training five models (about 30 minutes)")
        last = 0.0
        for line in train():
            log(line)
            if time.time() - last > STEP_EVERY:            # still alive, and the latest stage
                try:
                    if line.startswith(">>>"):
                        remote.update(rid, step=line.lstrip("> ").strip()[:200])
                    getattr(remote, "heartbeat", lambda: None)()
                except Exception as e:                     # a progress note is not worth hours of training
                    log(f"(could not report progress: {e})")
                last = time.time()

        remote.update(rid, step="Comparing with the live model")
        new, old = scores("candidate") or {}, scores("live") or {}
        (new_acc, basis), (old_acc, old_basis) = measure(new), measure(old)
        remote.update(rid, test_signer=basis, new_accuracy=new_acc, old_accuracy=old_acc)
        if new_acc is None:
            raise RuntimeError("The new model has no team-average score (each team member held out in turn).")
        comparable = old_acc is not None and old_basis == basis
        if comparable and new_acc < old_acc:
            remote.update(rid, status="kept_old", finished_at=now(), step=None, message=(
                "The new model recognised the held-out team members less well, so the current model stays live. "
                "The new videos stay in the training data for next time."))
            return "kept_old"

        remote.update(rid, step="Putting the new model live")
        promote()
        note = f"Trained from the Admin page: {videos} new video(s), {clips} repetitions"
        publish(note)
        remote.update(rid, status="published", finished_at=now(), step=None, message=(
            "The recognition server restarts with the new model; it is live within a few minutes."
            + ("" if comparable else " (The two scores were measured differently, so they aren't directly comparable.)")))
        return "published"
    except Exception as e:                              # report it on the Admin page, then keep serving
        remote.update(rid, status="failed", finished_at=now(), step=None, message=str(e)[:300])
        log(f"Run {rid} failed: {e}")
        return "failed"


def real_steps(settings: dict):
    """The real sync, keep, train, scores, promote and publish."""
    from huggingface_hub import HfApi
    from publish_model import publish as publish_model
    from src import retrain
    from sync_contributions import cloudinary_download, sync as sync_once

    remote_for_sync = make_remote(settings["SUPABASE_URL"], settings["SUPABASE_SECRET_KEY"])
    download = cloudinary_download(settings)
    api = HfApi()
    return dict(
        sync=lambda: sync_once(remote_for_sync, download),
        keep=keep_clean,
        train=lambda: retrain.run(loso=True),
        scores=lambda which: retrain.scores(retrain.CANDIDATE_DIR if which == "candidate" else retrain.LIVE_DIR),
        promote=lambda: retrain.promote(),
        data_clips=count_clips,
        publish=lambda note: publish_model(api, settings["ETHSL_MODEL_REPO"], retrain.LIVE_DIR / "best_model.h5",
                                           note, settings["ETHSL_SPACE"]),
    )


def main():
    ap = argparse.ArgumentParser(description="Carry out 'Train a new model' requests from the website")
    ap.add_argument("--once", action="store_true", help="handle at most one waiting request, then stop")
    args = ap.parse_args()
    load_env()
    settings = need("SUPABASE_URL", "SUPABASE_SECRET_KEY", "CLOUDINARY_CLOUD_NAME", "CLOUDINARY_API_KEY",
                    "CLOUDINARY_API_SECRET", "ETHSL_SPACE", "ETHSL_MODEL_REPO")
    from huggingface_hub import HfApi
    print(f"Hugging Face: logged in as {HfApi().whoami()['name']}")
    remote = make_remote(settings["SUPABASE_URL"], settings["SUPABASE_SECRET_KEY"])
    remote.fail_stuck()
    steps = real_steps(settings)
    print("Waiting for 'Train a new model' on the Admin page (Ctrl+C to stop)…")
    while True:
        try:
            remote.heartbeat()
            run = remote.next_queued()
            if run and remote.claim(run["id"]):
                print(f"\nTraining run {run['id']} started")
                status = process(run, remote, **steps)
                print(f"Training run {run['id']}: {status}")
                remote.heartbeat()
            if args.once:
                break
        except KeyboardInterrupt:
            break
        except Exception as e:                           # network hiccup: try again next time
            print(f"Could not reach Supabase: {e}")
            if args.once:
                break
        try:
            time.sleep(POLL_SECONDS)
        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    main()
