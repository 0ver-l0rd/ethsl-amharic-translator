"""
scripts/publish_model.py
========================
Send the live model (models/finetuned/best_model.h5) to the hosted site after retraining:

  python scripts/publish_model.py --note "Added 40 clips from website contributors"

It uploads the model and a small model_info.json (when it was trained and published, its
accuracy with each team member held out in turn when loso.json is there, a note) to the PRIVATE Hugging Face model repository, then
restarts the recognition server so it loads them. The admin page's Model tab shows that
information. The repository must be private: the script refuses a public one.

Settings: ETHSL_SPACE and ETHSL_MODEL_REPO in .env (or --space / --model-repo), and a
Hugging Face login with write access (.venv/bin/huggingface-cli login).
"""

import argparse
import hashlib
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.local_env import load_env  # noqa: E402

LIVE = ROOT / "models" / "finetuned"


def build_info(model: Path, note: str = "", results_dir: Path = LIVE) -> dict:
    """model_info.json: what the admin page shows about the live model."""
    info = {"published": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sha256": hashlib.sha256(model.read_bytes()).hexdigest()}
    summary = results_dir / "summary.json"
    if summary.exists():
        s = json.loads(summary.read_text(encoding="utf-8"))
        info.update({k: s[k] for k in ("trained", "words", "clips", "models", "test_signer") if k in s})
    results = results_dir / "all_results.json"
    if results.exists():
        r = json.loads(results.read_text(encoding="utf-8"))
        r = r[0] if isinstance(r, list) and r else r
        acc = (r.get("signer_independent") or {}).get("accuracy") if isinstance(r, dict) else None
        if acc is not None:
            info["test_accuracy"] = round(float(acc), 4)
    loso = results_dir / "loso.json"
    if loso.exists():                       # each team member held out in turn: the report's figure
        l = json.loads(loso.read_text(encoding="utf-8"))
        info["loso_top1"] = round(l["mean"]["top1"], 4)
        info["loso_top3"] = round(l["mean"]["top3"], 4)
        info["loso_per_signer"] = {k: round(v["top1"], 4) for k, v in l["signers"].items()}
    if note:
        info["note"] = note
    return info


def publish(api, model_repo: str, model: Path, note: str = "", space: Optional[str] = None,
            results_dir: Path = LIVE) -> dict:
    """Upload the model and its info to the private repo; restart the Space if given."""
    from huggingface_hub import CommitOperationAdd
    api.create_repo(model_repo, repo_type="model", private=True, exist_ok=True)
    if api.model_info(model_repo).private is not True:
        raise SystemExit(f"{model_repo} is not private: refusing to upload the model there.")
    info = build_info(model, note, results_dir)
    with tempfile.TemporaryDirectory() as tmp:
        info_path = Path(tmp) / "model_info.json"
        info_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        api.create_commit(model_repo, repo_type="model", commit_message=note or "Live model", operations=[
            CommitOperationAdd(path_in_repo="best_model.h5", path_or_fileobj=str(model)),
            CommitOperationAdd(path_in_repo="model_info.json", path_or_fileobj=str(info_path)),
        ])
    if space:
        api.restart_space(space)
    return info


def main():
    load_env()
    import os
    ap = argparse.ArgumentParser(description="Publish the live model to the hosted site")
    ap.add_argument("--space", default=os.environ.get("ETHSL_SPACE"), help="<user>/<space>")
    ap.add_argument("--model-repo", default=os.environ.get("ETHSL_MODEL_REPO"), help="<user>/<private model repo>")
    ap.add_argument("--model", default=str(LIVE / "best_model.h5"))
    ap.add_argument("--note", default="", help="shown on the admin page, e.g. what changed")
    args = ap.parse_args()
    if not (args.space and args.model_repo):
        sys.exit("Give --space and --model-repo, or set ETHSL_SPACE and ETHSL_MODEL_REPO in .env.")
    from huggingface_hub import HfApi
    api = HfApi()
    print(f"Logged in as {api.whoami()['name']}")
    info = publish(api, args.model_repo, Path(args.model), args.note, args.space)
    print(f"Published to the private repo {args.model_repo}: {json.dumps(info)}")
    print(f"Restarted {args.space}; it loads the new model in a few minutes.")


if __name__ == "__main__":
    main()
