"""
scripts/training_data.py
========================
Keep the training data in a PRIVATE Hugging Face dataset repository, so the trainer Space
(trainer/) can train without the team laptop.

  python scripts/training_data.py push   # laptop -> repository (first time, or after local changes)
  python scripts/training_data.py pull   # repository -> laptop (after the trainer added clips)

Only what training reads is stored:
  * data/landmarks/<word>/<signer>_seq_NNN_kp.npy   body-point files (no videos)
  * data/vocabulary.json
  * models/pretrained/islr_lstm.h5 and .json        the starting point for fine-tuning
  * data/contributions/*.json and uploads/*/upload.json   which website video became which clips
The repository must be private; the script refuses a public one. The Gonfa authors agreed to
this private storage. Settings: ETHSL_DATA_REPO in .env, and a Hugging Face login with write access.
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.local_env import load_env  # noqa: E402

PATTERNS = [
    "data/landmarks/**/*_kp.npy",
    "data/vocabulary.json",
    "models/pretrained/islr_lstm.h5",
    "models/pretrained/islr_lstm.json",
    "data/contributions/*.json",
    "data/contributions/uploads/*/upload.json",
]
# Never uploaded: team members' email addresses (the trainer gets them from its TEAM_EMAILS secret)
IGNORE = ["data/contributions/team_emails.json"]
# Files in the repository that may be removed when they are gone locally (a withdrawn video)
DELETABLE = ["data/landmarks/**/*_kp.npy", "data/contributions/uploads/*/upload.json"]


def ensure_private(api, repo: str) -> None:
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    if api.dataset_info(repo).private is not True:
        raise SystemExit(f"{repo} is not private: refusing to store the training data there.")


def push(api, repo: str, root: Path = ROOT, message: str = "Training data", delete: bool = False) -> None:
    """Upload; with `delete`, also remove repository files that are gone here. Only safe right after a
    pull (the trainer does that), or the laptop would delete clips the trainer added."""
    ensure_private(api, repo)
    api.upload_folder(folder_path=str(root), repo_id=repo, repo_type="dataset", commit_message=message,
                      allow_patterns=PATTERNS, ignore_patterns=IGNORE,
                      delete_patterns=DELETABLE if delete else None)


def pull(api, repo: str, root: Path = ROOT) -> Path:
    from huggingface_hub import snapshot_download
    ensure_private(api, repo)
    return Path(snapshot_download(repo, repo_type="dataset", local_dir=str(root), allow_patterns=PATTERNS,
                                  ignore_patterns=IGNORE,
                                  token=os.environ.get("HF_TOKEN") or None))


def main():
    load_env()
    ap = argparse.ArgumentParser(description="Sync the training data with the private dataset repository")
    ap.add_argument("action", choices=["push", "pull"])
    ap.add_argument("--delete", action="store_true",
                    help="push: also delete repository files missing here (pull first!)")
    ap.add_argument("--repo", default=os.environ.get("ETHSL_DATA_REPO"), help="<user>/<private dataset repo>")
    args = ap.parse_args()
    if not args.repo:
        sys.exit("Give --repo or set ETHSL_DATA_REPO in .env.")
    from huggingface_hub import HfApi
    api = HfApi()
    print(f"Logged in as {api.whoami()['name']}")
    if args.action == "push":
        push(api, args.repo, delete=args.delete)
        print(f"Pushed the training data to the private repository {args.repo}")
    else:
        pull(api, args.repo)
        print(f"Pulled the training data from {args.repo} into {ROOT}")


if __name__ == "__main__":
    main()
