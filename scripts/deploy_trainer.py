"""
scripts/deploy_trainer.py
=========================
Put the trainer (trainer/) on its own Hugging Face Docker Space, so "Train a new model" on the
Admin page runs without the team laptop. It runs on the CPU hardware that PRO includes.

  python scripts/deploy_trainer.py            # build build/trainer/ and upload it
  python scripts/deploy_trainer.py --dry-run  # only build the folder

First push the training data once: python scripts/training_data.py push
Settings in .env: ETHSL_TRAINER_SPACE (e.g. <user>/ethsl-trainer), ETHSL_SPACE, ETHSL_MODEL_REPO,
ETHSL_DATA_REPO, SUPABASE_URL, CLOUDINARY_CLOUD_NAME. The script sets those as the Space's
variables; the secrets (SUPABASE_SECRET_KEY, CLOUDINARY_API_KEY, CLOUDINARY_API_SECRET, HF_TOKEN,
optional TEAM_EMAILS) you add yourself in the Space's Settings > Variables and secrets.
No data goes into the Space: it pulls the private dataset repository when it trains.
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.local_env import load_env, need  # noqa: E402

BUILD = ROOT / "build" / "trainer"
CODE = ["src", "scripts", "module1_refinement", "module2_finetune", "trainer"]
VARIABLES = ["ETHSL_SPACE", "ETHSL_MODEL_REPO", "ETHSL_DATA_REPO", "SUPABASE_URL", "CLOUDINARY_CLOUD_NAME"]
CARD = """---
title: EthSL Trainer
emoji: 🏋️
colorFrom: indigo
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

Retrains the EthSL Translator's model when an admin asks for it on the website (a HiLCoE senior
project). Its training data and model live in private repositories; this page only says whether
it is idle or working.
"""


def build() -> Path:
    if BUILD.exists():
        shutil.rmtree(BUILD)
    BUILD.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.h5", "*.keras", "*.npy", "*.mp4", "logs")
    for d in CODE:
        shutil.copytree(ROOT / d, BUILD / d, ignore=ignore)
    (BUILD / "data").mkdir()
    shutil.copy(ROOT / "data" / "vocabulary.json", BUILD / "data" / "vocabulary.json")
    shutil.copy(ROOT / "trainer" / "Dockerfile", BUILD / "Dockerfile")
    (BUILD / "README.md").write_text(CARD, encoding="utf-8")
    return BUILD


def main():
    load_env()
    ap = argparse.ArgumentParser(description="Deploy the trainer Space")
    ap.add_argument("--dry-run", action="store_true", help="only build build/trainer/")
    args = ap.parse_args()
    if args.dry_run:
        print(f"Built {build()}")
        return
    s = need("ETHSL_TRAINER_SPACE", *VARIABLES)
    from huggingface_hub import HfApi
    api = HfApi()
    print(f"Logged in as {api.whoami()['name']}")
    if api.dataset_info(s["ETHSL_DATA_REPO"]).private is not True:
        sys.exit(f"{s['ETHSL_DATA_REPO']} must be private.")
    space = s["ETHSL_TRAINER_SPACE"]
    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
    for name in VARIABLES:
        api.add_space_variable(space, name, os.environ[name])
    api.upload_folder(folder_path=str(build()), repo_id=space, repo_type="space", commit_message="Trainer")
    print(f"Trainer uploaded to https://huggingface.co/spaces/{space}")
    print("Add its secrets in Settings > Variables and secrets (Secrets, not Variables): SUPABASE_SECRET_KEY, "
          "CLOUDINARY_API_KEY, CLOUDINARY_API_SECRET, HF_TOKEN (write), and optionally TEAM_EMAILS.")


if __name__ == "__main__":
    main()
