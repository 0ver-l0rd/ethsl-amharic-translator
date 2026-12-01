"""
scripts/deploy_server.py
========================
Put the recognition server (server/) on a Hugging Face Docker Space, and the
model in a PRIVATE model repository that only the Space can read.

  1. Log in once:  .venv/bin/huggingface-cli login   (a token with write access)
  2. Run:
     python scripts/deploy_server.py --space <user>/ethsl-recognition --model-repo <user>/ethsl-model
  3. In the Space's Settings > Variables and secrets, add the secret HF_TOKEN:
     a READ token that can read the private model repository.
     Add SUPABASE_URL (variable) and, once the website is live, ALLOWED_ORIGINS
     (variable, e.g. https://ethsl.vercel.app).

--code-only uploads just the server code (the live model and its model_info.json stay as they are);
--model-only uploads just a new best_model.h5 (after retraining) and restarts
the Space (scripts/publish_model.py does the same and takes a --note); --dry-run builds the folder in build/space/ without uploading.
The Gonfa et al. data and the AAU clips are never uploaded: only the trained model, privately.
"""

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build" / "space"
CODE = ["app", "src", "server", "module1_refinement"]
DATA = ["data/vocabulary.json", "data/phrases.json"]

CARD = """---
title: EthSL Recognition Server
emoji: 🤟
colorFrom: indigo
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

The recognition server of the EthSL Translator (a HiLCoE senior project). Browsers send body-point
numbers over a WebSocket and get Amharic words back. No video reaches this server.
"""


def build() -> Path:
    if BUILD.exists():
        shutil.rmtree(BUILD)
    BUILD.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.h5", "*.keras", "*.npy")
    for d in CODE:
        shutil.copytree(ROOT / d, BUILD / d, ignore=ignore)
    for f in DATA:
        (BUILD / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / f, BUILD / f)
    shutil.copy(ROOT / "server" / "Dockerfile", BUILD / "Dockerfile")
    (BUILD / "README.md").write_text(CARD, encoding="utf-8")
    return BUILD


def main():
    ap = argparse.ArgumentParser(description="Deploy the recognition server to Hugging Face")
    ap.add_argument("--space", help="<user>/<space name>")
    ap.add_argument("--model-repo", help="<user>/<private model repo>")
    ap.add_argument("--model", default=str(ROOT / "models" / "finetuned" / "best_model.h5"))
    ap.add_argument("--model-only", action="store_true", help="upload a new model and restart the Space")
    ap.add_argument("--code-only", action="store_true", help="upload the server code only; leave the live model alone")
    ap.add_argument("--dry-run", action="store_true", help="only build build/space/")
    args = ap.parse_args()

    if args.dry_run:
        print(f"Built {build()}")
        return
    if not (args.space and args.model_repo):
        sys.exit("Give --space and --model-repo (or --dry-run).")

    from huggingface_hub import HfApi
    api = HfApi()
    print(f"Logged in as {api.whoami()['name']}")

    if not args.code_only:
        from publish_model import publish        # model + model_info.json, private repo only
        publish(api, args.model_repo, Path(args.model))
        print(f"Model uploaded to the private repo {args.model_repo}")

    if not args.model_only:
        api.create_repo(args.space, repo_type="space", space_sdk="docker", exist_ok=True)
        api.add_space_variable(args.space, "MODEL_REPO", args.model_repo)
        api.upload_folder(folder_path=str(build()), repo_id=args.space, repo_type="space",
                          commit_message="Recognition server")
        print(f"Server uploaded to https://huggingface.co/spaces/{args.space}")
        print("Now add the secret HF_TOKEN (a read token) in the Space's settings, if you haven't yet.")
    else:
        api.restart_space(args.space)
        print("Space restarted; it loads the new model when it starts.")


if __name__ == "__main__":
    main()
