"""
scripts/sync_contributions.py
=============================
Bring videos that admins approved on the website into the local training pipeline.

  python scripts/sync_contributions.py            # do it
  python scripts/sync_contributions.py --dry-run  # only show what would happen

For each approved upload not synced yet:
  1. download it from Cloudinary (as MP4),
  2. split it into one clip per repetition with src/contributions.split_upload, under an
     anonymous signer ID (c01, c02, ...; team members keep s01-s04, see below),
  3. mark it synced on the website.
The clips then wait in the local app's Review tab (python app/web): untick bad repetitions,
approve, and retrain as usual. The downloaded video itself is not kept.

It also deletes local copies of videos whose owner has since deleted them (or that an admin
rejected after syncing), with src/contributions.withdraw.

Team members' uploads: data/contributions/team_emails.json maps a Google email to a team
first name, e.g. {"someone@example.com": "estifanos"}, so their clips keep s01-s04. That file
is personal data in an ignored folder, never committed.

Settings come from .env (see .env.example): SUPABASE_URL, SUPABASE_SECRET_KEY,
CLOUDINARY_CLOUD_NAME, CLOUDINARY_API_KEY, CLOUDINARY_API_SECRET.
"""

import argparse
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import contributions as contrib  # noqa: E402
from src.local_env import load_env, need  # noqa: E402
from src.vocabulary import Vocabulary  # noqa: E402

SYNC_FILE = "web_sync.json"        # website upload id -> local upload id (in data/contributions/)
TEAM_FILE = "team_emails.json"


class Supabase:
    """The few REST calls the sync needs, with the secret key (this laptop only)."""

    def __init__(self, url: str, key: str):
        import requests
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry
        self.base = url.rstrip("/") + "/rest/v1"
        self.http = requests.Session()
        # A connection left idle for hours (a long training stage) can be closed by the other end; retry
        # such failures and brief server errors. Every call here is safe to repeat.
        retry = Retry(total=5, connect=5, read=5, status=5, backoff_factor=2, allowed_methods=None,
                      status_forcelist=(429, 500, 502, 503, 504), raise_on_status=False)
        self.http.mount("https://", HTTPAdapter(max_retries=retry))
        self.http.mount("http://", HTTPAdapter(max_retries=retry))
        self.http.headers.update({"apikey": key})
        if key.count(".") == 2:                       # a legacy service_role JWT also goes here
            self.http.headers["Authorization"] = f"Bearer {key}"

    def _get(self, table: str, params: dict) -> List[dict]:
        r = self.http.get(f"{self.base}/{table}", params=params, timeout=30)
        r.raise_for_status()
        return r.json()

    def approved_unsynced(self) -> List[dict]:
        return self._get("uploads", {"status": "eq.approved", "synced_at": "is.null",
                                     "select": "*", "order": "created_at.asc"})

    def existing(self, ids: List[str]) -> Dict[str, str]:
        """id -> status for those of `ids` that still exist."""
        found = {}
        for i in range(0, len(ids), 50):
            chunk = ",".join(ids[i:i + 50])
            for row in self._get("uploads", {"id": f"in.({chunk})", "select": "id,status"}):
                found[row["id"]] = row["status"]
        return found

    def email_of(self, user_id: str) -> Optional[str]:
        rows = self._get("profiles", {"id": f"eq.{user_id}", "select": "email"})
        return rows[0]["email"] if rows else None

    def mark_synced(self, upload_id: str) -> None:
        r = self.http.patch(f"{self.base}/uploads", params={"id": f"eq.{upload_id}"},
                            json={"synced_at": datetime.now(timezone.utc).isoformat()}, timeout=30)
        r.raise_for_status()


def cloudinary_download(settings: dict) -> Callable[[str, Path], Path]:
    """A function that saves an authenticated Cloudinary video as MP4 and returns its path."""
    import cloudinary
    import cloudinary.utils
    import requests
    cloudinary.config(cloud_name=settings["CLOUDINARY_CLOUD_NAME"], api_key=settings["CLOUDINARY_API_KEY"],
                      api_secret=settings["CLOUDINARY_API_SECRET"], secure=True)

    def download(public_id: str, folder: Path) -> Path:
        url, _ = cloudinary.utils.cloudinary_url(public_id, resource_type="video", type="authenticated",
                                                 sign_url=True, format="mp4")
        dest = folder / "video.mp4"
        with requests.get(url, stream=True, timeout=300) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        return dest
    return download


def team_names(root: Path) -> Dict[str, str]:
    path = root / TEAM_FILE
    if not path.exists():
        return {}
    return {k.strip().lower(): v for k, v in json.loads(path.read_text(encoding="utf-8")).items()}


def sync(remote, download: Callable[[str, Path], Path], root: Path = contrib.CONTRIB_DIR,
         vocab_path: Path = contrib.VOCAB_PATH, split: Callable = contrib.split_upload,
         withdraw: Callable = contrib.withdraw, dry_run: bool = False, log=print) -> dict:
    """
    One sync pass. Returns counts ("added", "skipped", "withdrawn") and "uploads", the local
    upload IDs it created. `remote`, `download`, `split` and `withdraw` are replaceable in tests.
    """
    root.mkdir(parents=True, exist_ok=True)
    sync_path = root / SYNC_FILE
    synced: Dict[str, str] = json.loads(sync_path.read_text(encoding="utf-8")) if sync_path.exists() else {}
    team = team_names(root)
    labels = set(Vocabulary(str(vocab_path)).labels)
    counts = {"added": 0, "skipped": 0, "withdrawn": 0, "uploads": []}

    def save():
        if not dry_run:
            sync_path.write_text(json.dumps(synced, indent=2) + "\n", encoding="utf-8")

    # 1. Videos deleted on the website (or rejected after syncing): delete the local copies.
    if synced:
        alive = remote.existing(list(synced))
        for web_id in [w for w in synced if alive.get(w) in (None, "rejected")]:
            log(f"Withdrawn on the website: {web_id} (local {synced[web_id]}): deleting local copies")
            if not dry_run:
                try:
                    withdraw(synced[web_id], root)
                except FileNotFoundError:
                    pass
                del synced[web_id]
                save()
            counts["withdrawn"] += 1

    # 2. Newly approved videos: download, split into repetitions, mark synced.
    for row in remote.approved_unsynced():
        if row["id"] in synced:                        # split before, but marking it failed
            if not dry_run:
                remote.mark_synced(row["id"])
            continue
        new_word = bool(row.get("new_word"))
        if new_word and row["label"] in labels:
            log(f"Skipped {row['id']}: the new word '{row['label']}' clashes with a known word. "
                f"Change its label in Supabase (uploads table) and run again.")
            counts["skipped"] += 1
            continue
        if not new_word and row["label"] not in labels:
            log(f"Skipped {row['id']}: '{row['label']}' isn't in vocabulary.json.")
            counts["skipped"] += 1
            continue
        email = (remote.email_of(row["user_id"]) or "").lower()
        is_team = email in team
        contributor = team[email] if is_team else f"web:{row['user_id']}"
        log(f"{row['amharic']} ({row['label']}) from {'team member ' + team[email] if is_team else 'a contributor'}")
        if dry_run:
            counts["added"] += 1
            continue
        with tempfile.TemporaryDirectory() as tmp:
            video = download(row["public_id"], Path(tmp))
            upload = split(video, row["label"], row["amharic"], row.get("english") or "", new_word,
                           contributor, root=root, team=is_team)
        log(f"  {len(upload.reps)} repetitions found (local upload {upload.id}, signer {upload.signer})")
        synced[row["id"]] = upload.id
        counts["uploads"].append(upload.id)
        save()
        remote.mark_synced(row["id"])
        counts["added"] += 1
    return counts


def main():
    ap = argparse.ArgumentParser(description="Bring approved website videos into the local training pipeline")
    ap.add_argument("--dry-run", action="store_true", help="only show what would happen")
    args = ap.parse_args()
    load_env()
    s = need("SUPABASE_URL", "SUPABASE_SECRET_KEY", "CLOUDINARY_CLOUD_NAME", "CLOUDINARY_API_KEY",
             "CLOUDINARY_API_SECRET")
    counts = sync(Supabase(s["SUPABASE_URL"], s["SUPABASE_SECRET_KEY"]), cloudinary_download(s),
                  dry_run=args.dry_run)
    print(f"\n{'Would add' if args.dry_run else 'Added'} {counts['added']} video(s), skipped {counts['skipped']}, "
          f"withdrew {counts['withdrawn']}.")
    if counts["added"] and not args.dry_run:
        print("Next: python app/web > Review tab: untick bad repetitions, approve, then retrain.")


if __name__ == "__main__":
    main()
