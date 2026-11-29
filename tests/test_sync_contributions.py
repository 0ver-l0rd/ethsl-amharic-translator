"""
tests/test_sync_contributions.py
================================
The website -> training-data bridge (scripts/sync_contributions.py) and withdrawing a video
(src/contributions.withdraw), with a fake Supabase and a fake download: no network.

Run with: pytest tests/
"""

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import sync_contributions as sync_mod  # noqa: E402
from src import contributions as c  # noqa: E402
from tests.test_contributions import env, fake_analyse, fake_extract  # noqa: E402,F401  (env is a fixture)

USER = "11111111-2222-3333-4444-555555555555"
TEAM_USER = "99999999-2222-3333-4444-555555555555"


class FakeSupabase:
    def __init__(self, rows, emails=None):
        self.rows = {r["id"]: dict(r) for r in rows}
        self.emails = emails or {}
        self.synced = []

    def approved_unsynced(self):
        return [r for r in self.rows.values() if r["status"] == "approved" and not r.get("synced_at")]

    def existing(self, ids):
        return {i: self.rows[i]["status"] for i in ids if i in self.rows}

    def email_of(self, user_id):
        return self.emails.get(user_id)

    def mark_synced(self, upload_id):
        self.rows[upload_id]["synced_at"] = "now"
        self.synced.append(upload_id)


def row(id, label="misgana", amharic="ምስጋና", new_word=False, user=USER, status="approved"):
    return {"id": id, "user_id": user, "label": label, "amharic": amharic, "english": "Thanks",
            "new_word": new_word, "public_id": f"ethsl/uploads/{user}/{id}", "status": status, "synced_at": None}


def run(env, remote, **kw):
    downloads = []

    def download(public_id, folder):
        downloads.append(public_id)
        return Path(shutil.copy(env["video"], folder / "video.mp4"))

    def split(video, *args, **kwargs):
        return c.split_upload(video, *args, **kwargs, analyse=fake_analyse)

    counts = sync_mod.sync(remote, download, root=env["root"], vocab_path=env["vocab"], split=split,
                           log=lambda *_: None, **kw)
    return counts, downloads


def test_approved_videos_are_split_for_review_and_marked_synced(env):
    remote = FakeSupabase([row("a"), row("b", status="pending")])
    counts, downloads = run(env, remote)
    assert {k: counts[k] for k in ("added", "skipped", "withdrawn")} == {"added": 1, "skipped": 0, "withdrawn": 0}
    assert downloads == [f"ethsl/uploads/{USER}/a"] and remote.synced == ["a"]
    [upload] = c.list_uploads("pending", env["root"])
    assert counts["uploads"] == [upload.id]
    assert upload.label == "misgana" and len(upload.reps) == 3
    assert upload.signer.startswith("c")                      # anonymous contributor ID, not s01-s04
    # A second run finds nothing new
    assert run(env, remote)[0]["added"] == 0


def test_team_members_keep_their_signer_id(env):
    env["root"].mkdir(parents=True)
    (env["root"] / "team_emails.json").write_text(json.dumps({"Member@Example.com": "estifanos"}))
    remote = FakeSupabase([row("t", user=TEAM_USER)], emails={TEAM_USER: "member@example.com"})
    run(env, remote)
    assert c.list_uploads("pending", env["root"])[0].signer == "s01"


def test_unknown_or_clashing_words_are_skipped(env):
    remote = FakeSupabase([row("x", label="not_a_word"), row("y", label="misgana", new_word=True)])
    counts, downloads = run(env, remote)
    assert counts["skipped"] == 2 and downloads == [] and remote.synced == []


def test_a_new_word_is_brought_in(env):
    remote = FakeSupabase([row("n", label="selam", amharic="ሰላም", new_word=True)])
    run(env, remote)
    assert c.list_uploads("pending", env["root"])[0].new_word is True


def test_dry_run_changes_nothing(env):
    remote = FakeSupabase([row("a")])
    counts, downloads = run(env, remote, dry_run=True)
    assert counts["added"] == 1 and downloads == [] and remote.synced == []
    assert not (env["root"] / "web_sync.json").exists()


def test_deleted_on_the_website_removes_every_local_copy(env):
    remote = FakeSupabase([row("a")])
    run(env, remote)
    [upload] = c.list_uploads("pending", env["root"])
    approved = c.approve(upload.id, keep=[1, 2], root=env["root"], landmarks_dir=env["landmarks"],
                         vocab_path=env["vocab"], extract=fake_extract)
    kept = [env["landmarks"] / "misgana" / n for n in approved.kept_clips]
    assert all(p.exists() and p.with_name(p.stem + "_kp.npy").exists() for p in kept)

    del remote.rows["a"]                                      # the contributor deleted it
    counts = sync_mod.sync(remote, None, root=env["root"], vocab_path=env["vocab"], log=lambda *_: None,
                              withdraw=lambda uid, root: c.withdraw(uid, root, landmarks_dir=env["landmarks"]))
    assert counts["withdrawn"] == 1
    assert not any(p.exists() or p.with_name(p.stem + "_kp.npy").exists() for p in kept)
    assert not any(p.exists() for p in upload.clip_paths(env["root"]))
    assert c.load(upload.id, env["root"]).status == "withdrawn"
    assert json.loads((env["root"] / "web_sync.json").read_text()) == {}


def test_rejected_after_sync_is_withdrawn_too(env):
    remote = FakeSupabase([row("a")])
    run(env, remote)
    remote.rows["a"]["status"] = "rejected"
    counts, _ = run(env, remote)
    assert counts["withdrawn"] == 1
