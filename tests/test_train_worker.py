"""
tests/test_train_worker.py
==========================
scripts/train_worker.py: one "Train a new model" request from start to finish, with fake
steps (no Supabase, Cloudinary, TensorFlow or Hugging Face).

Run with: pytest tests/
"""

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import train_worker as tw  # noqa: E402


class FakeRemote:
    def __init__(self):
        self.fields = {}

    def update(self, run_id, **fields):
        self.fields.update(fields)


def steps(new=0.70, old=0.68, old_has_average=True, clips=8, train_error=None):
    calls = {"promote": 0, "publish": [], "trained": False}

    def train():
        calls["trained"] = True
        if train_error:
            raise RuntimeError(train_error)
        yield ">>> Training 5 models side by side"
        yield "epoch 1"

    def scores(which):
        # The team average (each member held out in turn) is what counts; s04 alone is a decoy.
        if which == "candidate":
            return {"loso_top1": new, "unseen_signer": 0.99, "test_signer": "s04"}
        return {"loso_top1": old, "unseen_signer": 0.10, "test_signer": "s04"} if old_has_average \
            else {"unseen_signer": old, "test_signer": "s04"}

    return calls, dict(
        sync=lambda: {"uploads": ["u1"]},
        keep=lambda ids: (1 if clips else 0, clips),
        train=train,
        scores=scores,
        promote=lambda: calls.__setitem__("promote", calls["promote"] + 1),
        publish=lambda note: calls["publish"].append(note),
        log=lambda *_: None,
    )


def run(**kw):
    remote = FakeRemote()
    calls, s = steps(**kw)
    status = tw.process({"id": "r1"}, remote, **s)
    return status, remote.fields, calls


def test_a_better_model_goes_live():
    status, fields, calls = run(new=0.70, old=0.68)
    assert status == "published" == fields["status"] and fields["finished_at"]
    assert calls["promote"] == 1 and calls["publish"] == ["Trained from the Admin page: 1 new video(s), 8 repetitions"]
    assert fields["new_accuracy"] == 0.70 and fields["old_accuracy"] == 0.68 and fields["test_signer"] == "s01-s04"
    assert fields["videos_added"] == 1 and fields["clips_added"] == 8


def test_an_equal_model_goes_live_too():
    assert run(new=0.68, old=0.68)[0] == "published"


def test_a_worse_model_is_not_made_live():
    status, fields, calls = run(new=0.60, old=0.68)
    assert status == "kept_old" and calls["promote"] == 0 and calls["publish"] == []
    assert "stays live" in fields["message"]


def test_nothing_new_skips_training():
    status, fields, calls = run(clips=0)
    assert status == "nothing_new" and not calls["trained"] and calls["promote"] == 0


def test_a_live_model_without_the_team_average_is_said_to_be_not_comparable():
    status, fields, _ = run(new=0.50, old=0.68, old_has_average=False)
    assert status == "published" and "aren't directly comparable" in fields["message"]


def test_a_crash_is_reported_not_raised():
    status, fields, calls = run(train_error="finetune.py failed for seed 7")
    assert status == "failed" and "seed 7" in fields["message"] and calls["promote"] == 0


def test_keep_clean_approves_unflagged_reps_and_rejects_all_flagged():
    reps = {"a": [SimpleNamespace(flags=[]), SimpleNamespace(flags=["weak tracking"]), SimpleNamespace(flags=[])],
            "b": [SimpleNamespace(flags=["too short"])]}
    approved, rejected = {}, []
    videos, clips = tw.keep_clean(["a", "b"], approve=lambda uid, keep: approved.__setitem__(uid, keep),
                                  reject=rejected.append, load=lambda uid: SimpleNamespace(reps=reps[uid]))
    assert approved == {"a": [1, 3]} and rejected == ["b"] and (videos, clips) == (1, 2)


def test_the_team_average_decides_when_both_models_have_it():
    remote = FakeRemote()
    calls, s = steps()
    s["scores"] = lambda which: ({"loso_top1": 0.79, "unseen_signer": 0.90, "test_signer": "s04"} if which == "candidate"
                                 else {"loso_top1": 0.805, "unseen_signer": 0.68, "test_signer": "s04"})
    assert tw.process({"id": "r1"}, remote, **s) == "kept_old"           # 79.0% < 80.5%, despite s04 alone
    assert remote.fields["test_signer"] == "s01-s04" and remote.fields["new_accuracy"] == 0.79


def test_only_the_team_average_counts():
    assert tw.measure({"loso_top1": 0.8, "unseen_signer": 0.7, "test_signer": "s04"}) == (0.8, "s01-s04")
    assert tw.measure({"unseen_signer": 0.7, "test_signer": "s04"}) == (None, None)


def test_a_new_model_without_the_team_average_fails():
    remote = FakeRemote()
    calls, s = steps()
    s["scores"] = lambda which: {"unseen_signer": 0.99, "test_signer": "s04"} if which == "candidate" else {"loso_top1": 0.8}
    assert tw.process({"id": "r1"}, remote, **s) == "failed" and calls["promote"] == 0
    assert "team-average" in remote.fields["message"]


def test_a_dropped_progress_report_does_not_end_the_run():
    """30 November 2026: an idle connection was closed during a 5-hour stage, and the next
    progress note ended a 9-hour run. Progress notes are now best-effort."""
    class Flaky(FakeRemote):
        def update(self, run_id, **fields):
            if "step" in fields and fields["step"] and fields["step"].startswith("Testing"):
                raise ConnectionError("Remote end closed connection without response")
            super().update(run_id, **fields)
    calls, s = steps()
    s["train"] = lambda: iter([">>> Testing on each team member in turn: 2 of 20 runs done"])
    remote = Flaky()
    assert tw.process({"id": "r1"}, remote, **s) == "published"


def test_clips_left_by_an_interrupted_run_still_get_trained():
    remote = FakeRemote()
    calls, s = steps(clips=0)
    base = s["scores"]
    s["scores"] = lambda which: {**base(which), "clips": 8825}
    assert tw.process({"id": "r1"}, remote, data_clips=lambda: 8841, **s) == "published" and calls["trained"]
    calls, s = steps(clips=0)
    s["scores"] = lambda which: {**base(which), "clips": 8825}
    assert tw.process({"id": "r2"}, FakeRemote(), data_clips=lambda: 8825, **s) == "nothing_new"
