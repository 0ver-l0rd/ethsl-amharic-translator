"""
tests/test_publish_model.py
===========================
scripts/publish_model.py: the model info shown on the admin page, and that the model only
ever goes to a private repository. A fake Hugging Face API: no network.

Run with: pytest tests/
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

pytest.importorskip("huggingface_hub")
import publish_model as pm  # noqa: E402


class FakeHF:
    def __init__(self, private=True):
        self.private, self.commits, self.restarted = private, [], []

    def create_repo(self, *a, **kw):
        pass

    def model_info(self, repo):
        return type("Info", (), {"private": self.private})()

    def create_commit(self, repo, repo_type, commit_message, operations):
        self.commits.append((repo, commit_message, [op.path_in_repo for op in operations],
                             {op.path_in_repo: Path(op.path_or_fileobj).read_bytes() for op in operations}))

    def restart_space(self, space):
        self.restarted.append(space)


@pytest.fixture
def live(tmp_path):
    (tmp_path / "best_model.h5").write_bytes(b"weights")
    (tmp_path / "summary.json").write_text(json.dumps({"trained": "2026-11-26 22:14", "words": 75, "clips": 8825,
                                                       "models": 5, "test_signer": "s04", "minutes": 30.2}))
    (tmp_path / "all_results.json").write_text(json.dumps([{"signer_independent": {"accuracy": 0.68691}}]))
    return tmp_path


def test_info_has_the_training_facts_and_held_out_score(live):
    info = pm.build_info(live / "best_model.h5", "more clips", live)
    assert info["trained"] == "2026-11-26 22:14" and info["words"] == 75 and info["test_signer"] == "s04"
    assert info["test_accuracy"] == 0.6869 and info["note"] == "more clips" and len(info["sha256"]) == 64
    assert "minutes" not in info


def test_publish_uploads_model_and_info_in_one_commit_and_restarts(live):
    hf = FakeHF()
    pm.publish(hf, "team/model", live / "best_model.h5", "note", "team/space", live)
    [(repo, message, paths, contents)] = hf.commits
    assert repo == "team/model" and paths == ["best_model.h5", "model_info.json"]
    assert json.loads(contents["model_info.json"])["note"] == "note"
    assert hf.restarted == ["team/space"]


def test_refuses_a_public_repository(live):
    hf = FakeHF(private=False)
    with pytest.raises(SystemExit):
        pm.publish(hf, "team/model", live / "best_model.h5", results_dir=live)
    assert hf.commits == []


def test_training_data_push_refuses_a_public_repository_and_never_sends_emails(tmp_path):
    import training_data as td
    from huggingface_hub.utils import filter_repo_objects

    class PublicHF(FakeHF):
        def dataset_info(self, repo):
            return type("Info", (), {"private": False})()
    with pytest.raises(SystemExit):
        td.push(PublicHF(), "team/data", tmp_path)
    files = ["data/landmarks/selam/s01_seq_001_kp.npy", "data/landmarks/selam/s01_seq_001.mp4",
             "data/contributions/team_emails.json", "data/contributions/signers.json",
             "data/contributions/uploads/u/rep_01.mp4", "data/contributions/uploads/u/upload.json"]
    assert list(filter_repo_objects(files, allow_patterns=td.PATTERNS, ignore_patterns=td.IGNORE)) == [
        "data/landmarks/selam/s01_seq_001_kp.npy", "data/contributions/signers.json",
        "data/contributions/uploads/u/upload.json"]


def test_info_carries_the_team_average_when_there_is_one(live):
    (live / "loso.json").write_text(json.dumps({"mean": {"top1": 0.80451, "top3": 0.93607},
                                                "signers": {"s01": {"top1": 0.905}, "s04": {"top1": 0.6754}}}))
    info = pm.build_info(live / "best_model.h5", "", live)
    assert info["loso_top1"] == 0.8045 and info["loso_top3"] == 0.9361
    assert info["loso_per_signer"] == {"s01": 0.905, "s04": 0.6754}
