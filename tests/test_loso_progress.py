"""
tests/test_loso_progress.py
===========================
src/loso.py run_all(): while the held-out training runs go (they can take hours), it reports
every few minutes, so the trainer can keep its connection and heartbeat alive.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src import loso  # noqa: E402


def test_run_all_says_it_is_still_training(tmp_path, monkeypatch):
    monkeypatch.setattr(loso, "STILL_RUNNING_EVERY", 0.05)
    monkeypatch.setattr(loso.subprocess, "call", lambda *a, **k: (time.sleep(0.3), 0)[1])
    monkeypatch.setattr(loso, "summarize", lambda out, signers, seeds: {"mean": {"top1": 0.8, "top3": 0.9}})
    lines = list(loso.run_all(tmp_path, signers=["s01", "s02"], seeds=[42], parallel=2, threads=1))
    assert any("still training: 0 of 2 runs done" in l for l in lines)
    assert sum("runs done (last:" in l for l in lines) == 2
    assert lines[-1].startswith(">>> A new person")


def test_a_failed_held_out_run_still_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(loso.subprocess, "call", lambda *a, **k: 1)
    try:
        list(loso.run_all(tmp_path, signers=["s01"], seeds=[42], parallel=1, threads=1))
    except RuntimeError as e:
        assert "s01 seed 42 failed" in str(e)
    else:
        raise AssertionError("expected the failed run to raise")
