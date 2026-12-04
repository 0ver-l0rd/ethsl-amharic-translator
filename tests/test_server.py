"""
tests/test_server.py
====================
The hosted site's recognition server (server/main.py, server/auth.py): frames
of landmark numbers in, what to show and say out; sign-in tokens; the word list.
A fake model and fake speech, so no TensorFlow or internet is needed.

Run with: pytest tests/
"""

import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

pytest.importorskip("fastapi")
jwt = pytest.importorskip("jwt")
from fastapi.testclient import TestClient  # noqa: E402

from server import auth  # noqa: E402
from server.main import FRAME_BYTES, create_app  # noqa: E402
from tests.test_split_recording import track  # noqa: E402


class FakeEngine:
    threshold = 0.445

    def __init__(self, confidence=0.9):
        self.confidence = confidence

    def predict_top_k(self, sequence, k):
        return [("selam", "ሰላም", self.confidence), ("ante", "አንተ", 0.05), ("ene", "እኔ", 0.02)][:k]

    def best_guess(self, sequence):
        return self.predict_top_k(sequence, 1)[0]


class FakeTTS:
    def __init__(self, tmp_path):
        self.tmp_path = tmp_path

    def to_file(self, text):
        p = self.tmp_path / "say.mp3"
        p.write_bytes(b"ID3fake")
        return str(p)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_ANONYMOUS", "1")
    monkeypatch.setenv("SKIP_WARMUP", "1")
    monkeypatch.delenv("ALLOWED_ORIGINS", raising=False)
    return TestClient(create_app(engine=FakeEngine(), tts=FakeTTS(tmp_path)))


def frames(segments, duration=6.0, fps=15):
    times, kp = track(segments, duration=duration, fps=fps)
    return [struct.pack("<d", float(t)) + k.astype("<f4").tobytes() for t, k in zip(times, kp)]


def replay(ws, data):
    """Send the frames, then a ping; return every message that came before the pong."""
    for f in data:
        assert len(f) == FRAME_BYTES
        ws.send_bytes(f)
    ws.send_text(json.dumps({"type": "ping"}))
    got = []
    while True:
        msg = json.loads(ws.receive_text())
        if msg["type"] == "pong":
            return got
        got.append(msg)


def test_one_sign_is_shown_and_said(client):
    with client.websocket_connect("/ws/translate") as ws:
        got = replay(ws, frames([(1.0, 2.4)]))
    says = [m for m in got if m["type"] == "say"]
    states = [m for m in got if m["type"] == "state"]
    assert len(says) == 1 and says[0]["text"] == "ሰላም" and says[0]["audio"]
    assert any(s["amharic"] == "ሰላም" and s["english"] == "hello" and s["confidence"] == 0.9 for s in states)
    assert {s["status"] for s in states} >= {"signing", "ready"}


def test_unsure_sign_names_three_guesses(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_ANONYMOUS", "1")
    monkeypatch.setenv("SKIP_WARMUP", "1")
    c = TestClient(create_app(engine=FakeEngine(confidence=0.3), tts=FakeTTS(tmp_path)))
    with c.websocket_connect("/ws/translate") as ws:
        got = replay(ws, frames([(1.0, 2.4)], duration=3.5))
    unsure = [m for m in got if m["type"] == "state" and m["guesses"]]
    assert unsure and unsure[0]["guesses"] == ["ሰላም", "አንተ", "እኔ"]
    assert unsure[0]["message"].startswith("Not sure - maybe")
    assert not [m for m in got if m["type"] == "say"]


def test_vocabulary_lists_words_and_phrases(client):
    v = client.get("/vocabulary").json()
    assert len(v["words"]) == 75 and len(v["phrases"]) == 21     # after the AAU review (December 2026)
    assert {"amharic": "ሰላም", "label": "selam"}.items() <= v["words"][[w["label"] for w in v["words"]].index("selam")].items()


def test_a_connection_without_a_valid_token_is_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("ALLOW_ANONYMOUS", raising=False)
    monkeypatch.setenv("SKIP_WARMUP", "1")
    monkeypatch.setenv("SUPABASE_JWT_SECRET", "test-secret")
    c = TestClient(create_app(engine=FakeEngine(), tts=FakeTTS(tmp_path)))
    from starlette.websockets import WebSocketDisconnect
    with pytest.raises(WebSocketDisconnect) as e:
        with c.websocket_connect("/ws/translate?token=forged") as ws:
            ws.receive_text()
    assert e.value.code == 4401


def test_supabase_tokens(monkeypatch):
    monkeypatch.delenv("ALLOW_ANONYMOUS", raising=False)
    monkeypatch.setenv("SUPABASE_JWT_SECRET", "test-secret")
    good = jwt.encode({"sub": "u1", "email": "a@b.c", "aud": "authenticated", "exp": time.time() + 60},
                      "test-secret", algorithm="HS256")
    assert auth.verify_token(good) == {"id": "u1", "email": "a@b.c"}
    wrong_key = jwt.encode({"sub": "u1", "aud": "authenticated"}, "other", algorithm="HS256")
    expired = jwt.encode({"sub": "u1", "aud": "authenticated", "exp": time.time() - 5}, "test-secret", algorithm="HS256")
    assert auth.verify_token(wrong_key) is None and auth.verify_token(expired) is None
    assert auth.verify_token(None) is None
    monkeypatch.delenv("SUPABASE_JWT_SECRET")
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    assert auth.verify_token(good) is None          # nothing to check it with: refused


def test_health_counts_sessions_and_spoken_signs(client):
    before = client.get("/health").json()
    assert before["sessions"] == 0 and before["signs"] == 0 and before["started"]
    with client.websocket_connect("/ws/translate") as ws:
        said = [m for m in replay(ws, frames([(1.0, 2.2)])) if m["type"] == "say"]
    after = client.get("/health").json()
    assert after["sessions"] == 1 and after["signs"] == len(said) >= 1


def test_model_info_reads_the_published_file_and_fingerprints_the_model(tmp_path):
    from server.main import model_info
    model = tmp_path / "best_model.h5"
    model.write_bytes(b"weights")
    assert len(model_info(model)["sha256"]) == 64                    # no model_info.json yet: still works
    (tmp_path / "model_info.json").write_text(json.dumps({"published": "2026-11-28T10:00:00+00:00", "note": "x"}))
    info = model_info(model)
    assert info["note"] == "x" and info["published"].startswith("2026-11-28")


def test_previous_model_is_the_newest_earlier_one_with_another_fingerprint(tmp_path, monkeypatch):
    """Every publish is a commit with its model_info.json; the Admin page compares with the one before."""
    import huggingface_hub
    from types import SimpleNamespace
    from server.main import previous_model_info
    infos = {"c3": {"sha256": "new", "loso_top1": 0.82},         # the live model
             "c2": {"sha256": "old", "loso_top1": 0.8045},       # the one it replaced
             "c1": {"sha256": "older", "loso_top1": 0.79}}
    files = {}
    for cid, info in infos.items():
        files[cid] = tmp_path / f"{cid}.json"
        files[cid].write_text(json.dumps(info))

    class Api:
        def __init__(self, token=None): pass
        def list_repo_commits(self, repo):
            return [SimpleNamespace(commit_id=c) for c in ("c3", "c2", "c1")]

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, name, revision, token: str(files[revision]))
    monkeypatch.setenv("MODEL_REPO", "team/model")
    assert previous_model_info("new") == {"sha256": "old", "loso_top1": 0.8045}
    assert previous_model_info("only") == {"sha256": "new", "loso_top1": 0.82}   # nothing replaced yet: newest other
    monkeypatch.delenv("MODEL_REPO")
    assert previous_model_info("new") is None
