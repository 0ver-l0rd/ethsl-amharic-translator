"""
server/main.py
==============
The recognition server of the hosted site. The visitor's browser runs
MediaPipe Holistic itself and sends only the 258 landmark numbers of each
frame over a WebSocket; this server runs the same live logic as the local
apps (app/live_session.py: sign spotter, five-model average with the mirrored
copy, "Not sure" with three guesses, phrases) and sends back what to show and
what to say. No video ever reaches the server.

  GET  /health       model and threshold, for monitoring
  GET  /vocabulary   the words and phrases the model knows (for the word list)
  WS   /ws/translate?token=<Supabase access token>

Messages from the browser:
  binary  one frame: float64 time in seconds (the browser's clock), then 258
          float32 landmark values in the extractor's layout (pose 33x4,
          left hand 21x3, right hand 21x3; zeros where not found)
  text    JSON control: {"type": "reset"} | {"type": "clear"} | {"type": "ping"} (answered {"type": "pong"})
Messages to the browser (JSON text):
  {"type": "state", ...}  whenever what to show changes (see state_of)
  {"type": "say", "text": ..., "audio": <base64 MP3 or null>}

Settings (environment variables):
  MODEL_PATH            default models/finetuned/best_model.h5
  MODEL_REPO, HF_TOKEN  a private Hugging Face repo to download the model from when MODEL_PATH is missing
  SUPABASE_URL          checks sign-in tokens with the project's public keys (JWKS)
  SUPABASE_JWT_SECRET   or checks them with the project's JWT secret (HS256)
  ALLOW_ANONYMOUS=1     no sign-in needed (local development only)
  ALLOWED_ORIGINS       comma-separated website origins allowed to connect (default: any)

Run locally:  ALLOW_ANONYMOUS=1 .venv/bin/uvicorn server.main:app --port 8000
"""

import asyncio
import base64
import hashlib
import json
import os
import struct
import sys
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.live_session import LiveSession  # noqa: E402
from server.auth import verify_token  # noqa: E402
from src.phrases import Phrase, phrases_for  # noqa: E402
from src.vocabulary import Vocabulary  # noqa: E402

FEATURES = 258
FRAME_BYTES = 8 + 4 * FEATURES
VOCAB_PATH = ROOT / "data" / "vocabulary.json"


class SharedEngine:
    """One model for every connection; a lock keeps TensorFlow calls one at a time."""

    def __init__(self, engine):
        self.engine, self._lock = engine, threading.Lock()
        self.threshold = getattr(engine, "threshold", None)

    def best_guess(self, sequence):
        with self._lock:
            return self.engine.best_guess(sequence)

    def predict_top_k(self, sequence, k):
        with self._lock:
            if hasattr(self.engine, "predict_top_k"):
                return self.engine.predict_top_k(sequence, k)
            return [self.engine.best_guess(sequence)]


def model_path() -> Path:
    """The live model, downloaded from the private Hugging Face repo if it isn't here yet."""
    path = Path(os.environ.get("MODEL_PATH", ROOT / "models" / "finetuned" / "best_model.h5"))
    if not path.exists() and os.environ.get("MODEL_REPO"):
        from huggingface_hub import hf_hub_download
        token = os.environ.get("HF_TOKEN", "").strip() or None
        # Say whether a token is there (never the token itself): a missing one and one without
        # access to the repo give the same 401 error.
        print(f"Downloading the model from {os.environ['MODEL_REPO']}; HF_TOKEN "
              + (f"is set ({len(token)} characters, starts {token[:3]})" if token else "is NOT set"), flush=True)
        # Use the file where it was downloaded: the app folder isn't writable in the Space.
        return Path(hf_hub_download(os.environ["MODEL_REPO"], "best_model.h5", token=token))
    return path


def model_info(path: Path) -> dict:
    """What publish_model.py wrote next to the model (date, scores), plus the file's fingerprint."""
    info = {}
    try:
        local = path.with_name("model_info.json")
        if local.exists():
            info = json.loads(local.read_text(encoding="utf-8"))
        elif os.environ.get("MODEL_REPO"):
            from huggingface_hub import hf_hub_download
            got = hf_hub_download(os.environ["MODEL_REPO"], "model_info.json",
                                  token=os.environ.get("HF_TOKEN", "").strip() or None)
            info = json.loads(Path(got).read_text(encoding="utf-8"))
    except Exception:                                   # an older upload has no model_info.json
        info = {}
    info["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return info


def previous_model_info(current_sha: str, limit: int = 20) -> Optional[dict]:
    """The model that was live before this one, from the model repo's history (each publish is a
    commit with its model_info.json): the newest earlier info whose fingerprint differs. None
    when there is no repo or no earlier model, so the Admin page shows no comparison."""
    repo = os.environ.get("MODEL_REPO")
    if not repo or not current_sha:
        return None
    token = os.environ.get("HF_TOKEN", "").strip() or None
    try:
        from huggingface_hub import HfApi, hf_hub_download
        for commit in HfApi(token=token).list_repo_commits(repo)[:limit]:
            try:
                got = hf_hub_download(repo, "model_info.json", revision=commit.commit_id, token=token)
                info = json.loads(Path(got).read_text(encoding="utf-8"))
            except Exception:                           # a commit without model_info.json
                continue
            if info.get("sha256") and info["sha256"] != current_sha:
                return info
    except Exception as e:                              # a comparison is not worth failing over
        print(f"Could not look up the previous model: {e}", flush=True)
    return None


def state_of(session: LiveSession, vocab: Vocabulary) -> dict:
    """What the page shows, as plain JSON."""
    phrase: Optional[Phrase] = session.phrase
    return {
        "type": "state",
        "status": session.status.value,
        "message": session.message,
        "guesses": list(session.guesses),
        "label": session.label,
        "amharic": session.amharic,
        "english": (vocab.describe(session.label) or "") if session.label else "",
        "confidence": round(float(session.confidence), 3),
        "phrase": ({"amharic": phrase.amharic, "english": phrase.english, "signs": session.phrase_signs}
                   if phrase else None),
        "history": session.history,
    }


def vocabulary_json(vocab: Vocabulary, phrases: List[Phrase]) -> dict:
    words = [{"amharic": s["amharic"], "label": s["label"], "english": s.get("description", ""),
              "category": category}
             for category, signs in vocab.by_category().items() for s in signs]
    return {"words": words,
            "phrases": [{"signs": list(p.signs), "amharic": p.amharic, "english": p.english} for p in phrases]}


def create_app(engine=None, tts=None) -> FastAPI:
    """The server; tests pass a fake engine and speech."""
    vocab = Vocabulary(str(VOCAB_PATH))
    phrases = phrases_for(vocab)
    state = {"engine": SharedEngine(engine) if engine is not None else None, "tts": tts, "model": {}, "previous": None,
             "started": datetime.now(timezone.utc).isoformat(timespec="seconds"), "sessions": 0, "signs": 0}

    origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()]
    def get_engine() -> SharedEngine:
        if state["engine"] is None:
            path = model_path()
            from app.inference_engine import InferenceEngine
            state["engine"] = SharedEngine(InferenceEngine(str(path), vocab))
            state["model"] = model_info(path)
            state["previous"] = previous_model_info(state["model"].get("sha256", ""))
        return state["engine"]

    def get_tts():
        if state["tts"] is None:
            from src.amharic_tts import AmharicTTS, speech_texts
            state["tts"] = AmharicTTS()
            state["tts"].prepare_in_background(speech_texts(vocab, phrases))
        return state["tts"]

    @asynccontextmanager
    async def lifespan(_api):
        if os.environ.get("SKIP_WARMUP") != "1":       # load the model and prepare speech before the first visitor
            await asyncio.to_thread(get_engine)
            get_tts()
        yield

    api = FastAPI(title="EthSL recognition server", lifespan=lifespan)
    api.add_middleware(CORSMiddleware, allow_origins=origins or ["*"], allow_methods=["GET"],
                       allow_headers=["*"])

    @api.get("/health")
    def health():
        e = state["engine"]
        return {"ok": True, "model_loaded": e is not None,
                "members": getattr(e.engine, "members", None) if e else None,
                "mirror": getattr(e.engine, "mirror", None) if e else None,
                "threshold": e.threshold if e else None,
                "model": state["model"], "previous": state["previous"], "started": state["started"],
                "sessions": state["sessions"], "signs": state["signs"]}

    @api.get("/vocabulary")
    def vocabulary():
        return vocabulary_json(vocab, phrases)

    @api.websocket("/ws/translate")
    async def translate(ws: WebSocket):
        # Accept first, then close with a reason code: closing before accepting becomes a bare
        # HTTP 403, and the browser then only sees code 1006 and can't tell the visitor to sign in.
        await ws.accept()
        if origins and ws.headers.get("origin") not in origins:
            await ws.close(code=4403)
            return
        user = verify_token(ws.query_params.get("token"))
        if user is None:
            await ws.close(code=4401)
            return
        engine = await asyncio.to_thread(get_engine)
        session = LiveSession(engine, sequence_length=30, phrases=phrases)
        state["sessions"] += 1
        last = None
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                to_say = None
                if msg.get("bytes") is not None:
                    data = msg["bytes"]
                    if len(data) != FRAME_BYTES:
                        continue
                    t = struct.unpack("<d", data[:8])[0]
                    kp = np.frombuffer(data[8:], dtype="<f4").astype(np.float32)
                    to_say = await asyncio.to_thread(session.update, t, kp)
                elif msg.get("text"):
                    try:
                        cmd = json.loads(msg["text"]).get("type")
                    except (ValueError, AttributeError):
                        continue
                    if cmd == "reset":
                        session.reset()
                    elif cmd == "clear":
                        session.clear_history()
                    elif cmd == "ping":               # keep-alive; answered after everything before it
                        await ws.send_text('{"type": "pong"}')
                        continue
                now = state_of(session, vocab)
                if now != last:
                    await ws.send_text(json.dumps(now, ensure_ascii=False))
                    last = now
                if to_say:
                    state["signs"] += 1
                    path = await asyncio.to_thread(get_tts().to_file, to_say)
                    audio = base64.b64encode(Path(path).read_bytes()).decode() if path else None
                    await ws.send_text(json.dumps({"type": "say", "text": to_say, "audio": audio},
                                                  ensure_ascii=False))
        except WebSocketDisconnect:
            pass

    return api


app = create_app()
