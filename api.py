# ─────────────────────────────────────────────────────────────────────────────
# FILE:       api.py
# PURPOSE:    FastAPI server that exposes the VN Stock agent as HTTP endpoints
#             so Jarvis (Node.js) can call it. Runs independently from app.py.
#             Inside Jarvis, this agent is identified as "Fortune".
# HOW TO RUN: python api.py
#             Server starts at http://127.0.0.1:8000
# ENDPOINTS:
#   POST /chat      — send a message, get a reply
#   POST /reset     — clear memory for a session
#   POST /feedback  — rate a reply (saves to training log)
#   GET  /health    — liveness check (no auth needed)
# REQUIRES:   FORTUNE_API_KEY in .env (Jarvis must send this in X-Fortune-API header)
#             GOOGLE_API_KEY in .env (same as app.py)
# CROSS-PLATFORM: pathlib.Path used for all file paths (Windows + macOS safe)
# ─────────────────────────────────────────────────────────────────────────────

import os
import json
from pathlib import Path
from datetime import datetime, timezone

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from pydantic import BaseModel
import uvicorn

from agent import chat, reset_chat   # the agent built in agent.py


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

# Jarvis identifies this agent as "Fortune" and authenticates with FORTUNE_API_KEY.
# Add this to your .env:  FORTUNE_API_KEY=your-secret-here
# Jarvis sends it in every request as:  X-Fortune-API: <key>
FORTUNE_API_KEY = os.getenv("FORTUNE_API_KEY")

# Training log — one JSON object per line, separate from the Gradio log.
# Path() makes this work on both Windows (backslash) and macOS (forward slash).
TRAINING_LOG = Path("logs") / "fortune_training.jsonl"


# ─────────────────────────────────────────────────────────────────────────────
# APP + CORS
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(title="Fortune API", version="1.0")

# CORS lets Node.js fetch() on localhost talk to this server.
# If Jarvis runs on a different port, add it to this list.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:8080",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:8080",
        "http://127.0.0.1:5173",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# API KEY AUTHENTICATION
# ─────────────────────────────────────────────────────────────────────────────

# Jarvis sends the key in the X-Fortune-API header on every request.
api_key_header = APIKeyHeader(name="X-Fortune-API", auto_error=False)

def require_api_key(key: str = Depends(api_key_header)):
    """Dependency — injected into every protected endpoint."""
    if not FORTUNE_API_KEY:
        raise HTTPException(status_code=500, detail="FORTUNE_API_KEY not set in .env")
    if key != FORTUNE_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-Fortune-API header")
    return key


# ─────────────────────────────────────────────────────────────────────────────
# REQUEST / RESPONSE MODELS
# ─────────────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str       # the user's question
    thread_id: str     # Jarvis session ID — keeps each user's memory separate

class ChatResponse(BaseModel):
    reply: str
    thread_id: str

class ResetRequest(BaseModel):
    thread_id: str     # Jarvis tells Fortune which session to clear

class FeedbackRequest(BaseModel):
    thread_id: str     # which session this feedback belongs to
    message: str       # the original user message
    reply: str         # the reply being rated
    rating: int        # 1 = good, -1 = bad

class StatusResponse(BaseModel):
    status: str


# ─────────────────────────────────────────────────────────────────────────────
# LOGGING HELPER
# ─────────────────────────────────────────────────────────────────────────────

def log_training(entry: dict) -> None:
    """Append one entry to Fortune's training log (JSONL format)."""
    TRAINING_LOG.parent.mkdir(exist_ok=True)
    with open(TRAINING_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """
    Liveness check — no API key required.
    Jarvis calls this to confirm Fortune is up before sending queries.
    """
    return {"status": "ok", "agent": "Fortune"}


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(body: ChatRequest, _: str = Depends(require_api_key)):
    """
    Main endpoint. Jarvis sends a user message + session ID, gets back a reply.

    Jarvis JS call:
        const res = await fetch('http://127.0.0.1:8000/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'X-Fortune-API': KEY },
            body: JSON.stringify({ message: '...', thread_id: 'user-42' })
        });
        const { reply, thread_id } = await res.json();
    """
    try:
        reply = chat(body.message, [], thread_id=body.thread_id)
    except Exception as e:
        err = str(e)
        if "429" in err or "RESOURCE_EXHAUSTED" in err or "quota" in err.lower():
            reply = (
                "Fortune is temporarily rate-limited (Gemini free-tier quota reached). "
                "Please wait 1–2 minutes and try again."
            )
        else:
            raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {err}")

    log_training({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "thread_id": body.thread_id,
        "message": body.message,
        "reply": reply,
        "feedback": None,
    })

    return ChatResponse(reply=reply, thread_id=body.thread_id)


@app.post("/reset", response_model=StatusResponse)
def reset_endpoint(body: ResetRequest, _: str = Depends(require_api_key)):
    """
    Clear Fortune's memory for a given session.
    Jarvis calls this when the user starts a new conversation.

    Alternatively, Jarvis can just send a new unique thread_id on the next
    /chat call — Fortune treats it as a fresh session automatically.
    """
    reset_chat()
    return {"status": "ok"}


@app.post("/feedback", response_model=StatusResponse)
def feedback_endpoint(body: FeedbackRequest, _: str = Depends(require_api_key)):
    """
    Save user feedback (thumbs up/down) for a specific reply.
    Jarvis calls this when the user rates Fortune's response.
    Rating: 1 = good, -1 = bad.

    Jarvis JS call:
        await fetch('http://127.0.0.1:8000/feedback', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'X-Fortune-API': KEY },
            body: JSON.stringify({
                thread_id: 'user-42',
                message: 'What is VCB price?',
                reply: 'VCB closed at 59.80...',
                rating: 1
            })
        });
    """
    if body.rating not in (1, -1):
        raise HTTPException(status_code=400, detail="rating must be 1 (good) or -1 (bad)")

    log_training({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "thread_id": body.thread_id,
        "message": body.message,
        "reply": body.reply,
        "feedback": body.rating,
    })

    return {"status": "ok"}


# ─────────────────────────────────────────────────────────────────────────────
# START SERVER
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
