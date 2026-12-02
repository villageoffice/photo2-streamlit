"""Shared in-memory inbox: the phone drops a photo under a code, the PC picks it up.

One Streamlit server process serves every browser session, so a cached module-level
store is visible to both the phone and the laptop. Photos live in memory only.
"""
from __future__ import annotations

import threading
import time
from collections import deque

import streamlit as st

import scanner

CODE_TTL = 3 * 60 * 60   # a code expires 3 hours after the PC page last checked it
MAX_PER_CODE = 8
MAX_CODES = 300
MAX_BYTES = 40 * 1024 * 1024


@st.cache_resource
def _store() -> dict:
    return {"lock": threading.Lock(), "codes": {}}


def register(code: str) -> None:
    """Called by the PC page; keeps its code alive."""
    s, now = _store(), time.time()
    with s["lock"]:
        for c in [c for c, v in s["codes"].items() if now - v["seen"] > CODE_TTL]:
            del s["codes"][c]
        if code not in s["codes"] and len(s["codes"]) >= MAX_CODES:
            del s["codes"][min(s["codes"], key=lambda c: s["codes"][c]["seen"])]
        entry = s["codes"].setdefault(code, {"seen": now, "photos": deque(maxlen=MAX_PER_CODE)})
        entry["seen"] = now


def exists(code: str) -> bool:
    s = _store()
    with s["lock"]:
        return code in s["codes"]


def push(code: str, data: bytes) -> str:
    """Returns 'ok', 'bad_code', 'too_big' or 'bad_image'."""
    if len(data) > MAX_BYTES:
        return "too_big"
    if not exists(code):
        return "bad_code"
    try:
        jpeg = scanner.normalize_upload(data)
    except ValueError:
        return "bad_image"
    s = _store()
    with s["lock"]:
        entry = s["codes"].get(code)
        if entry is None:
            return "bad_code"
        entry["photos"].append(jpeg)
    return "ok"


def count(code: str) -> int:
    register(code)
    s = _store()
    with s["lock"]:
        return len(s["codes"][code]["photos"])


def pop(code: str):
    s = _store()
    with s["lock"]:
        entry = s["codes"].get(code)
        return entry["photos"].popleft() if entry and entry["photos"] else None
