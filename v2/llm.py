"""Minimal Gemini client (OpenAI-compatible endpoint) with a hard call cap and a spend report.

The model is pinned and checked against the key's model list; it never falls back to another model.
"""
from __future__ import annotations

import json
import os
import re
import time

import requests

BASE = "https://generativelanguage.googleapis.com/v1beta/openai"
PINNED_MODEL = "gemini-3.1-flash-lite"
PRICES_PER_M = {"gemini-3.1-flash-lite": (0.25, 1.50)}   # USD per 1M tokens (input, output), checked 2026-11

MAX_CALLS = int(os.environ.get("MAX_LLM_CALLS", "60"))
USAGE = {"calls": 0, "input": 0, "output": 0}


class CallCapReached(RuntimeError):
    pass


def _headers() -> dict:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}


def require_model(name: str = PINNED_MODEL) -> str:
    r = requests.get(f"{BASE}/models", headers=_headers(), timeout=30)
    r.raise_for_status()
    available = {m["id"].removeprefix("models/") for m in r.json().get("data", [])}
    if name not in available:
        raise RuntimeError(f"model '{name}' is not available to this key; available: {sorted(available)}")
    return name


def chat_json(model: str, system: str, user: str, *, max_tokens: int = 2048, tries: int = 4) -> dict:
    if USAGE["calls"] >= MAX_CALLS:
        raise CallCapReached(f"hard cap of {MAX_CALLS} LLM calls reached")
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }
    for attempt in range(tries):
        try:
            r = requests.post(f"{BASE}/chat/completions", headers=_headers(), json=payload, timeout=180)
        except (requests.Timeout, requests.ConnectionError):
            time.sleep(2 ** attempt * 5)
            continue
        if r.status_code == 200:
            body = r.json()
            usage = body.get("usage") or {}
            USAGE["calls"] += 1
            USAGE["input"] += int(usage.get("prompt_tokens") or 0)
            USAGE["output"] += int(usage.get("completion_tokens") or 0)
            content = (body["choices"][0]["message"].get("content") or "").strip()
            if not content:
                raise RuntimeError("empty model response")
            return parse_json(content)
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(min(2 ** attempt * 4, 60))
            continue
        raise RuntimeError(f"Gemini {r.status_code}: {r.text[:300]}")
    raise RuntimeError(f"Gemini still failing after {tries} tries")


def parse_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def spend_line(model: str = PINNED_MODEL) -> str:
    p_in, p_out = PRICES_PER_M.get(model, (0.0, 0.0))
    usd = USAGE["input"] / 1e6 * p_in + USAGE["output"] / 1e6 * p_out
    return (f"{USAGE['calls']} calls, {USAGE['input']:,} input + {USAGE['output']:,} output tokens, "
            f"about ${usd:.4f} at list price ({model})")
