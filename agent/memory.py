"""
Memory management for the Customer Support Agent.

Short-term memory  — LangGraph MemorySaver (in-memory checkpointer).
                     Persists the full AgentState per thread_id for the
                     lifetime of the running process.

Long-term memory   — JSON file store (user_data.json) keyed by user_id.
                     Persists user_history across sessions and restarts.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver

# ---------------------------------------------------------------------------
# Short-term: MemorySaver instance (shared across graph compilations)
# ---------------------------------------------------------------------------

# A single shared MemorySaver — callers import this directly.
memory_saver = MemorySaver()


# ---------------------------------------------------------------------------
# Long-term: JSON file store
# ---------------------------------------------------------------------------

_DATA_FILE = Path(__file__).parent.parent / "user_data.json"


def _load_all() -> dict[str, Any]:
    """Load the entire user_data.json file, returning {} on missing/corrupt."""
    if not _DATA_FILE.exists():
        return {}
    try:
        with open(_DATA_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def _save_all(data: dict[str, Any]) -> None:
    """Atomically write the full data dict back to disk."""
    tmp = _DATA_FILE.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp.replace(_DATA_FILE)


def load_user_history(user_id: str) -> list[dict]:
    """Return the list of QueryRecord dicts for *user_id* (may be empty)."""
    data = _load_all()
    return data.get(user_id, {}).get("history", [])


def save_query_record(user_id: str, record: dict) -> None:
    """Append a single QueryRecord dict to *user_id*'s history."""
    data = _load_all()
    if user_id not in data:
        data[user_id] = {"history": []}
    data[user_id]["history"].append(record)
    _save_all(data)


def get_user_profile(user_id: str) -> dict:
    """Return stored profile fields for *user_id*, or a blank profile."""
    data = _load_all()
    return data.get(user_id, {}).get("profile", {"user_id": user_id, "name": "", "email": ""})


def save_user_profile(user_id: str, profile: dict) -> None:
    """Persist profile fields for *user_id*."""
    data = _load_all()
    if user_id not in data:
        data[user_id] = {"history": []}
    data[user_id]["profile"] = profile
    _save_all(data)
