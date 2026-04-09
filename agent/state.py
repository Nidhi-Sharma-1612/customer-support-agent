"""
State schema for the Customer Support Agent.

Two schemas are defined to separate concerns:
  - UserProfile: personal user metadata
  - QueryRecord: a single resolved support interaction

AgentState combines short-term (messages) and long-term (user_history) memory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated, Any

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


# ---------------------------------------------------------------------------
# Sub-schemas
# ---------------------------------------------------------------------------

@dataclass
class UserProfile:
    """Personal info schema for a user."""
    user_id: str
    name: str = ""
    email: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.user_id, str) or not self.user_id.strip():
            raise ValueError("user_id must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        return {"user_id": self.user_id, "name": self.name, "email": self.email}


@dataclass
class QueryRecord:
    """A single resolved support query stored in long-term memory."""
    query: str
    resolution: str
    was_escalated: bool = False
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "resolution": self.resolution,
            "was_escalated": self.was_escalated,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QueryRecord":
        return cls(
            query=data.get("query", ""),
            resolution=data.get("resolution", ""),
            was_escalated=data.get("was_escalated", False),
            timestamp=data.get("timestamp", datetime.utcnow().isoformat()),
        )


# ---------------------------------------------------------------------------
# Main AgentState
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    """
    Full state for the customer support agent.

    Short-term memory:
      messages — current session conversation, managed by add_messages reducer.

    Long-term memory:
      user_history — list of QueryRecord dicts loaded from persistent store.

    Control fields:
      requires_human      — True when the query must be escalated.
      pending_resolution  — LLM-drafted response awaiting human approval.
      human_approved      — Whether the human agent approved the resolution.
      human_feedback      — Optional edits / notes from the human agent.
    """
    # Short-term: append-only via reducer; trimmed in process_query node
    messages: Annotated[list[BaseMessage], add_messages]

    # Identity / session metadata
    user_id: str
    thread_id: str

    # Long-term: list of QueryRecord dicts
    user_history: list[dict]

    # HITL control
    requires_human: bool
    pending_resolution: str
    human_approved: bool
    human_feedback: str


def validate_state(state: dict) -> None:
    """Raise ValueError if required fields have wrong types."""
    if not isinstance(state.get("user_id", ""), str):
        raise ValueError("user_id must be a string")
    if not isinstance(state.get("messages", []), list):
        raise ValueError("messages must be a list")
    if not isinstance(state.get("user_history", []), list):
        raise ValueError("user_history must be a list")


def default_agent_state(user_id: str, thread_id: str) -> dict:
    """Return a fresh AgentState dict with sensible defaults."""
    return {
        "messages": [],
        "user_id": user_id,
        "thread_id": thread_id,
        "user_history": [],
        "requires_human": False,
        "pending_resolution": "",
        "human_approved": False,
        "human_feedback": "",
    }
