"""
Graph nodes for the Customer Support Agent.

Nodes (in execution order):
  fetch_history   — loads long-term user history into state
  classify_query  — decides simple vs complex (HITL required)
  process_query   — calls LLM to draft a response
  human_review    — interrupts graph for human agent approval (HITL)
  save_history    — persists resolved query to long-term store
"""

from __future__ import annotations

import os
import uuid
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, trim_messages

from agent.memory import load_user_history, save_query_record
from agent.state import AgentState, QueryRecord

# ---------------------------------------------------------------------------
# LLM setup
# ---------------------------------------------------------------------------

def _get_llm() -> ChatOpenAI:
    api_key = os.getenv("OPENAI_API_KEY", "")
    return ChatOpenAI(
        model="gpt-4o-mini",
        api_key=api_key,
        max_tokens=1024,
    )


# ---------------------------------------------------------------------------
# Keywords that indicate a query is too complex for auto-resolution
# ---------------------------------------------------------------------------

_COMPLEX_KEYWORDS = [
    "refund", "billing dispute", "charge", "fraud", "unauthorized",
    "delete account", "cancel subscription", "legal", "lawsuit",
    "data breach", "hack", "compromised", "escalate", "manager",
    "supervisor", "urgent", "critical", "outage", "data loss",
]

_GREETING_PATTERNS = {"hi", "hello", "hey", "good morning", "good afternoon", "good evening", "thanks", "thank you", "bye", "goodbye"}


def _is_complex(text: str) -> bool:
    lower = text.lower()
    return any(kw in lower for kw in _COMPLEX_KEYWORDS)


def _is_greeting(text: str) -> bool:
    return text.strip().lower() in _GREETING_PATTERNS


# ---------------------------------------------------------------------------
# Node: fetch_history
# ---------------------------------------------------------------------------

def fetch_history_node(state: AgentState) -> dict:
    """
    Emit a tool_call AIMessage so that the downstream ToolNode executes
    the fetch_user_history tool. Also pre-loads user_history into state
    so the sidebar can display it without waiting for the tool result.
    """
    user_id = state.get("user_id", "")
    records = load_user_history(user_id)

    tool_call_msg = AIMessage(
        content="",
        tool_calls=[{
            "name": "fetch_user_history",
            "args": {"user_id": user_id},
            "id": f"call_{uuid.uuid4().hex[:8]}",
            "type": "tool_call",
        }],
    )
    return {
        "messages": [tool_call_msg],
        "user_history": records,
    }


# ---------------------------------------------------------------------------
# Node: classify_query
# ---------------------------------------------------------------------------

def classify_query_node(state: AgentState) -> dict:
    """
    Determine whether the latest user message needs human escalation.
    Uses keyword matching; for ambiguous cases, defers to the LLM.
    """
    messages = state.get("messages", [])
    # Find the last human message
    last_human = ""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            last_human = msg.content
            break

    requires_human = _is_complex(last_human)

    # If not caught by keywords, ask the LLM as a secondary check
    if not requires_human and last_human and not _is_greeting(last_human):
        llm = _get_llm()
        check_prompt = (
            "You are a classifier. Reply with exactly 'COMPLEX' if the following customer "
            "support message requires a human agent (e.g., involves refunds, legal issues, "
            "account deletion, security breaches, or the customer explicitly asks to speak "
            "to a human). Otherwise reply with 'SIMPLE'.\n\nMessage: " + last_human
        )
        result = llm.invoke([HumanMessage(content=check_prompt)])
        requires_human = "COMPLEX" in result.content.upper()

    return {"requires_human": requires_human}


# ---------------------------------------------------------------------------
# Node: process_query
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are a helpful customer support assistant for TechTrend Innovations, \
a software solutions company. Be professional, concise, and empathetic.

Common solutions you know:
- Password reset: Direct users to Settings > Security > Reset Password, or visit techtrend.com/reset.
- Account locked: After 5 failed attempts accounts are locked for 30 minutes; users can also email support@techtrend.com.
- Software installation: Download from techtrend.com/downloads; minimum requirements are Windows 10 / macOS 12 / Ubuntu 22.
- Feature requests: Ask users to submit via the in-app feedback button or community.techtrend.com.
- General billing questions (non-disputes): Explain plans and direct to techtrend.com/billing.

If you have user history context, reference it naturally to personalise your response.
Keep responses under 150 words. Do not make up information not listed above."""


def process_query_node(state: AgentState) -> dict:
    """
    Call the LLM to generate a response to the user's query.

    Message trimming: only the last 5 messages (plus the system prompt) are
    sent to the LLM to stay within context limits.
    Filter: pure greeting messages are excluded from LLM context.
    """
    messages = state.get("messages", [])
    last_human = ""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            last_human = msg.content
            break

    # Greeting shortcut — no LLM call needed
    if _is_greeting(last_human):
        greeting_reply = "Hello! Welcome to TechTrend Innovations support. How can I help you today?"
        return {
            "messages": [AIMessage(content=greeting_reply)],
            "pending_resolution": greeting_reply,
        }

    # Extract user history from the most recent ToolMessage (injected by ToolNode)
    # and convert it to a SystemMessage so OpenAI never sees an orphaned ToolMessage.
    history_context = ""
    for msg in reversed(messages):
        if isinstance(msg, ToolMessage):
            history_context = msg.content
            break

    # Keep only plain HumanMessage / AIMessage (no tool_calls) for conversation context.
    # This prevents the "ToolMessage without preceding tool_calls" OpenAI error when
    # trimming cuts the paired AIMessage(tool_calls) but leaves the ToolMessage.
    conversation = [
        m for m in messages
        if isinstance(m, HumanMessage)
        or (isinstance(m, AIMessage) and not getattr(m, "tool_calls", None))
    ]

    # Filter out standalone greetings from context
    conversation = [
        m for m in conversation
        if not (isinstance(m, HumanMessage) and _is_greeting(m.content))
    ]

    # Trim to last 5
    trimmed = conversation[-5:]

    # Build context: history as a SystemMessage, then conversation turns
    context = []
    if history_context:
        context.append(SystemMessage(content=f"[USER HISTORY]\n{history_context}"))
    context.extend(trimmed)

    llm = _get_llm()
    system_instruction = SystemMessage(content=_SYSTEM_PROMPT)
    response = llm.invoke([system_instruction] + context)

    return {
        "messages": [response],
        "pending_resolution": response.content,
    }


# ---------------------------------------------------------------------------
# Node: human_review  (HITL)
# ---------------------------------------------------------------------------

def human_review_node(state: AgentState) -> dict:
    """
    Pause graph execution and wait for a human agent to review the pending
    resolution. Uses LangGraph's interrupt() mechanism.

    The Streamlit UI calls graph.invoke(Command(resume=...)) with one of:
      {"action": "approve"}
      {"action": "edit",   "edited_response": "<new text>"}
      {"action": "reject", "feedback": "<reason>"}
    """
    from langgraph.types import interrupt

    pending = state.get("pending_resolution", "")
    user_query = ""
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            user_query = msg.content
            break

    # Pause and hand control back to the caller (Streamlit UI)
    human_input: dict = interrupt({
        "type": "hitl_review",
        "user_query": user_query,
        "pending_resolution": pending,
        "instructions": (
            "Review the AI-drafted response above. "
            "Choose: approve / edit / reject."
        ),
    })

    action = human_input.get("action", "approve")

    if action == "approve":
        final_response = pending
        human_approved = True
        human_feedback = ""
    elif action == "edit":
        final_response = human_input.get("edited_response", pending)
        human_approved = True
        human_feedback = "Edited by human agent"
    else:  # reject
        final_response = (
            "I'm escalating your query to a human agent who will follow up shortly. "
            "Thank you for your patience."
        )
        human_approved = False
        human_feedback = human_input.get("feedback", "Rejected by human agent")

    return {
        "messages": [AIMessage(content=final_response)],
        "pending_resolution": final_response,
        "human_approved": human_approved,
        "human_feedback": human_feedback,
    }


# ---------------------------------------------------------------------------
# Node: save_history
# ---------------------------------------------------------------------------

def save_history_node(state: AgentState) -> dict:
    """
    Persist the resolved query to the long-term JSON store.
    """
    user_id = state.get("user_id", "")
    requires_human = state.get("requires_human", False)
    pending_resolution = state.get("pending_resolution", "")

    # Find the triggering user query
    user_query = ""
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            user_query = msg.content
            break

    if user_query and not _is_greeting(user_query):
        record = QueryRecord(
            query=user_query,
            resolution=pending_resolution,
            was_escalated=requires_human,
        )
        save_query_record(user_id, record.to_dict())

    # Reset HITL flags for next turn
    return {
        "requires_human": False,
        "pending_resolution": "",
        "human_approved": False,
        "human_feedback": "",
    }
