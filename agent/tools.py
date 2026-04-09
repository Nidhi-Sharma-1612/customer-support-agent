"""
LangChain tools available to the customer support agent.
"""

from __future__ import annotations

from langchain_core.tools import tool

from agent.memory import load_user_history


@tool
def fetch_user_history(user_id: str) -> str:
    """
    Retrieve the past support query history for a given user.

    Returns a human-readable summary of previous interactions so the LLM can
    personalise its response (e.g. "Last time you asked about billing…").
    Returns a message indicating no history when none exists.
    """
    records = load_user_history(user_id)
    if not records:
        return f"No previous support history found for user '{user_id}'."

    lines = [f"Support history for user '{user_id}' ({len(records)} interaction(s)):"]
    for i, rec in enumerate(records[-5:], 1):  # show last 5 at most
        escalated = " [escalated]" if rec.get("was_escalated") else ""
        lines.append(
            f"  {i}. [{rec.get('timestamp', 'unknown time')}]{escalated}\n"
            f"     Query: {rec.get('query', '')}\n"
            f"     Resolution: {rec.get('resolution', '')}"
        )
    return "\n".join(lines)
