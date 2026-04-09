"""
StateGraph assembly for the Customer Support Agent.

Graph flow:
  START
    └─► fetch_history
          └─► classify_query
                └─► process_query
                      ├─► [simple]  save_history ──► END
                      └─► [complex] human_review
                                        └─► save_history ──► END

The graph is compiled with a MemorySaver checkpointer so that each
(user_id, thread_id) pair has an isolated, persistent conversation state.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from agent.memory import memory_saver
from agent.nodes import (
    classify_query_node,
    fetch_history_node,
    human_review_node,
    process_query_node,
    save_history_node,
)
from agent.state import AgentState
from agent.tools import fetch_user_history


def _route_after_process(state: AgentState) -> str:
    """Conditional edge: escalate to human_review or go straight to save_history."""
    return "human_review" if state.get("requires_human") else "save_history"


def build_graph():
    """Construct and compile the customer support StateGraph."""
    builder = StateGraph(AgentState)

    # Register nodes
    builder.add_node("fetch_history", fetch_history_node)
    builder.add_node("fetch_history_tool", ToolNode([fetch_user_history]))
    builder.add_node("classify_query", classify_query_node)
    builder.add_node("process_query", process_query_node)
    builder.add_node("human_review", human_review_node)
    builder.add_node("save_history", save_history_node)

    # Edges
    builder.add_edge(START, "fetch_history")
    builder.add_edge("fetch_history", "fetch_history_tool")
    builder.add_edge("fetch_history_tool", "classify_query")
    builder.add_edge("classify_query", "process_query")

    # Conditional branch after LLM response
    builder.add_conditional_edges(
        "process_query",
        _route_after_process,
        {"human_review": "human_review", "save_history": "save_history"},
    )

    builder.add_edge("human_review", "save_history")
    builder.add_edge("save_history", END)

    # Compile with MemorySaver for per-thread checkpointing
    return builder.compile(checkpointer=memory_saver)


# Module-level singleton — import this in app.py
graph = build_graph()
