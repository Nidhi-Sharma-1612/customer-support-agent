"""
Streamlit UI for the TechTrend Innovations Customer Support Agent.

Layout:
  Sidebar  — user login, session info, long-term history summary
  Main     — chat interface
  HITL bar — appears at top when a query needs human agent review
"""

from __future__ import annotations

import uuid

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command
from agent.state import validate_state

load_dotenv()

# Must be the first Streamlit call
st.set_page_config(
    page_title="TechTrend Support",
    page_icon="🛠️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Lazy-import the compiled graph (avoids import-time API key errors)
# ---------------------------------------------------------------------------

@st.cache_resource
def get_graph():
    from agent.graph import graph  # noqa: PLC0415
    return graph


# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    .user-bubble {
        background: #DCF8C6;
        border-radius: 12px 12px 2px 12px;
        padding: 10px 14px;
        margin: 4px 0;
        max-width: 75%;
        margin-left: auto;
        word-wrap: break-word;
    }
    .bot-bubble {
        background: #F0F0F0;
        border-radius: 12px 12px 12px 2px;
        padding: 10px 14px;
        margin: 4px 0;
        max-width: 75%;
        word-wrap: break-word;
    }
    .hitl-box {
        background: #FFF3CD;
        border: 2px solid #FFC107;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .status-pill-auto {
        display: inline-block;
        background: #D4EDDA;
        color: #155724;
        border-radius: 20px;
        padding: 2px 12px;
        font-size: 0.8em;
    }
    .status-pill-escalated {
        display: inline-block;
        background: #F8D7DA;
        color: #721C24;
        border-radius: 20px;
        padding: 2px 12px;
        font-size: 0.8em;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------

def _init_session() -> None:
    if "user_id" not in st.session_state:
        st.session_state.user_id = ""
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "chat_history" not in st.session_state:
        # list of {"role": "user"|"assistant", "content": str, "escalated": bool}
        st.session_state.chat_history = []
    if "awaiting_hitl" not in st.session_state:
        st.session_state.awaiting_hitl = False
    if "hitl_data" not in st.session_state:
        st.session_state.hitl_data = {}
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False


_init_session()


# ---------------------------------------------------------------------------
# Helper: run graph for a new user message
# ---------------------------------------------------------------------------

def send_message(user_text: str) -> None:
    """Invoke the graph with a new user message and handle the response."""
    graph = get_graph()
    config = {
        "configurable": {
            "thread_id": st.session_state.thread_id,
        }
    }

    # Add user message to display history
    st.session_state.chat_history.append({"role": "user", "content": user_text, "escalated": False})

    input_state = {
        "messages": [HumanMessage(content=user_text)],
        "user_id": st.session_state.user_id,
        "thread_id": st.session_state.thread_id,
        "user_history": [],
        "requires_human": False,
        "pending_resolution": "",
        "human_approved": False,
        "human_feedback": "",
    }

    try:
        validate_state(input_state)
        result = graph.invoke(input_state, config=config)
    except Exception as e:
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": f"Sorry, an error occurred: {e}",
            "escalated": False,
        })
        return

    _handle_result(result, config)


def _handle_result(result: dict, config: dict) -> None:
    """Process a graph result — either a final state or an interrupt."""
    # LangGraph wraps interrupt results; check for __interrupt__ key
    if "__interrupt__" in result:
        interrupt_payload = result["__interrupt__"]
        # interrupt_payload is a tuple of Interrupt objects
        if isinstance(interrupt_payload, (list, tuple)) and interrupt_payload:
            hitl_info = interrupt_payload[0].value  # type: ignore[attr-defined]
        else:
            hitl_info = {"pending_resolution": "", "user_query": ""}

        st.session_state.awaiting_hitl = True
        st.session_state.hitl_data = {
            "pending_resolution": hitl_info.get("pending_resolution", ""),
            "user_query": hitl_info.get("user_query", ""),
            "config": config,
        }
    else:
        # Normal completion — extract final AI message
        messages = result.get("messages", [])
        requires_human = result.get("requires_human", False)

        final_ai = ""
        for msg in reversed(messages):
            if isinstance(msg, AIMessage):
                final_ai = msg.content
                break

        if final_ai:
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": final_ai,
                "escalated": requires_human,
            })


def resume_after_hitl(action: str, edited_response: str = "", feedback: str = "") -> None:
    """Resume the graph after a human agent decision."""
    graph = get_graph()
    config = st.session_state.hitl_data.get("config", {})

    resume_value: dict = {"action": action}
    if action == "edit":
        resume_value["edited_response"] = edited_response
    elif action == "reject":
        resume_value["feedback"] = feedback

    try:
        result = graph.invoke(Command(resume=resume_value), config=config)
    except Exception as e:
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": f"Error resuming after review: {e}",
            "escalated": False,
        })
        st.session_state.awaiting_hitl = False
        st.session_state.hitl_data = {}
        return

    st.session_state.awaiting_hitl = False
    st.session_state.hitl_data = {}
    _handle_result(result, config)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🛠️ TechTrend Support")
    st.markdown("---")

    if not st.session_state.logged_in:
        uid_input = st.text_input("Enter your User ID to start:", placeholder="e.g. user_001")
        if st.button("Start Session", use_container_width=True) and uid_input.strip():
            st.session_state.user_id = uid_input.strip()
            st.session_state.logged_in = True
            st.rerun()
    else:
        st.success(f"Logged in as: **{st.session_state.user_id}**")
        st.caption(f"Session: `{st.session_state.thread_id[:8]}…`")

        # Long-term history preview
        from agent.memory import load_user_history  # noqa: PLC0415
        history = load_user_history(st.session_state.user_id)
        st.markdown("---")
        st.subheader("Your History")
        if history:
            for rec in history[-5:]:
                escaped = rec.get('query', '')[:60].replace('<', '&lt;').replace('>', '&gt;')
                pill = (
                    '<span class="status-pill-escalated">escalated</span>'
                    if rec.get("was_escalated")
                    else '<span class="status-pill-auto">auto</span>'
                )
                st.markdown(f"{pill} {escaped}…", unsafe_allow_html=True)
        else:
            st.caption("No previous interactions.")

        st.markdown("---")
        if st.button("New Session", use_container_width=True):
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.chat_history = []
            st.session_state.awaiting_hitl = False
            st.session_state.hitl_data = {}
            st.rerun()

        if st.button("Log Out", use_container_width=True):
            for key in ["user_id", "thread_id", "chat_history", "awaiting_hitl", "hitl_data", "logged_in"]:
                st.session_state.pop(key, None)
            st.rerun()


# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------

st.title("TechTrend Innovations — Customer Support")

if not st.session_state.logged_in:
    st.info("Please enter your User ID in the sidebar to begin.")
    st.stop()

# HITL review panel (shown at top when escalated)
if st.session_state.awaiting_hitl:
    hitl = st.session_state.hitl_data
    st.markdown(
        f"""
        <div class="hitl-box">
        <strong>⚠️ Human Agent Review Required</strong><br>
        <b>User query:</b> {hitl.get('user_query', '')}<br><br>
        <b>AI-drafted response:</b><br>{hitl.get('pending_resolution', '')}
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("✅ Approve", use_container_width=True):
            resume_after_hitl("approve")
            st.rerun()

    with col2:
        edited = st.text_area("Edit response:", value=hitl.get("pending_resolution", ""), height=100, key="hitl_edit")
        if st.button("✏️ Submit Edit", use_container_width=True):
            resume_after_hitl("edit", edited_response=edited)
            st.rerun()

    with col3:
        rejection_note = st.text_input("Rejection reason:", key="hitl_reject_reason")
        if st.button("❌ Reject & Escalate", use_container_width=True):
            resume_after_hitl("reject", feedback=rejection_note)
            st.rerun()

    st.markdown("---")

# Chat messages
chat_container = st.container()
with chat_container:
    if not st.session_state.chat_history:
        st.markdown(
            "<div class='bot-bubble'>👋 Hello! I'm the TechTrend support assistant. "
            "How can I help you today?</div>",
            unsafe_allow_html=True,
        )
    else:
        for entry in st.session_state.chat_history:
            if entry["role"] == "user":
                st.markdown(
                    f"<div class='user-bubble'>{entry['content']}</div>",
                    unsafe_allow_html=True,
                )
            else:
                pill = (
                    '<span class="status-pill-escalated">escalated</span> '
                    if entry.get("escalated")
                    else '<span class="status-pill-auto">auto-resolved</span> '
                )
                st.markdown(
                    f"{pill}<div class='bot-bubble'>{entry['content']}</div>",
                    unsafe_allow_html=True,
                )

# Input row
st.markdown("---")
with st.form("chat_form", clear_on_submit=True):
    col_input, col_send = st.columns([5, 1])
    with col_input:
        user_input = st.text_input(
            "Your message",
            placeholder="e.g. How do I reset my password?",
            label_visibility="collapsed",
            disabled=st.session_state.awaiting_hitl,
        )
    with col_send:
        submitted = st.form_submit_button(
            "Send",
            use_container_width=True,
            disabled=st.session_state.awaiting_hitl,
        )

if submitted and user_input.strip():
    send_message(user_input.strip())
    st.rerun()

if st.session_state.awaiting_hitl:
    st.warning("Waiting for human agent review before processing new messages.")
