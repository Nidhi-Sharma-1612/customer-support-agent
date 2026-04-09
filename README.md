# TechTrend Innovations — Customer Support Agent

An AI-powered customer support agent built with **LangGraph** and **Streamlit**.

**Live Demo:** [https://customer-support-agent-tmgxmpeymasldwmnufqedr.streamlit.app/](https://customer-support-agent-tmgxmpeymasldwmnufqedr.streamlit.app/)

## Features

| Feature           | Details                                                                               |
| ----------------- | ------------------------------------------------------------------------------------- |
| Short-term memory | Current session messages (trimmed to last 5) via `MemorySaver`                        |
| Long-term memory  | Per-user query history persisted in `user_data.json` across sessions                  |
| HITL escalation   | Complex queries (billing disputes, account deletion, security) pause for human review |
| Multiple schemas  | `UserProfile` and `QueryRecord` TypedDict / dataclass schemas                         |
| State validation  | `validate_state()` checks field types on entry                                        |
| Streamlit UI      | Chat interface + sidebar history + human agent review panel                           |

## Project Structure

```
customer-support-agent/
├── agent/
│   ├── __init__.py
│   ├── state.py       # AgentState, UserProfile, QueryRecord schemas
│   ├── memory.py      # MemorySaver + JSON long-term store
│   ├── tools.py       # fetch_user_history LangChain tool
│   ├── nodes.py       # Graph nodes: fetch_history, classify_query, process_query,
│   │                  #              human_review, save_history
│   └── graph.py       # StateGraph assembly
├── app.py             # Streamlit UI
├── user_data.json     # Auto-created at runtime; long-term user history store
├── requirements.txt
├── .env               # Your API keys (not committed)
├── .env.example       # Template
└── .gitignore
```

## Quick Start

### 1. Create and activate a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set your API key

```bash
# Copy the example file
cp .env.example .env
# Then open .env and replace the placeholder with your real key
```

Your `.env` should look like:

```
OPENAI_API_KEY=sk-...
```

### 4. Run the app

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

## How to use

1. Enter a **User ID** in the sidebar (any string, e.g. `alice` or `user_001`).
2. Type a query in the chat box and press **Send**.
3. **Simple queries** (password reset, installation help, feature requests) are answered automatically.
4. **Complex queries** (refunds, account deletion, security issues) trigger the **HITL review panel**:
   - **Approve** — send the AI's draft as-is.
   - **Edit** — modify the draft before sending.
   - **Reject** — discard the draft; a human follow-up message is sent.
5. Return with the same User ID to see your conversation history in the sidebar.

## Graph Flow

```
START
  └─► fetch_history          (emits tool_call for fetch_user_history)
        └─► fetch_history_tool  (ToolNode: executes tool, injects ToolMessage)
              └─► classify_query  (simple vs complex)
                    └─► process_query   (LLM response + message trimming)
                          ├─► [simple]  save_history ──► END
                          └─► [complex] human_review (interrupt)
                                            └─► save_history ──► END
```
