# nextAttention — Prediction-Driven Conversation Memory

A dual-agent LLM framework that uses **prediction as a trigger** for adaptive conversation summarization.

> **📄 Paper:** [Prediction-Driven Conversation Memory: A Dual-Agent Framework for Adaptive Dialogue Summarization](https://zenodo.org/records/20553586) — Zenodo

## Overview

NextAttention uses two cooperating agents:

- **Agent A (Dialogue)** — Handles user conversation, generates streaming responses using conversation summary + recent history as context.
- **Agent B (Prediction & Memory)** — Predicts the user's next message from **3 different angles** after each assistant reply. When the actual user message diverges from all predictions, triggers a targeted summary regeneration. When predictions match, performs a lightweight incremental update.

This prediction-driven gating reduces unnecessary LLM calls during coherent exchanges while ensuring timely memory refresh on topic shifts.

### Interaction Flow

![Architecture](https://raw.githubusercontent.com/TankTangAI/NextAttention/master/docs/images/fig1.png)

```
User: U_t
  → Agent B (Compare): Compare predictions vs actual U_t
    → similar   → Lightweight summary update (last 2 rounds)
    → dissimilar → Deep summary regeneration (last 10 rounds, divergence-aware prompt)
  → Agent A: Generate streaming response R_t (context: summary + history)
  → Agent B (Predict): Predict next utterance U_{t+1} from 3 angles
User: U_{t+1} ...
```

## Quick Start

### Prerequisites

- Python >= 3.10
- An LLM API key (OpenAI, DeepSeek, or a local Ollama instance)

### Installation

```bash
git clone <repo-url>
cd NextAttention
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your API key and preferred model
```

### Run CLI Interface

```bash
python -m src.main              # New conversation
python -m src.main -c 3         # Resume conversation #3
python -m src.main -v           # Verbose: show all LLM prompts & responses
```

### Run Web Interface

```bash
python -m src.main --web              # Start at http://localhost:8000
python -m src.main --web -p 3000     # Custom port
```

## Configuration

All settings in `.env` (copy from `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_BACKEND` | `openai` | `openai`, `deepseek`, or `ollama` |
| `OPENAI_API_KEY` | — | OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o-mini` | Default OpenAI model |
| `DEEPSEEK_API_KEY` | — | DeepSeek API key |
| `DEEPSEEK_MODEL` | `deepseek-chat` | DeepSeek model |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server address |
| `OLLAMA_MODEL` | `qwen2.5:7b` | Ollama model name |
| `AGENT_A_MODEL` | (auto) | Override Agent A model |
| `AGENT_B_MODEL` | (auto) | Override Agent B model |
| `MAX_HISTORY_MESSAGES` | `20` | History context length for Agent A |

Agent A and Agent B can use **different models** (e.g., powerful for dialogue, cheap for prediction).

## Project Structure

```
NextAttention/
├── src/
│   ├── main.py              # Entry point (CLI & web)
│   ├── config.py            # Environment config
│   ├── agent_a.py           # Dialogue agent (streaming response)
│   ├── agent_b.py           # Prediction & summary agent (3-angle)
│   ├── debug.py             # Debug logging for LLM calls
│   ├── api.py               # FastAPI backend (REST + SSE streaming)
│   ├── db/
│   │   ├── models.py        # SQLAlchemy ORM (conversation, message, prediction, summary)
│   │   └── repository.py    # Data access layer
│   ├── llm/
│   │   ├── base.py          # Abstract LLM backend interface
│   │   ├── openai_backend.py
│   │   ├── deepseek_backend.py
│   │   └── ollama_backend.py
│   └── ui/
│       ├── app.py           # Terminal UI (rich + prompt_toolkit)
│       ├── renderer.py      # Markdown rendering, panels
│       └── web/
│           └── index.html   # Web chat interface (3-column layout)
├── requirements.txt
├── pyproject.toml
└── .env.example
```

## Database Schema

SQLite database at `conversations.db`:

| Table | Key Fields |
|-------|-----------|
| `conversation` | id, title, created_at |
| `message` | id, conversation_id, role (user/assistant), content |
| `prediction` | id, conversation_id, predicted_content (JSON array of 3), actual_content, similarity_result, llm_reason |
| `summary` | id, conversation_id, content, version (incremental) |

## Web Interface

Three-column layout at `http://localhost:8000`:

| Left | Center | Right |
|------|--------|-------|
| Conversation list | Chat with streaming Markdown | LLM interaction details |
| New chat button | Agent B predictions inline | Summary (click to expand) |
| Message count | Enter sends, Shift+Enter newline | Prediction history with results |

### API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/conversations` | List all conversations |
| `POST` | `/api/conversations` | Create new conversation |
| `GET` | `/api/conversations/{id}` | Full detail: messages, predictions, summaries |
| `POST` | `/api/conversations/{id}/chat` | Send message, SSE streaming response |
| `GET` | `/api/conversations/{id}/summary` | Current summary |

## CLI Commands

Inside the terminal interface:

| Command | Action |
|---------|--------|
| `/summary` | Show current conversation summary |
| `/list` | List all past conversations |
| `/new` | Start a new conversation |
| `/exit` | Exit |

**Input**:
- `Enter` — Send message
- `Alt+Enter` — Insert newline

## How It Works

### Multi-Angle Prediction

After each assistant reply, Agent B predicts the user's next message from **3 perspectives** in a single LLM call:

1. **Topic Continuation** — User naturally extends the current topic.
2. **Critical Divergence** — User disagrees or pivots direction.
3. **Topic Shift** — User introduces an entirely new topic.

### Similarity Judgment

When the actual user message arrives, Agent B sends all 3 predictions plus the actual message to the LLM:

- **Any prediction matches → "similar"** — Lightweight summary update (last 2 rounds, 4 messages).
- **All predictions miss → "dissimilar"** — Deep summary regeneration (last 10 rounds, 20 messages) with a divergence-aware prompt that includes the prediction failure as context.

### Summary Strategy

| Case | History Scope | Prompt |
|------|--------------|--------|
| similar | Last 2 rounds | Standard update: refresh summary with recent exchanges |
| dissimilar | Last 10 rounds | Divergence-aware: include predicted vs actual, analyze turning point |

## License

MIT