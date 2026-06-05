"""
TUI application — the main interactive loop.

Uses prompt_toolkit for input and rich for output display,
alternating between the two to create a Codex-like terminal experience.
"""

from typing import Optional
from prompt_toolkit import PromptSession
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.styles import Style
from prompt_toolkit.key_binding import KeyBindings
from rich.live import Live
from rich.panel import Panel
from rich.text import Text
from rich.markdown import Markdown
from rich.console import Group
from sqlalchemy.orm import Session

from src.llm.base import LLMBackend
from src.agent_a import AgentA
from src.agent_b import AgentB
from src.db import repository as repo
from src.db.models import get_session, init_db
from src.ui.renderer import (
    console,
    render_user_message,
    render_assistant_message,
    render_streaming_chunk,
    render_status_bar,
    render_agent_b_status,
    render_summary_panel,
    render_conversation_list,
)

# ── prompt_toolkit style ──────────────────────────────────────

PROMPT_STYLE = Style.from_dict({
    "prompt": "bold cyan",
    "input": "",
    "toolbar": "bg:#1a1a2e #888888",
})


def _create_keybindings() -> KeyBindings:
    kb = KeyBindings()

    @kb.add("escape", "enter")
    def _(event):
        """Alt+Enter to insert a newline."""
        event.current_buffer.insert_text("\n")

    return kb


# ── Input helpers ─────────────────────────────────────────────

def _get_user_input(session: PromptSession) -> Optional[str]:
    """Get multiline user input. Enter submits, Alt+Enter inserts newline."""
    try:
        text = session.prompt(
            [("class:prompt", ">>> ")],
            style=PROMPT_STYLE,
            multiline=False,
            key_bindings=_create_keybindings(),
        )
        return text.strip() if text else None
    except (EOFError, KeyboardInterrupt):
        return None


# ── Display helpers ───────────────────────────────────────────

def _display_conversation(
    session: Session,
    conv_id: int,
    agent_a_model: str,
    agent_b_model: str,
    backend_name: str,
):
    """Render the full conversation history so far."""
    messages = repo.get_all_messages(session, conv_id)
    summary = repo.get_latest_summary(session, conv_id)

    renderables = []

    # Show summary if available
    if summary and summary.content:
        renderables.append(render_summary_panel(summary.content, summary.version))
        renderables.append(Text(""))  # spacer

    # Show messages
    for msg in messages:
        if msg.role == "user":
            renderables.append(render_user_message(msg.content))
        else:
            renderables.append(render_assistant_message(msg.content))
        renderables.append(Text(""))  # spacer

    # Status bar
    msg_count = len(messages)
    turns = msg_count // 2
    sv = summary.version if summary else 0
    renderables.append(render_status_bar(agent_a_model, turns, sv, backend_name))

    console.print(Panel(Group(*renderables), box=None, padding=(1, 2)))


def _display_streaming_response(
    conv_id: int,
    session: Session,
    agent_a: AgentA,
    user_message: str,
    max_history: int,
):
    """Stream the assistant response using rich Live."""
    accumulated = ""
    panel = Panel(
        Markdown("▌", code_theme="monokai"),
        title="Assistant",
        title_align="left",
        border_style="dim green",
        padding=(1, 2),
    )

    with Live(panel, console=console, refresh_per_second=20, transient=False) as live:
        for token in agent_a.respond_stream(session, conv_id, user_message, max_history):
            accumulated += token
            live.update(Panel(
                Markdown(accumulated + "▌", code_theme="monokai"),
                title="Assistant",
                title_align="left",
                border_style="dim green",
                padding=(1, 2),
            ))

    return accumulated


def _display_agent_b_status(result: str, reason: str):
    """Show Agent B's comparison result."""
    status = render_agent_b_status(result, reason)
    if status.plain:
        console.print(status)


# ── Slash command handlers ────────────────────────────────────

def _handle_summary(session: Session, conv_id: int):
    """Show the current summary."""
    summary = repo.get_latest_summary(session, conv_id)
    if summary and summary.content:
        console.print(render_summary_panel(summary.content, summary.version))
    else:
        console.print(Text("No summary yet.", style="dim"))


def _handle_list(session: Session):
    """List past conversations."""
    convs = repo.list_conversations(session)
    if convs:
        console.print(render_conversation_list(convs))
    else:
        console.print(Text("No past conversations.", style="dim"))


def _handle_new(session: Session) -> int:
    """Create a new conversation and return its ID."""
    conv = repo.create_conversation(session)
    return conv.id


# ── Main loop ─────────────────────────────────────────────────

def run_app(
    agent_a: AgentA,
    agent_b: AgentB,
    backend: LLMBackend,
    backend_name: str,
    agent_a_model: str,
    agent_b_model: str,
    max_history: int,
    conv_id: Optional[int] = None,
):
    """Run the main conversation loop."""
    init_db()
    session: Session = get_session()
    prompt_session = PromptSession(history=InMemoryHistory())

    # Create or resume conversation
    if conv_id is not None:
        conv = repo.get_conversation(session, conv_id)
        if not conv:
            console.print(Text(f"Conversation {conv_id} not found. Creating new.", style="yellow"))
            conv = repo.create_conversation(session)
    else:
        conv = repo.create_conversation(session)

    conv_id = conv.id
    console.print(Text(f"Conversation #{conv_id} started.", style="dim"))
    console.print(Text(f"Backend: {backend_name} | Agent A: {agent_a_model} | Agent B: {agent_b_model}", style="dim"))
    console.print(Text("Type /summary, /list, /new, or /exit. Enter submits, Alt+Enter for newline.", style="dim"))
    console.print(Text("─" * 60, style="dim"))

    # Variables for Agent B's deferred prediction comparison
    has_prediction = False

    while True:
        # ── Get user input ──
        user_input = _get_user_input(prompt_session)

        if user_input is None:
            break

        # ── Handle slash commands ──
        cmd = user_input.lower().strip()
        if cmd == "/exit":
            break
        elif cmd == "/summary":
            _handle_summary(session, conv_id)
            continue
        elif cmd == "/list":
            _handle_list(session)
            continue
        elif cmd == "/new":
            conv = repo.create_conversation(session)
            conv_id = conv.id
            has_prediction = False
            console.print(Text(f"New conversation #{conv_id} started.", style="dim"))
            continue

        # ── Agent B: Compare prediction with actual ──
        if has_prediction:
            result = agent_b.compare_and_update(session, conv_id, user_input)
            _display_agent_b_status(result["similarity"], result["reason"])
        # else: first message, no prediction to compare

        # ── Save user message ──
        repo.add_message(session, conv_id, "user", user_input)

        # ── Agent A: Generate streaming response ──
        console.print()  # spacer
        reply = _display_streaming_response(conv_id, session, agent_a, user_input, max_history)

        # ── Save assistant message ──
        repo.add_message(session, conv_id, "assistant", reply)

        # ── Auto-title on first exchange ──
        if not conv.title and repo.message_count(session, conv_id) >= 2:
            title = user_input[:60].replace("\n", " ")
            repo.update_conversation_title(session, conv_id, title)

        # ── Agent B: Predict next user message ──
        predictions = agent_b.predict_next(session, conv_id, reply)
        has_prediction = True
        if len(predictions) == 3:
            console.print(Text(f"  predicted [延续]: \"" + predictions[0][:60] + ("..." if len(predictions[0]) > 60 else "") + "\"", style="dim italic"))
            console.print(Text(f"  predicted [转折]: \"" + predictions[1][:60] + ("..." if len(predictions[1]) > 60 else "") + "\"", style="dim italic"))
            console.print(Text(f"  predicted [新向]: \"" + predictions[2][:60] + ("..." if len(predictions[2]) > 60 else "") + "\"", style="dim italic"))
        else:
            console.print(Text(f"  predicted: {predictions}", style="dim italic"))

    session.close()
    console.print(Text("\nGoodbye.", style="dim"))

