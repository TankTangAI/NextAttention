"""TUI rendering utilities using Rich."""

from rich.console import Console, RenderableType
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text
from rich.table import Table
from rich import box

console = Console()


def render_markdown(content: str) -> Markdown:
    """Render a string as Rich Markdown."""
    return Markdown(content, code_theme="monokai")


def render_user_message(content: str) -> Panel:
    """Render a user message panel."""
    md = Markdown(content)
    return Panel(
        md,
        title="You",
        title_align="left",
        border_style="dim blue",
        box=box.ROUNDED,
        padding=(1, 2),
    )


def render_assistant_message(content: str) -> Panel:
    """Render an assistant message panel."""
    md = Markdown(content, code_theme="monokai")
    return Panel(
        md,
        title="Assistant",
        title_align="left",
        border_style="dim green",
        box=box.ROUNDED,
        padding=(1, 2),
    )


def render_streaming_chunk(accumulated: str) -> Markdown:
    """Render the accumulated text during streaming."""
    return Markdown(accumulated, code_theme="monokai")


def render_status_bar(
    model: str,
    turns: int,
    summary_version: int,
    backend_name: str,
) -> Table:
    """Render a compact status bar."""
    table = Table.grid(padding=(0, 3))
    table.add_row(
        Text(f"model: {model}", style="dim"),
        Text(f"turns: {turns}", style="dim"),
        Text(f"summary v{summary_version}", style="dim"),
        Text(f"backend: {backend_name}", style="dim"),
    )
    return table


def render_agent_b_status(result: str, reason: str = "") -> Text:
    """Render Agent B's prediction comparison result."""
    if result == "similar":
        text = Text("✓ Prediction matched", style="dim green")
    elif result == "dissimilar":
        text = Text("✗ Prediction diverged — summary updated", style="dim yellow")
    elif result == "no_prediction":
        return Text("")
    else:
        text = Text(f"Agent B: {result}", style="dim")

    if reason:
        text.append(f" ({reason})", style="dim italic")
    return text


def render_summary_panel(content: str, version: int) -> Panel:
    """Render a summary display panel."""
    md = Markdown(content)
    return Panel(
        md,
        title=f"Summary (v{version})",
        title_align="left",
        border_style="bold yellow",
        box=box.ROUNDED,
        padding=(1, 2),
    )


def render_conversation_list(conversations: list) -> Table:
    """Render a table of past conversations."""
    table = Table(title="Past Conversations", box=box.ROUNDED)
    table.add_column("ID", style="dim", width=6)
    table.add_column("Title", style="white")
    table.add_column("Messages", justify="right", width=10)
    table.add_column("Updated", style="dim", width=22)

    for conv in conversations:
        msg_count = len(conv.messages) if conv.messages else 0
        updated = conv.updated_at.strftime("%Y-%m-%d %H:%M") if conv.updated_at else ""
        title = conv.title or "（Untitled）"
        table.add_row(str(conv.id), title, str(msg_count), updated)

    return table
