"""Debug logging for LLM prompts and responses."""

from rich.panel import Panel
from rich.text import Text
from rich.syntax import Syntax
from rich.console import Console

_console = Console()


def log_prompt(label: str, messages: list[dict], model: str = ""):
    """Log a prompt sent to LLM."""
    _console.print()
    panel_title = f"[bold yellow]LLM → {label}[/]"
    if model:
        panel_title += f"  [dim](model: {model})[/]"

    parts = []
    for i, msg in enumerate(messages):
        role = msg["role"].upper()
        role_color = "cyan" if role == "SYSTEM" else "green" if role == "USER" else "blue"
        parts.append(Text(f"\n── {role} ──", style=f"bold {role_color}"))
        parts.append(Text(msg["content"]))

    content = Text.assemble(*parts)
    _console.print(Panel(content, title=panel_title, border_style="yellow", padding=(1, 2)))


def log_response(label: str, content: str, model: str = ""):
    """Log an LLM response."""
    panel_title = f"[bold magenta]LLM ← {label}[/]"
    if model:
        panel_title += f"  [dim](model: {model})[/]"
    _console.print(
        Panel(Text(content), title=panel_title, border_style="magenta", padding=(1, 2))
    )


def log_judgment(label: str, predicted: str, actual: str, result: str, reason: str):
    """Log Agent B's similarity judgment."""
    _console.print()
    content = Text()
    content.append("Predicted: ", style="dim")
    content.append(f"{predicted}\n", style="italic")
    content.append("Actual:    ", style="dim")
    content.append(f"{actual}\n", style="italic")
    content.append("Result:    ", style="dim")
    color = "green" if result == "similar" else "yellow" if result == "dissimilar" else "red"
    content.append(f"{result}\n", style=f"bold {color}")
    if reason:
        content.append("Reason:    ", style="dim")
        content.append(reason, style="italic")

    _console.print(Panel(content, title=f"[bold cyan]{label}[/]", border_style="cyan", padding=(1, 2)))
