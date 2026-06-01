"""
nextAttention — Dual-agent conversation memory and prediction system.

Usage:
    python -m src.main                Start CLI interface
    python -m src.main --web          Start web interface
    python -m src.main -c 5           Resume conversation #5 (CLI)
    python -m src.main -v             Verbose debug output (CLI)
"""

import argparse
import sys

from src.llm import create_backend
from src.agent_a import AgentA
from src.agent_b import AgentB
from src import config


def _get_default_model() -> str:
    backend = config.LLM_BACKEND.lower()
    if backend == "deepseek":
        return config.DEEPSEEK_MODEL
    elif backend == "ollama":
        return config.OLLAMA_MODEL
    else:
        return config.OPENAI_MODEL


def _validate_config():
    backend = config.LLM_BACKEND.lower()
    if backend == "openai" and not config.OPENAI_API_KEY:
        print("Error: OPENAI_API_KEY is not set.")
        sys.exit(1)
    if backend == "deepseek" and not config.DEEPSEEK_API_KEY:
        print("Error: DEEPSEEK_API_KEY is not set.")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="nextAttention — Dual-agent conversation with memory and prediction"
    )
    parser.add_argument(
        "--continue", "-c",
        dest="conv_id",
        type=int,
        default=None,
        help="Resume an existing conversation by ID (CLI mode)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        default=False,
        help="Show all LLM prompts, responses, and similarity judgments (CLI mode)",
    )
    parser.add_argument(
        "--web", "-w",
        action="store_true",
        default=False,
        help="Start the web interface instead of CLI",
    )
    parser.add_argument(
        "--port", "-p",
        type=int,
        default=8000,
        help="Web server port (default: 8000)",
    )
    args = parser.parse_args()

    _validate_config()

    if args.web:
        import uvicorn
        from src.api import app
        print(f"nextAttention web server starting at http://localhost:{args.port}")
        uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="info")
        return

    # CLI mode
    from src.ui.app import run_app
    backend = create_backend()
    default_model = _get_default_model()

    agent_a_model = config.AGENT_A_MODEL or default_model
    agent_b_model = config.AGENT_B_MODEL or default_model

    agent_a = AgentA(backend, model=agent_a_model, debug=args.verbose)
    agent_b = AgentB(backend, model=agent_b_model, debug=args.verbose)

    run_app(
        agent_a=agent_a,
        agent_b=agent_b,
        backend=backend,
        backend_name=config.LLM_BACKEND,
        agent_a_model=agent_a_model,
        agent_b_model=agent_b_model,
        max_history=config.MAX_HISTORY_MESSAGES,
        conv_id=args.conv_id,
    )


if __name__ == "__main__":
    main()
