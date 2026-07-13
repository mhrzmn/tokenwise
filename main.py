"""
TokenWise  Hybrid Token-Efficient Routing Agent CLI

Usage:
    python main.py demo      Launches the Gradio demo interface
    python main.py run        Run a single prompt interactively
    python main.py bench      Run benchmark suite
    python main.py serve      Start only the vLLM server
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

# Allow running from project root without pip install
_PKG = Path(__file__).resolve().parent
# Add the parent directory so 'tokenwise' is importable as a package
if str(_PKG.parent) not in sys.path:
    sys.path.insert(0, str(_PKG.parent))

from tokenwise.agent import TokenWiseAgent
from tokenwise.config.settings import get_config


def setup_logging():
    config = get_config()
    logging.basicConfig(
        level=getattr(logging, config.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


async def run_single(prompt: str, budget: int = 0):
    agent = TokenWiseAgent()
    if budget > 0:
        agent.set_token_budget(budget)
    response = await agent.run(prompt)
    return response


async def run_benchmark():
    from tokenwise.tests.test_router import run_benchmark_suite
    await run_benchmark_suite()


def main():
    parser = argparse.ArgumentParser(description="TokenWise Routing Agent")
    sub = parser.add_subparsers(dest="command")

    demo_parser = sub.add_parser("demo", help="Launch Gradio demo")
    demo_parser.add_argument("--port", type=int, default=7860)
    demo_parser.add_argument("--share", action="store_true")

    web_parser = sub.add_parser("web", help="Launch clean Flask web demo")
    web_parser.add_argument("--port", type=int, default=8080)
    web_parser.add_argument("--host", default="0.0.0.0",
                            help="Host to bind to (0.0.0.0 = accessible from anywhere)")

    run_parser = sub.add_parser("run", help="Run a single prompt")
    run_parser.add_argument("--prompt", "-p", required=True)
    run_parser.add_argument("--budget", "-b", type=int, default=0)

    sub.add_parser("bench", help="Run benchmark suite")
    sub.add_parser("serve", help="Start vLLM server")

    args = parser.parse_args()
    setup_logging()

    if args.command == "demo":
        try:
            from tokenwise.demo.app import create_demo
            demo = create_demo()
            demo.launch(server_port=args.port, share=args.share)
        except ImportError:
            print("Gradio not installed. Use 'pip install gradio' or use 'web' command instead.")
            sys.exit(1)

    elif args.command == "web":
        from tokenwise.demo.web_demo import run
        run(port=args.port, host=args.host)

    elif args.command == "run":
        resp = asyncio.run(run_single(args.prompt, args.budget))
        print(f"\nRoute: {resp.route} | Model: {resp.model}")
        print(f"Tokens: {resp.tokens_total} (scored: {resp.tokens_cost})")
        print(f"Latency: {resp.latency_ms:.0f}ms")
        print(f"\n{resp.text}\n")

    elif args.command == "bench":
        asyncio.run(run_benchmark())

    elif args.command == "serve":
        from tokenwise.local.server import VLLMServerManager
        mgr = VLLMServerManager()
        mgr.start(background=False)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
