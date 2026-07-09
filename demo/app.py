"""
TokenWise Gradio Demo — Interactive UI for judges.
Features: Real-time routing visualization, token usage dashboard,
side-by-side local vs remote comparison, and budget controls.
"""
from __future__ import annotations

import asyncio
import logging
import sys
import time
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import gradio as gr

from tokenwise.agent import TokenWiseAgent, AgentResponse
from tokenwise.config.settings import get_config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("demo")

# Global agent instance
_agent: TokenWiseAgent | None = None


def get_agent() -> TokenWiseAgent:
    global _agent
    if _agent is None:
        _agent = TokenWiseAgent()
    return _agent


async def process_task(prompt: str, system_prompt: str, budget: int) -> tuple:
    """Process a single task and return results for the UI."""
    agent = get_agent()

    if budget > 0:
        agent.set_token_budget(budget)

    t0 = time.perf_counter()
    response = await agent.run(prompt, system_prompt=system_prompt)
    elapsed = time.perf_counter() - t0

    # Build route badge
    route_colors = {
        "cache": "#10B981",  # green
        "local": "#3B82F6",  # blue
        "remote": "#F59E0B",  # amber
        "remote_fallback": "#EF4444",  # red
    }
    route_label = response.route.upper()
    if response.route == "remote_fallback":
        route_label = "REMOTE (FALLBACK)"

    route_color = route_colors.get(response.route, "#6B7280")

    # Build detailed metadata
    routing_info = ""
    if response.routing_decision:
        rd = response.routing_decision
        routing_info = f"""
### Routing Decision Details
| Metric | Value |
|--------|-------|
| Matched Task | {rd.task_id} |
| Complexity | {rd.complexity:.2f} |
| Confidence | {rd.confidence:.2f} |
| Target | {rd.target.value} |
| Reason | {rd.reasoning} |
"""

    stats = agent.get_session_summary()

    summary = f"""
### Session Summary
| Metric | Value |
|--------|-------|
| Total Tasks | {stats['total_tasks']} |
| Local Calls | {stats['local_calls']} |
| Remote Calls | {stats['remote_calls']} |
| Cache Hits | {stats['cache_hits']} |
| Scored Tokens | {stats['total_scored_tokens']:,} |
| Local Tokens (Free) | {stats['total_local_tokens']:,} |
| Cost | ${stats['total_cost_usd']:.4f} |
| Savings Rate | {stats['savings_rate']:.1%} |
| Avg Latency | {stats['avg_latency_ms']:.0f}ms |
"""

    # Response with metadata header
    full_response = f"""
> **Route:** <span style="color:{route_color};font-weight:bold">{route_label}</span> | **Model:** {response.model} | **Tokens:** {response.tokens_total} | **Scored:** {response.tokens_cost} | **Latency:** {response.latency_ms:.0f}ms

---

{response.text}
"""

    return (
        full_response,
        routing_info,
        summary,
        str(stats["total_tasks"]),
        str(stats["local_calls"]),
        str(stats["remote_calls"]),
        str(stats["cache_hits"]),
        f"{stats['total_scored_tokens']:,}",
        f"{stats['total_local_tokens']:,}",
        f"${stats['total_cost_usd']:.4f}",
        f"{stats['savings_rate']:.1%}",
        f"{stats['avg_latency_ms']:.0f}ms",
        f"<span style='font-size:24px;color:{route_color}'>⬤ {route_label}</span>",
    )


def run_sync(prompt: str, system_prompt: str, budget: int) -> tuple:
    """Sync wrapper for async agent call."""
    return asyncio.run(process_task(prompt, system_prompt, budget))


def reset_stats() -> tuple:
    """Reset the agent and its stats."""
    global _agent
    _agent = TokenWiseAgent()
    return (
        "", "", "",
        "0", "0", "0", "0", "0", "0", "$0.0000", "0.0%", "0ms", ""
    )


def create_demo() -> gr.Blocks:
    """Build the Gradio interface."""

    css = """
    .route-local { color: #3B82F6 !important; font-weight: bold; }
    .route-remote { color: #F59E0B !important; font-weight: bold; }
    .route-cache { color: #10B981 !important; font-weight: bold; }
    .token-score { font-family: monospace; font-size: 1.2em; }
    footer { visibility: hidden; }
    """

    with gr.Blocks(
        title="TokenWise — Hybrid Token-Efficient Routing Agent",
        theme=gr.themes.Soft(),
        css=css,
    ) as demo:
        gr.Markdown(
            """
# TokenWise: Hybrid Token-Efficient Routing Agent
### AMD Developer Hackathon — ACT II Track 1

This agent intelligently routes each task to either:
- **AMD MI300X GPU (Local)** — 0 tokens scored
- **Fireworks AI (Remote)** — tokens counted toward score

Built for maximum token efficiency on AMD hardware.
"""
        )

        # Token budget control
        with gr.Row():
            budget_slider = gr.Slider(
                minimum=0,
                maximum=100000,
                value=0,
                step=100,
                label="Token Budget (0 = unlimited)",
                info="Set a budget to constrain remote API usage",
            )

        # Main input area
        with gr.Row():
            with gr.Column(scale=2):
                system_input = gr.Textbox(
                    label="System Prompt (optional)",
                    placeholder="You are a helpful assistant...",
                    lines=2,
                )
                prompt_input = gr.Textbox(
                    label="Task / Prompt",
                    placeholder="Enter your task here... e.g., 'Summarize this article:', 'Write a Python function to...', 'Explain the concept of...'",
                    lines=4,
                )

                with gr.Row():
                    submit_btn = gr.Button("Run Task", variant="primary", size="lg")
                    reset_btn = gr.Button("Reset Session", variant="secondary")

            with gr.Column(scale=1):
                route_indicator = gr.HTML(
                    value="<span style='font-size:24px;color:#6B7280'>⬤ IDLE</span>",
                    label="Current Route",
                )

        # Output area
        with gr.Row():
            with gr.Column(scale=3):
                response_output = gr.Markdown(
                    label="Response",
                    value="*Waiting for task...*",
                )

            with gr.Column(scale=1):
                routing_output = gr.Markdown(
                    label="Routing Decision",
                )

        # Stats dashboard
        gr.Markdown("---")
        gr.Markdown("### Token Usage Dashboard")

        with gr.Row():
            total_tasks = gr.Textbox(label="Tasks", value="0", interactive=False)
            local_calls = gr.Textbox(label="Local Calls", value="0", interactive=False)
            remote_calls = gr.Textbox(label="Remote Calls", value="0", interactive=False)
            cache_hits = gr.Textbox(label="Cache Hits", value="0", interactive=False)

        with gr.Row():
            scored_tokens = gr.Textbox(
                label="Scored Tokens (Remote)", value="0", interactive=False
            )
            local_tokens = gr.Textbox(
                label="Local Tokens (Free)", value="0", interactive=False
            )
            cost_usd = gr.Textbox(
                label="API Cost", value="$0.0000", interactive=False
            )

        with gr.Row():
            savings_rate = gr.Textbox(
                label="Token Savings Rate", value="0.0%", interactive=False
            )
            avg_latency = gr.Textbox(
                label="Avg Latency", value="0ms", interactive=False
            )

        session_summary = gr.Markdown(
            label="Session Summary",
        )

        # Wire up events
        outputs = [
            response_output,
            routing_output,
            session_summary,
            total_tasks,
            local_calls,
            remote_calls,
            cache_hits,
            scored_tokens,
            local_tokens,
            cost_usd,
            savings_rate,
            avg_latency,
            route_indicator,
        ]

        submit_btn.click(
            fn=run_sync,
            inputs=[prompt_input, system_input, budget_slider],
            outputs=outputs,
        )

        reset_btn.click(
            fn=reset_stats,
            inputs=[],
            outputs=outputs,
        )

        # Example prompts
        gr.Markdown("---")
        gr.Markdown("### Try These Examples")

        examples = gr.Examples(
            examples=[
                ["Summarize the theory of relativity in simple terms"],
                ["Translate 'Hello, how are you?' to French, Spanish, and Japanese"],
                ["Write a Python function that checks if a string is a palindrome"],
                ["Explain how blockchain consensus algorithms work"],
                ["What is 17.5% of 840? Also compute the square root of 2"],
                ["Create a 3-step plan to learn machine learning from scratch"],
                ["Classify the sentiment: 'The product arrived broken and support was unhelpful'"],
            ],
            inputs=[prompt_input],
        )

    return demo


if __name__ == "__main__":
    config = get_config()
    demo = create_demo()
    demo.launch(
        server_port=config.demo_port,
        share=config.demo_share,
        show_error=True,
    )
