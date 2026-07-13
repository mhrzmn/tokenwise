# TokenWise — 3-Minute Video Demo Script

## Setup for recording
- Web demo running: `python demo/web_demo.py --port 8080`
- Open http://localhost:8080 in browser
- Have a terminal ready for `python -m tests.test_sample_tasks --dry-run`
- Record with OBS (free), Streamlabs, or Windows Game Bar (Win+Alt+R)
- Speak clearly at moderate pace — ~150 words per minute

---

## SCRIPT — SAY THIS WORD FOR WORD

═══════════════════════════════════════════════════════════════
[0:00-0:25] INTRO — Show the web demo homepage
═══════════════════════════════════════════════════════════════

"Hi, I'm [Your Name] and this is TokenWise — a hybrid token-efficient routing agent
built for the AMD Developer Hackathon, Track 1."

"The hackathon challenge is straightforward: complete tasks using the fewest tokens
possible. Every token sent to Fireworks AI counts against your score. Local model
inference on the AMD MI300X — that costs zero tokens."

"So I built TokenWise to answer one question: for any given task, should you use the
local GPU for free, or the cloud API? And how do you make sure the local answer is
actually correct?"

═══════════════════════════════════════════════════════════════
[0:25-1:00] DEMO 1 — Analyze a sample task (no API call needed)
═══════════════════════════════════════════════════════════════

"Let me show you how it works. Here's the web interface — ten sample tasks from the
AMD Track 1 problem set are pre-loaded as cards."

[Click on the T01 card — "RGB primary colors"]

"I'll click on the first one — name the three primary colors in the RGB color model.
Now watch what happens when I click Analyze."

[Click "Analyze & Classify"]

"Immediately, without making a single API call, TokenWise classifies this as factual
knowledge, complexity medium, and routes it to LOCAL with seventy-seven percent
confidence. The estimated token cost? Zero. It knows a small model can handle this."

"This classification uses a lightweight sentence transformer running on CPU. It
analyzes the task type, length, ambiguity, and similarity to known patterns — all
before we spend a single token."

═══════════════════════════════════════════════════════════════
[1:00-1:40] DEMO 2 — Run tasks through the full pipeline
═══════════════════════════════════════════════════════════════

"Now let me run it live with DeepSeek V4 Pro as the remote model."

[Click "Run Task" on T01]

"You can see the route badge says REMOTE — the router escalated this to the cloud
because no local vLLM is currently running. But the dashboard on the right is tracking
everything: tasks processed, remote calls, scored tokens, API cost in real dollars."

"Let me run the math task — T02, the warehouse inventory problem."

[Click T02, then "Run Task"]

"This time the router classifies it as math, routes it through DeepSeek, and we get
the correct answer — 1,672 units. The latency is shown, tokens scored, and cost tracked."

"Now the sentiment task — T03."

[Click T03, then "Run Task"]

"A customer review with both positive and negative elements. The model correctly
identifies this as mixed sentiment with a one-sentence reason acknowledging both sides."

═══════════════════════════════════════════════════════════════
[1:40-2:10] DEMO 3 — Run all 10 benchmark tasks
═══════════════════════════════════════════════════════════════

"Let me switch to the terminal to show the full benchmark."

[Switch to terminal, run:]
python -m tests.test_sample_tasks --dry-run

"This runs all ten AMD Track 1 tasks through the classifier and router — no API calls,
no tokens spent. Look at the routing decisions."

[Point at screen]

"Factual knowledge tasks go LOCAL. Math reasoning — REMOTE, because math needs
precision and we don't want to risk errors. Sentiment classification — LOCAL.
Summarization — LOCAL. Named entity recognition — LOCAL."

"The router made intelligent, defensible decisions for every single task. And this
analysis costs exactly zero tokens."

═══════════════════════════════════════════════════════════════
[2:10-2:40] HOW IT WORKS — Show architecture or code
═══════════════════════════════════════════════════════════════

"So what's happening under the hood?"

[Switch to architecture diagram or code]

"Three layers. First — a semantic classifier using sentence transformers. It maps your
task to one of fourteen task types and scores complexity on the fly."

"Second — the routing engine combines three signals: task complexity at forty percent
weight, model confidence at thirty-five percent, and remaining token budget at
twenty-five percent. If the weighted score exceeds the threshold — which is
configurable — the task goes local."

"Third — and this is the part I'm most proud of — the self-eval accuracy check. After
the local model responds, we run quality checks: is the answer too short? Does it
contain refusal language? For code tasks, does it actually contain code? If anything
looks wrong, it automatically falls back to the remote model."

"This means you can be aggressive about routing to local without ever sacrificing
answer quality."

═══════════════════════════════════════════════════════════════
[2:40-3:00] CLOSING
═══════════════════════════════════════════════════════════════

"TokenWise demonstrates that with smart, confidence-weighted routing, you can serve
the vast majority of everyday tasks at zero tokens — summarization, translation,
classification, factual Q-and-A — while reserving the cloud API only for tasks that
truly need it."

"The complete project is on GitHub. It's fully containerized — a single bash script
installs everything, starts vLLM on the AMD MI300X, launches the web demo, and gives
you a public URL through ngrok. One command from clone to running."

"Thank you for watching. I'm happy to answer any questions about the architecture,
the routing algorithm, or the self-eval system."

═══════════════════════════════════════════════════════════════

## What to show on screen for each segment

| Timestamp | What's on screen |
|-----------|-----------------|
| 0:00-0:25 | Web demo homepage (dark UI, sample task cards visible) |
| 0:25-1:00 | Click T01 → "Analyze & Classify" → show classification result |
| 1:00-1:40 | Click "Run Task" on T01, T02, T03 — show responses + routing badges |
| 1:40-2:10 | Terminal: `python -m tests.test_sample_tasks --dry-run` output |
| 2:10-2:40 | Architecture diagram or code snippet (router/engine.py) |
| 2:40-3:00 | GitHub README or back to web demo |

## Recording tips

1. **1080p minimum** — judges need to read text on screen
2. **Zoom browser to 125-150%** so cards and buttons are visible
3. **Hide bookmarks bar and tabs** — clean browser window
4. **Dark mode everything** — matches the demo UI
5. **Do 3 takes**, pick the best one
6. **Keep it under 3:00** — practice the timing
7. **Upload as unlisted YouTube** — paste link in hackathon submission
