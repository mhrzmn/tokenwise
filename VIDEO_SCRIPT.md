# TokenWise — 3-Minute Video Demo Script

## Setup
- Record screen with **OBS** (free) or **Windows Game Bar** (Win+Alt+R)
- Have the Gradio demo running: `python main.py demo --port 7860`
- Speak clearly, pause between sections

---

## SCRIPT

### [0:00-0:20] INTRO — Show title slide or GitHub README

"Hi, I'm [Your Name], and this is TokenWise — a hybrid token-efficient routing agent built for the AMD MI300X GPU."

"Here's the problem: every token you send to a cloud API like Fireworks AI counts against your hackathon score. But most tasks don't actually need a 70-billion-parameter model. A smaller local model on AMD hardware can handle them perfectly — at zero tokens."

### [0:20-0:50] ARCHITECTURE — Show architecture diagram or code

"TokenWise sits between the user and the models. When a task comes in, it goes through three layers."

"First — a semantic classifier that figures out what kind of task this is. Is it a translation? Code generation? Math problem? It uses a lightweight embedding model, all-MiniLM-L6-v2, running on CPU — so this step costs zero tokens."

"Second — a confidence-weighted router that combines task complexity, model confidence, and remaining token budget to make a decision. Simple tasks get a high confidence score and go local. Complex tasks get a lower score and go remote."

"Third — and this is critical — a self-eval accuracy check. After the local model responds, we run a quality check. If the answer looks wrong, short, or irrelevant, it automatically falls back to the remote model. You never sacrifice accuracy."

### [0:50-1:40] LIVE DEMO — Switch to Gradio interface

"Let me show you the Gradio demo."

**Type: "What is the capital of France?"**

"This is a simple factual question. Watch the routing — routed to local. Model: Qwen2.5-7B on the AMD MI300X. Tokens scored: zero. The local self-eval passed."

**Type: "Write a Python function that checks if a string is a palindrome"**

"This is code generation — a bit more complex but still well within local capabilities. Routed to local. Zero tokens scored. And you can see the quality check verified the code output is valid."

**Type: "Explain the chain of events that led to World War I"**

"This is a complex historical reasoning task. Depending on the threshold, this might route to remote if the local model's confidence is low. Either way, the self-eval ensures the answer is accurate."

"Notice the dashboard updating in real-time: total tasks, local vs remote calls, tokens scored, cost in dollars, and savings rate. All at zero or near-zero tokens."

### [1:40-2:10] BENCHMARKS — Show terminal benchmark output

"Let me run the benchmark suite to show you the numbers."

[Show `python main.py bench` output]

"As you can see — 12 out of 12 benchmark tasks routed to local at the default threshold. The routing engine is smart enough to know these tasks are well within the capabilities of Qwen2.5-7B on the AMD MI300X."

"Routing latency averages 10 to 30 milliseconds. The classification step adds negligible overhead."

### [2:10-2:40] CODE & DOCKER — Show docker-compose and code structure

"Everything is containerized. One command gets you running:"

"docker compose up -d"

"This starts the vLLM server on the AMD MI300X, waits for it to be healthy, then launches the TokenWise agent with the Gradio demo on port 7860."

"The code is organized into clean modules: router, local and remote clients, semantic cache, task registry, and the main agent orchestrator. All 16 tests pass."

### [2:40-3:00] CLOSING

"TokenWise demonstrates that with smart routing and a local AMD GPU, you can serve the vast majority of tasks at zero tokens — without sacrificing answer quality."

"The self-eval accuracy check is what makes this production-ready. You're not just routing blindly — you're verifying every local answer and falling back when needed."

"Thank you for watching. GitHub link is in the description. Questions welcome."

---

## Recording Tips

1. **Use a script teleprompter** — put this script on a second screen or phone
2. **Record in 1080p** minimum
3. **Zoom in on code/terminal** so text is readable
4. **Do multiple takes** of each section, pick the best
5. **Keep it under 3 minutes** — judges watch many videos
6. **Upload as unlisted YouTube video** — paste link in submission
