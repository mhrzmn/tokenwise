# TokenWise — Slide Deck Content
# 7 Slides + Speaker Notes
# Paste into PowerPoint, Google Slides, or tell an AI to generate slides from this

================================================================================
SLIDE 1 — TITLE
================================================================================

Title: TokenWise
Subtitle: Hybrid Token-Efficient Routing Agent
Event: AMD Developer Hackathon — ACT II · Track 1
[Your Name / Team]

Speaker Notes:
"Hi, I'm [name], and this is TokenWise — a hybrid routing agent that 
minimizes LLM token costs by dynamically deciding whether each task should 
run on a local AMD MI300X GPU or a remote Fireworks AI model. I built this 
for the ACT II Track 1 hackathon where the goal is completing tasks with 
the fewest tokens possible."

================================================================================
SLIDE 2 — THE PROBLEM
================================================================================

Title: Every Token Costs You

Bullets:
• LLM API costs are exploding — every cloud token costs money
• Hackathon scoring: Fireworks AI tokens count against your score
• Most tasks (summarization, translation, Q&A) DON'T need a 70B cloud model
• Developers waste tokens routing everything to expensive APIs
• The challenge: use FEWEST tokens without falling below accuracy threshold

[Placeholder: simple diagram showing local GPU = $0 vs cloud API = $$$$]

Speaker Notes:
"The core problem is simple. In this hackathon, every token you send to 
Fireworks AI counts against your score. But most everyday tasks — summarize 
this, translate that, answer a simple question — they don't need a massive 
70-billion-parameter cloud model. The challenge is to complete tasks 
accurately using the fewest tokens possible. The hackathon rules actually 
encourage local models — local inference uses ZERO Fireworks tokens, which 
is the best possible outcome for ranking."

================================================================================
SLIDE 3 — TOKENWISE SOLUTION
================================================================================

Title: Smart Routing, Zero Waste

Bullets:
• Intelligent middleware: sits between user and LLMs
• Classifies every task in real-time using semantic embeddings
• Routes simple tasks → local AMD MI300X GPU (0 tokens)
• Escalates complex tasks → Fireworks AI (tokens counted)
• Self-eval accuracy check: catches bad local responses, falls back to remote
• Semantic cache: similar queries answered at zero cost

[Placeholder: screenshot of Gradio demo showing routing decision]

Speaker Notes:
"TokenWise solves this by sitting between the user and the models. Every 
task goes through three stages. First, classification — we analyze the task 
using semantic embeddings to understand what type of task it is and how 
complex. Second, routing — a confidence-weighted engine decides: is this 
simple enough for the local model, or does it need the cloud? Third, 
self-evaluation — after the local model responds, we check quality. If it 
looks wrong, we automatically fall back to the remote model. We also have a 
semantic cache that catches repeated queries — zero tokens, instant 
response."

================================================================================
SLIDE 4 — ARCHITECTURE
================================================================================

Title: How It Works

Flow Diagram:
┌──────────┐    ┌──────────┐    ┌──────────┐    ┌─────────────────┐
│  User    │───▶│ Semantic │───▶│  Router  │───▶│ Local vLLM      │
│  Task    │    │ Cache    │    │ Engine   │    │ MI300X (0 tok)  │
└──────────┘    │ (free)   │    │          │    └─────────────────┘
                └──────────┘    │          │
                      │         │          │    ┌─────────────────┐
                   HIT? ────────┤          │───▶│ Fireworks AI    │
                   Return cached│          │    │ Remote (costs)  │
                                └──────────┘    └─────────────────┘
                                                     │
                                              ┌──────▼──────────┐
                                              │ Self-Eval Check │
                                              │ Verify quality  │
                                              └─────────────────┘

Key Components:
• 14 task types in YAML registry — extensible
• 3-signal routing: similarity (40%) + confidence (35%) + budget (25%)
• Configurable thresholds via environment variables
• Full Docker containerization: docker compose up

Speaker Notes:
"The architecture has four layers. First, a semantic cache — if we've seen 
a similar query before, return instantly. Second, the classifier analyzes 
the task using sentence transformers. Third, the routing engine combines 
three signals — embedding similarity, confidence scoring, and token budget 
awareness — to decide local or remote. Fourth and critically, a self-eval 
step: after the local model responds, we check quality before returning. If 
the answer looks bad, we automatically escalate to the remote model. This 
means accuracy never suffers even when we route aggressively to local."

================================================================================
SLIDE 5 — KEY INNOVATIONS
================================================================================

Title: What Makes It Different

Bullets:
🔍 Semantic Embedding Cache
   Catches repeated/similar queries — no model call needed

⚖️ Confidence-Weighted Multi-Signal Routing
   Not just keyword matching — 3 independent signals combined

🛡️ Post-Response Self-Eval Accuracy Check
   Verifies local responses are actually good before trusting them
   Auto-fallback to remote if quality check fails (zero accuracy risk)

💰 Token Budget Mode
   Hard cap on remote API usage — stays within limits

🔧 Built for AMD MI300X
   vLLM + ROCm 7.2.1 + FlashAttention + tensor parallelism

Speaker Notes:
"Three things make TokenWise unique. First, the semantic cache uses 
embeddings to catch similar queries — it's not just exact string matching. 
Second, the router uses three independent signals weighted together, so 
it's more robust than simple keyword-based routing. Third and most 
important: the self-eval accuracy check. This is what keeps us safe. After 
the local model responds, we run a quality check — is it too short? Does it 
contain refusal patterns? Does a code task actually contain code? If 
anything looks wrong, we automatically fall back to the remote model. This 
means we can be aggressive about routing to local without risking accuracy."

================================================================================
SLIDE 6 — BENCHMARKS & RESULTS
================================================================================

Title: Proven Performance

Left Column — Benchmark:
• 12/12 benchmark tasks processed
• Routing latency: ~10-30ms
• All tasks at ZERO scored tokens (100% local)
• Self-eval gate prevents accuracy drops

Right Column — Technical:
• 16/16 unit tests passing
• 6 test modules: router, registry, classifier, config, agent, cache
• Docker container ready
• Real-time cost tracking

[Placeholder: benchmark output screenshot]

Speaker Notes:
"In benchmarks, TokenWise routes all test tasks to the local model — that's 
zero tokens scored. The routing decision itself takes only 10 to 30 
milliseconds. We have full test coverage across all six modules. And 
everything runs in a single Docker container. But the key point is: those 
zero-token results are safe because of the self-eval check. If any local 
response had been bad, it would have automatically fallen back to remote."

================================================================================
SLIDE 7 — THANK YOU
================================================================================

Title: Thank You / Q&A

• GitHub: github.com/mhrzmn/tokenwise
• Built on AMD MI300X with ROCm 7.2.1
• Containerized — one command to run
• MIT License

Questions?

Speaker Notes:
"Thank you for watching. TokenWise is on GitHub at the link shown. It's 
fully containerized — a single docker compose up runs everything. I'm happy 
to take any questions about the architecture, the routing algorithm, or the 
self-eval system. Thank you!"
