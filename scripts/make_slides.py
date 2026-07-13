"""
Generate TokenWise slide deck as PowerPoint (.pptx).

Usage:
    pip install python-pptx
    python scripts/make_slides.py
"""

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pathlib import Path

# ── Colors ──
BG_DARK = RGBColor(0x0F, 0x11, 0x17)
BG_CARD = RGBColor(0x1A, 0x1D, 0x28)
ACCENT = RGBColor(0x63, 0x66, 0xF1)
WHITE = RGBColor(0xE4, 0xE7, 0xED)
DIM = RGBColor(0x8B, 0x90, 0xA0)
GREEN = RGBColor(0x22, 0xC5, 0x5E)
AMBER = RGBColor(0xF5, 0x9E, 0x0B)

# ── Helpers ──

def set_slide_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color

def add_text_box(slide, left, top, width, height, text, font_size=18,
                 color=WHITE, bold=False, alignment=PP_ALIGN.LEFT):
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.color.rgb = color
    p.font.bold = bold
    p.alignment = alignment
    return tf

def add_bullet_list(slide, left, top, width, height, items, font_size=16, color=WHITE):
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = item
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
        p.space_after = Pt(8)
        p.level = 0
    return tf

def add_accent_bar(slide, left, top, width=0.06, height=0.5):
    shape = slide.shapes.add_shape(
        1, Inches(left), Inches(top), Inches(width), Inches(height))  # rectangle
    shape.fill.solid()
    shape.fill.fore_color.rgb = ACCENT
    shape.line.fill.background()


# ══════════════════════════════════════════════════════════════
# BUILD SLIDES
# ══════════════════════════════════════════════════════════════

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

# ── SLIDE 1: Title ────────────────────────────────────────────
slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
set_slide_bg(slide, BG_DARK)

add_accent_bar(slide, 1.5, 2.2, 0.08, 0.6)
add_text_box(slide, 1.8, 1.8, 10, 1.2, "TokenWise", font_size=56, color=WHITE, bold=True)
add_text_box(slide, 1.8, 3.0, 10, 0.6, "Hybrid Token-Efficient Routing Agent",
             font_size=24, color=DIM)
add_text_box(slide, 1.8, 3.8, 10, 0.5, "AMD Developer Hackathon — ACT II · Track 1",
             font_size=18, color=ACCENT)
add_text_box(slide, 1.8, 5.2, 10, 0.4, "github.com/mhrzmn/tokenwise",
             font_size=14, color=DIM)

# ── SLIDE 2: The Problem ──────────────────────────────────────
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide, BG_DARK)
add_accent_bar(slide, 0.8, 0.7, 0.08, 0.45)
add_text_box(slide, 1.1, 0.5, 10, 0.8, "The Problem: Every Token Costs You",
             font_size=36, color=WHITE, bold=True)

add_bullet_list(slide, 1.1, 1.8, 7.5, 4.5, [
    "LLM API costs are exploding — every cloud token costs money and counts against you",
    "Hackathon scoring: Fireworks AI tokens count toward your score",
    "Most tasks (summarization, translation, Q&A) don't need a 70B cloud model",
    "Developers waste tokens by routing EVERYTHING to expensive APIs",
    "The goal: FEWEST tokens possible WITHOUT sacrificing accuracy",
    "",
    "The hackathon rewards local inference:",
    "   → Local AMD GPU = ZERO tokens scored",
    "   → Remote API = every token counts",
], font_size=17, color=WHITE)

# Right side callout box
shape = slide.shapes.add_shape(
    1, Inches(9.2), Inches(1.8), Inches(3.5), Inches(4.0))
shape.fill.solid()
shape.fill.fore_color.rgb = BG_CARD
shape.line.fill.background()

add_text_box(slide, 9.5, 2.0, 2.8, 1.0, "Local GPU\n$0.00 / request",
             font_size=20, color=GREEN, bold=True)
add_text_box(slide, 9.5, 3.6, 2.8, 1.0, "Remote API\n$$$ / request",
             font_size=20, color=AMBER, bold=True)
add_text_box(slide, 9.5, 5.0, 2.8, 0.8, "TokenWise picks\nthe right one\nautomatically.",
             font_size=15, color=DIM)

# ── SLIDE 3: Solution ─────────────────────────────────────────
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide, BG_DARK)
add_accent_bar(slide, 0.8, 0.7, 0.08, 0.45)
add_text_box(slide, 1.1, 0.5, 10, 0.8, "TokenWise: Smart Routing, Zero Waste",
             font_size=36, color=WHITE, bold=True)

add_bullet_list(slide, 1.1, 1.8, 11, 4.5, [
    "🔍  Classify every task in real-time using semantic embeddings (14 task types)",
    "🧠  Route: simple tasks → local AMD MI300X GPU  (ZERO tokens)",
    "☁️   Escalate: complex tasks → Fireworks AI / DeepSeek V4 Pro  (counted tokens)",
    "🛡️  Self-Eval accuracy check: catches bad local responses, auto-falls back to remote",
    "💾  Semantic cache: similar queries answered at zero cost",
    "💰  Token budget mode: hard cap on remote API usage",
    "",
    "Built for AMD MI300X · vLLM · ROCm · Fireworks AI · DeepSeek V4 Pro",
], font_size=17, color=WHITE)

# ── SLIDE 4: Architecture ─────────────────────────────────────
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide, BG_DARK)
add_accent_bar(slide, 0.8, 0.7, 0.08, 0.45)
add_text_box(slide, 1.1, 0.5, 10, 0.8, "Architecture",
             font_size=36, color=WHITE, bold=True)

# Flow boxes
boxes = [
    (1.0, 1.8, 2.2, 0.7, "User Task", DIM),
    (3.6, 1.8, 2.2, 0.7, "Semantic Cache", GREEN),
    (6.2, 1.8, 2.2, 0.7, "Task Classifier", ACCENT),
    (8.8, 1.8, 2.2, 0.7, "Routing Engine", ACCENT),
    (6.2, 3.0, 2.2, 0.7, "Local vLLM\nAMD MI300X\n0 TOKENS", GREEN),
    (9.2, 3.0, 2.2, 0.7, "Remote API\nDeepSeek V4 Pro\nCosts tokens", AMBER),
    (6.2, 4.5, 5.2, 0.7, "Self-Eval Accuracy Check → Fail = Auto-Fallback", RGBColor(0xEF, 0x44, 0x44)),
    (6.2, 5.7, 5.2, 0.7, "Response", WHITE),
]
for x, y, w, h, text, color in boxes:
    shape = slide.shapes.add_shape(
        1, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = BG_CARD
    shape.line.color.rgb = color
    shape.line.width = Pt(1.5)
    tf = shape.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(12)
    p.font.color.rgb = color
    p.font.bold = True
    p.alignment = PP_ALIGN.CENTER

# Arrows (simple text)
for x, text in [(3.3, 1.95), (5.9, 1.95), (8.3, 1.95)]:
    add_text_box(slide, x, 1.9, 0.3, 0.3, "→", font_size=20, color=DIM)

add_text_box(slide, 1.1, 6.5, 10, 0.5,
             "3-signal routing: Similarity (40%) + Confidence (35%) + Budget (25%)  ·  Configurable thresholds",
             font_size=14, color=DIM)

# ── SLIDE 5: Key Innovations ──────────────────────────────────
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide, BG_DARK)
add_accent_bar(slide, 0.8, 0.7, 0.08, 0.45)
add_text_box(slide, 1.1, 0.5, 10, 0.8, "What Makes TokenWise Different",
             font_size=36, color=WHITE, bold=True)

innovations = [
    ("🔍  Semantic Embedding Cache", "Catches repeated / similar queries using embeddings — not just exact string matching. Zero model calls needed."),
    ("⚖️  Confidence-Weighted Multi-Signal Routing", "3 independent signals combined: similarity, confidence, budget awareness. More robust than keyword matching."),
    ("🛡️  Post-Response Self-Eval Accuracy Check", "Verifies local responses are actually good. Checks length, refusal patterns, task-type signals, prompt relevance. Auto-fallback to remote if quality fails."),
    ("💰  Token Budget Manager", "Hard cap on remote API usage with real-time tracking. Router adjusts thresholds as budget depletes."),
    ("🔧  Built for AMD MI300X", "vLLM + ROCm 7.2.1 + FlashAttention + tensor parallelism. Docker containerized."),
]
for i, (title, desc) in enumerate(innovations):
    y = 1.7 + i * 1.05
    shape = slide.shapes.add_shape(
        1, Inches(1.1), Inches(y), Inches(11), Inches(0.9))
    shape.fill.solid()
    shape.fill.fore_color.rgb = BG_CARD
    shape.line.fill.background()
    add_text_box(slide, 1.3, y + 0.05, 10.5, 0.35, title, font_size=16, color=ACCENT, bold=True)
    add_text_box(slide, 1.3, y + 0.4, 10.5, 0.4, desc, font_size=13, color=DIM)

# ── SLIDE 6: Benchmarks ───────────────────────────────────────
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide, BG_DARK)
add_accent_bar(slide, 0.8, 0.7, 0.08, 0.45)
add_text_box(slide, 1.1, 0.5, 10, 0.8, "Proven Performance",
             font_size=36, color=WHITE, bold=True)

# Left column: Benchmarks
add_text_box(slide, 1.1, 1.6, 5, 0.4, "Benchmarks", font_size=20, color=ACCENT, bold=True)
add_bullet_list(slide, 1.1, 2.2, 5, 3.5, [
    "16/16 unit tests passing",
    "12/12 benchmark tasks processed",
    "Routing latency: ~10-30ms per task",
    "All tasks can route at ZERO scored tokens",
    "Self-eval gate prevents accuracy drops",
    "14 task types in YAML registry",
    "Configurable thresholds via env vars",
], font_size=15, color=WHITE)

# Right column: Technical
add_text_box(slide, 7.0, 1.6, 5, 0.4, "Technical Stack", font_size=20, color=ACCENT, bold=True)
add_bullet_list(slide, 7.0, 2.2, 5, 3.5, [
    "DeepSeek V4 Pro (remote)",
    "Qwen2.5-7B-Instruct (local)",
    "all-MiniLM-L6-v2 (classifier)",
    "AMD MI300X 192GB HBM3",
    "vLLM + ROCm 7.2.1",
    "Flask web demo (no Gradio needed)",
    "Docker + docker compose ready",
], font_size=15, color=WHITE)

# Bottom: Key metrics
metrics = [
    ("100%", "Local tasks\nat zero cost"),
    ("0 tokens", "Router\nclassification"),
    ("~20ms", "Routing\ndecision time"),
    ("16/16", "Unit tests\npassing"),
]
for i, (val, label) in enumerate(metrics):
    x = 1.1 + i * 3.1
    shape = slide.shapes.add_shape(
        1, Inches(x), Inches(5.5), Inches(2.7), Inches(1.5))
    shape.fill.solid()
    shape.fill.fore_color.rgb = BG_CARD
    shape.line.fill.background()
    add_text_box(slide, x, 5.6, 2.7, 0.7, val, font_size=28, color=ACCENT, bold=True,
                 alignment=PP_ALIGN.CENTER)
    add_text_box(slide, x, 6.2, 2.7, 0.5, label, font_size=12, color=DIM,
                 alignment=PP_ALIGN.CENTER)

# ── SLIDE 7: Thank You ────────────────────────────────────────
slide = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(slide, BG_DARK)

add_text_box(slide, 0, 2.0, 13.3, 1.2, "Thank You",
             font_size=56, color=WHITE, bold=True, alignment=PP_ALIGN.CENTER)

add_text_box(slide, 0, 3.5, 13.3, 0.5, "github.com/mhrzmn/tokenwise",
             font_size=20, color=ACCENT, alignment=PP_ALIGN.CENTER)

items = [
    "Built on AMD MI300X with ROCm 7.2.1",
    "Containerized — one command to run: docker compose up",
    "MIT License — open source",
]
for i, item in enumerate(items):
    add_text_box(slide, 0, 4.3 + i * 0.4, 13.3, 0.3, item,
                 font_size=16, color=DIM, alignment=PP_ALIGN.CENTER)

add_text_box(slide, 0, 6.0, 13.3, 0.5, "Questions?",
             font_size=28, color=WHITE, bold=True, alignment=PP_ALIGN.CENTER)

# ── Save ───────────────────────────────────────────────────────
out = Path(__file__).resolve().parent.parent / "TokenWise_Slides.pptx"
prs.save(str(out))
print(f"Slides saved to: {out}")
print(f"Slides: {len(prs.slides)}")
