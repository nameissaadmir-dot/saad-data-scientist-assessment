"""Builds scale_up_plan.pdf (Part D, at most 2 pages). Run: python src/make_scaleup_pdf.py"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OUT = Path(__file__).resolve().parent.parent / "scale_up_plan.pdf"
INK, ACCENT, MUTED = colors.HexColor("#1f2937"), colors.HexColor("#1e3a8a"), colors.HexColor("#6b7280")
RULE, HEAD_BG = colors.HexColor("#d1d5db"), colors.HexColor("#e8edf7")
TITLE = ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=16, textColor=ACCENT, leading=19, spaceAfter=1)
SUB = ParagraphStyle("s", fontName="Helvetica", fontSize=8.5, textColor=MUTED, leading=11, spaceAfter=5)
H1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=10.5, textColor=ACCENT, spaceBefore=6, spaceAfter=2.5, leading=13)
BODY = ParagraphStyle("b", fontName="Helvetica", fontSize=8.6, textColor=INK, leading=11.3, spaceAfter=2.5)
CELL = ParagraphStyle("c", fontName="Helvetica", fontSize=7.9, textColor=INK, leading=9.8)
CELLB = ParagraphStyle("cb", parent=CELL, fontName="Helvetica-Bold")
W = A4[0] - 32 * mm
story = []


def p(t, s=BODY):
    story.append(Paragraph(t, s))


def bullets(items):
    story.append(ListFlowable([ListItem(Paragraph(t, BODY), leftIndent=10) for t in items],
                              bulletType="bullet", start="•", leftIndent=10, bulletFontSize=6, spaceAfter=2))


def table(rows, widths):
    data = [[Paragraph(c, CELLB if i == 0 else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), HEAD_BG), ("LINEBELOW", (0, 0), (-1, 0), 0.7, ACCENT),
                           ("LINEBELOW", (0, 1), (-1, -1), 0.3, RULE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                           ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    story.append(t)
    story.append(Spacer(1, 3))


p("Scale-up plan: fine-tuning GLM-5.3-Flash for the support assistant", TITLE)
p("Part D &middot; MoE, ~321B total / ~18B active parameters per token &middot; production: 4-bit W4A16 build on vLLM, 4x H100 80 GB", SUB)

p("1. Starting point and the main decision", H1)
p("The 1.5B experiment showed that this task is mostly about <b>output format and label conventions</b>, and that "
  "data quality matters more than model size: 460 of 2,000 raw rows (23%) had to be removed and 34 fixed. A 321B MoE already "
  "has the knowledge, so the goal is a small, low-risk adapter, not new capabilities. The key constraint is that "
  "production runs a <b>4-bit</b> build: whatever we train must still be accurate <i>after</i> quantization, so "
  "the release checks are run on the exact W4A16 artefact that vLLM will serve, not on the bf16 training checkpoint.")

p("2. Data", H1)
bullets([
    "Reuse the Part A pipeline unchanged (test-overlap removal, broken / refusal / truncated rows, rule-based answer "
    "checks, deduplication, PII masking), scaled to the full production dataset and run before every training job.",
    "Deduplicate against <b>every</b> evaluation and regression set, not only the task test set.",
    "Mix in 10-20% general instruction / tool-use replay data so the big model does not lose general ability "
    "while it learns narrow formats. Keep 5% of the task data as validation; never tune on the release test set.",
])

p("3. Hardware and memory", H1)
table([
    ["Stage", "Memory need (approx.)", "Hardware"],
    ["Serving today", "W4A16 weights ~0.5 byte/param = ~165-175 GB incl. scales; rest of 320 GB for KV cache",
     "4x H100 80 GB, vLLM, tensor parallel 4"],
    ["LoRA training (recommended)", "bf16 weights 321B x 2 bytes = ~640 GB, + LoRA params/optimizer (&lt;1 GB) "
     "+ activations (short sequences, checkpointing)", "1 node 8x H200 141 GB (1.1 TB) or 2 nodes 16x H100 80 GB; "
     "FSDP/ZeRO-3 + expert parallelism"],
    ["QLoRA training (budget option)", "4-bit base ~170 GB + adapters + activations", "1 node 8x H100 (fits on 4)"],
    ["Merge + re-quantize", "bf16 merge, then GPTQ layer by layer on CPU-offloaded weights", "same training node"],
], [32 * mm, 80 * mm, W - 112 * mm])

p("4. Training method", H1)
bullets([
    "<b>LoRA on the bf16 weights</b> (not full fine-tuning): rank 16-32, alpha 2x rank, on attention projections "
    "and the shared-expert MLP. <b>Router and routed experts frozen</b>: with a few thousand examples, updating them "
    "risks breaking expert load balance and causing forgetting, and the format-learning signal does not need them. "
    "If validation shows under-fitting, add LoRA on routed-expert MLPs with the auxiliary load-balancing loss kept on.",
    "Starting point: lr 1e-4 (lower than for 1.5B), cosine, 3% warmup, 2 epochs, global batch 32, sequence length "
    "1,024, bf16, loss on assistant tokens only, fixed seed. Framework: one that supports GLM-style MoE with expert "
    "parallelism (e.g. Megatron-based NeMo, ms-swift or LLaMA-Factory with DeepSpeed). Small sweep: 2 learning rates "
    "x 2 ranks, chosen on the validation set.",
    "<b>Why bf16 LoRA over QLoRA:</b> QLoRA trains against NF4 weights, but production uses a different 4-bit format "
    "(GPTQ/AWQ W4A16), so neither option gives exact train/serve parity; bf16 LoRA gives the cleanest weights to "
    "re-quantize and the budget difference is small (section 7).",
])

p("5. Quantization and bringing it back to production", H1)
bullets([
    "<b>Option A (default): merge and re-quantize.</b> Merge the adapter into the bf16 weights, then quantize to "
    "W4A16 (GPTQ, group size 128, symmetric) with llm-compressor so vLLM loads it directly. Calibration set: ~512 "
    "sequences, half general data, half task data, so the quantizer sees the new output formats.",
    "<b>Option B (fast path):</b> keep today's W4A16 base and serve the unmerged adapter with vLLM's LoRA support "
    "(attention-only adapters are the best supported). No re-quantization and instant rollback (unload the adapter), "
    "but the adapter was trained on bf16 weights, so the accuracy loss must be measured. Ship B first if its "
    "numbers pass the gates; move to A if the loss is too large.",
])

p("6. Checks before release (all run on the W4A16 build served by vLLM, TP=4)", H1)
table([
    ["Check", "Pass gate"],
    ["Task accuracy: exact match per task on the held-out test set, with bootstrap CIs and McNemar vs current production",
     "Significantly better than production; W4A16 within 1 point of the bf16 tuned model on every task"],
    ["Format safety: JSON validity and tool-call schema validation on all structured outputs", "100% valid on test; no new failure types"],
    ["General regression: instruction following, reasoning/math, multilingual, long context, tool use (internal suite)",
     "No drop larger than 1-2 points vs production"],
    ["Safety: refusal / harmful-request suite, PII probes (masked data must not come back)", "No regression"],
    ["Quantization health: KL divergence of W4A16 vs bf16 tokens on validation; expert-load histogram", "No outlier layers or collapsed experts"],
    ["Serving: throughput, p50/p95 latency and KV-cache headroom at target concurrency on 4x H100", "Within 5% of the current build"],
    ["Rollout: shadow traffic, then canary 5% -> 25% -> 100%, watching task success, JSON errors and escalation rate",
     "Automatic rollback to the previous model tag on any alert"],
], [118 * mm, W - 118 * mm])

p("7. Rough cost and time", H1)
table([
    ["Step", "GPU-hours", "Calendar"],
    ["Environment, checkpoint loading, smoke tests on a small data slice", "~50 (8 GPUs x 6 h)", "1-2 days"],
    ["Training: 4-run sweep + final run (compute is small: ~6 x 18B active x tokens; a 1-2M-token epoch is minutes, "
     "loading and MoE overheads dominate)", "~60", "1 day"],
    ["Merge + GPTQ W4A16 quantization of 321B weights", "~30", "0.5 day"],
    ["Evaluation of bf16 and W4A16 builds + regression and safety suites on vLLM", "~50 (4 GPUs x 12 h)", "1-2 days"],
    ["Load test, shadow and canary (on existing serving capacity)", "~30 extra", "2-3 days"],
    ["<b>Total</b>", "<b>~220 GPU-h, about $700-1,100</b> at $3-5 per H100/H200 GPU-hour; budget $2k for re-runs",
     "<b>~1-1.5 weeks</b>, 1 engineer"],
], [100 * mm, 48 * mm, W - 148 * mm])
p("The money is small; the real costs are engineering time and the risk of a silent regression, which is why most "
  "of the plan is evaluation. Prices are on-demand cloud list prices; reserved capacity would roughly halve them.", BODY)


def footer(c, doc):
    c.saveState()
    c.setFont("Helvetica", 7)
    c.setFillColor(MUTED)
    c.drawRightString(A4[0] - 16 * mm, 9 * mm, f"Scale-up plan, page {doc.page}")
    c.restoreState()


SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=13 * mm,
                  bottomMargin=14 * mm, title="Scale-up plan: GLM-5.3-Flash").build(
    story, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT)
