"""Build working_plan.pdf (the working plan for the practical task)."""
import sys
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (KeepTogether, ListFlowable, ListItem, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

OUT = sys.argv[1] if len(sys.argv) > 1 else "working_plan.pdf"
INK = colors.HexColor("#1f2937")
ACCENT = colors.HexColor("#1e3a8a")
MUTED = colors.HexColor("#6b7280")
RULE = colors.HexColor("#d1d5db")
HEAD_BG = colors.HexColor("#e8edf7")

ss = getSampleStyleSheet()
TITLE = ParagraphStyle("t", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=20,
                       textColor=ACCENT, alignment=TA_LEFT, spaceAfter=2, leading=24)
SUB = ParagraphStyle("s", fontName="Helvetica", fontSize=10, textColor=MUTED, leading=14, spaceAfter=10)
H1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=13.5, textColor=ACCENT,
                    spaceBefore=12, spaceAfter=5, leading=17)
H2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=10.5, textColor=INK,
                    spaceBefore=7, spaceAfter=3, leading=14)
BODY = ParagraphStyle("b", fontName="Helvetica", fontSize=9.5, textColor=INK, leading=13.2, spaceAfter=4)
CELL = ParagraphStyle("c", fontName="Helvetica", fontSize=8.3, textColor=INK, leading=10.6)
CELLB = ParagraphStyle("cb", parent=CELL, fontName="Helvetica-Bold")
NOTE = ParagraphStyle("n", parent=BODY, fontSize=8.8, textColor=MUTED, leading=12)

story = []


def p(text, style=BODY):
    story.append(Paragraph(text, style))


def bullets(items, style=BODY):
    story.append(ListFlowable(
        [ListItem(Paragraph(t, style), leftIndent=12, value="circle") for t in items],
        bulletType="bullet", start="•", leftIndent=12, bulletFontSize=7, spaceAfter=4))


def steps(items):
    story.append(ListFlowable(
        [ListItem(Paragraph(t, BODY), leftIndent=16) for t in items],
        bulletType="1", leftIndent=16, bulletFontName="Helvetica-Bold", bulletFontSize=9, spaceAfter=4))


def table(rows, widths, keep=True):
    data = [[Paragraph(c, CELLB if i == 0 else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HEAD_BG),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, ACCENT),
        ("LINEBELOW", (0, 1), (-1, -1), 0.4, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(t)
    story.append(Spacer(1, 6))


W = A4[0] - 36 * mm  # usable width

# ---------------------------------------------------------------- title
p("Working Plan", TITLE)
p("Data Scientist (AI Training &amp; Dataset Engineering) practical task &middot; "
  "customer-support SFT on Qwen2.5-1.5B-Instruct", SUB)

p("<b>Goal.</b> Turn the uncleaned <font face='Courier'>raw_train.jsonl</font> (2,000 rows) into a clean, "
  "auditable SFT set; fine-tune Qwen2.5-1.5B-Instruct with QLoRA; compare base vs fine-tuned on the 200 "
  "held-out test items with exact-match metrics; and write a scale-up plan for GLM-5.3-Flash. "
  "Every step is a script with a fixed seed (42), so the whole result can be re-run end to end.")

# ---------------------------------------------------------------- 1. data
p("1. What the data looks like (first inspection)", H1)
table([
    ["Item", "Finding"],
    ["Size", "Train 2,000 rows: extraction 525, intent 508, math 491, tool_call 476. "
             "Test 200 rows: 50 per task. All rows have the expected fields; ids are unique."],
    ["Prompts", "Each task uses exactly one fixed instruction header; only the message / request / problem varies."],
    ["Generation", "Messages come from a small set of templates (about 40 intent, 10 extraction, 10 tool-call "
                   "and 6 math templates). So a rule-based solver can recompute the correct answer for every row "
                   "and catch labels that are <i>silently</i> wrong, not only badly formatted."],
    ["Visible noise", "Empty answers, refusals, truncated JSON / working, translated labels and JSON keys, "
                      "math answered in French / German / Spanish, wrong tool names, intent mislabels, "
                      "customer e-mails / phone numbers / names, casing and spacing noise."],
], [32 * mm, W - 32 * mm])

# ---------------------------------------------------------------- 2. timeline
p("2. Time budget (2 hours of work)", H1)
table([
    ["Time", "Block", "Output"],
    ["0:00 - 0:45", "Part A: profile, build checker, clean, split, chat template",
     "clean train/val JSONL, removed_rows.csv, counts table"],
    ["0:45 - 1:25", "Part B: QLoRA run on a free Colab / Kaggle T4 (runs in the background)",
     "adapter, loss curves, hyper-params, GPU / memory / time log"],
    ["0:45 - 1:10", "In parallel: Part D scale-up plan, README skeleton", "scale_up_plan.pdf draft"],
    ["1:25 - 1:55", "Part C: base and fine-tuned inference on 200 items, scoring, manual check, error analysis",
     "predictions.jsonl, results table, 30 hand checks, 10 explained errors"],
    ["1:55 - 2:25", "README answers (8 questions), AI usage report, push to public GitHub", "final link"],
], [24 * mm, 82 * mm, W - 106 * mm])

# ---------------------------------------------------------------- 3. Part A
p("3. Part A: Clean the data (30% of the grade)", H1)
p("<b>Approach.</b> Run a single <font face='Courier'>clean.py</font> as an ordered pipeline. Each step sees "
  "only the rows that survived the previous steps, so every row is counted once, under the first problem "
  "that caught it. Every affected id is written to <font face='Courier'>removed_rows.csv</font> "
  "(<font face='Courier'>id,action,reason</font>), and the script prints how many rows each step changed.")

table([
    ["#", "Problem", "How to detect it", "Action and why", "Seen so far"],
    ["1", "Overlap with test.jsonl (leakage)",
     "Normalise text (lowercase, collapse spaces, strip greetings / sign-offs / PII), then exact match; "
     "plus word 3-gram Jaccard &gt;= 0.9 against all 200 test items.",
     "<b>Remove</b>. Training on test items inflates scores; the brief makes this a hard fail.", "to run"],
    ["2", "Exact and near duplicates in train",
     "Same normalised instruction and same response: keep the first. Same instruction with a different "
     "response goes to step 7 (conflict).",
     "<b>Remove</b> the copies. Duplicates over-weight a few templates.", "to run"],
    ["3", "Empty responses", "<font face='Courier'>response.strip() == ''</font>",
     "<b>Remove</b>. Teaches the model to output nothing.", "about 15"],
    ["4", "Refusals (\"As an AI language model...\", \"I'm sorry, but I cannot...\", \"I am unable...\")",
     "Regex on a short list of refusal phrases.",
     "<b>Remove</b>. Every request here is answerable; refusals teach the wrong behaviour.", "about 15"],
    ["5", "Truncated output: JSON cut off, math with no final Answer line",
     "JSON fails to parse; math working stops mid-line.",
     "<b>Remove</b>. A cut-off target teaches the model to stop early and emit invalid JSON.",
     "28 extraction, about 25 tool_call, about 15 math"],
    ["6", "Wrong language: translated intent labels (bestellstatus, estado_del_pedido...), translated JSON "
          "keys (produit, cantidad...), math answered in FR / DE / ES",
     "Label not in the 8 intents; JSON keys not the 4 expected; no English Answer: line.",
     "<b>Fix</b> labels and keys with a one-to-one map (nothing is lost). <b>Remove</b> non-English math, "
     "because the working is gone.", "17 labels, 17 key sets, about 15 math"],
    ["7", "Wrong labels and values: intent mislabels, wrong tool name (get_weather with an order_id), "
          "wrong arithmetic, wrong extracted value",
     "Compare each response with the rule-based checker (gold.py). Check the checker on rows where "
     "train labels agree, before trusting it.",
     "<b>Remove</b>. I do not overwrite labels from my own rules alone; removal is the safer choice. "
     "Fixing is an option if the checker is near-perfect.", "about 25 intent, 11 tool_call, math to run"],
    ["8", "Personal data: e-mails, phone numbers, full names in customer messages",
     "Regex for e-mail, phone formats and \"This is &lt;Name&gt;\" / \"Contact: &lt;Name&gt;\".",
     "<b>Mask</b> as [EMAIL], [PHONE], [NAME]. Keeps the useful example, removes PII the model could memorise.",
     "about 40"],
    ["9", "Surface noise: lowercase, double spaces, \"Hi there,\" prefix, missing \"?\", \":)\"",
     "Template clustering.",
     "<b>Keep (not fixed)</b>. It works as augmentation and makes the model robust to real users. "
     "This is the problem I choose not to fix.", "-"],
], [6 * mm, 37 * mm, 47 * mm, 52 * mm, W - 142 * mm], keep=False)

p("Extra checks", H2)
bullets([
    "Ambiguous dd/mm dates (every slash date in the data reads day-first; confirm none could be read both ways).",
    "Plural product names (\"wireless mice\") must map to the canonical singular (\"wireless mouse\").",
    "Answer format consistency (27.20 vs 27.2) and class balance per task after cleaning.",
    "Run the checker once on test references and report its agreement only. It is never used to tune cleaning.",
])

p("Format and split", H2)
steps([
    "Wrap each clean row in the Qwen chat template: system prompt, user = instruction, assistant = response.",
    "Stratified 90 / 10 train / validation split by task, seed 42. Save as JSONL.",
    "Write a counts table: rows in, rows removed / fixed / masked per step, rows out per task.",
])

# ---------------------------------------------------------------- 4. Part B
p("4. Part B: Fine-tune (free Colab / Kaggle T4)", H1)
table([
    ["Setting", "Value", "Reason"],
    ["Base model", "Qwen2.5-1.5B-Instruct", "Suggested in the brief; strong at JSON and following instructions; "
                                           "fits a 16 GB T4 with QLoRA."],
    ["Method", "QLoRA (4-bit NF4), TRL SFTTrainer, loss on the assistant turn only",
     "Lowest memory; prompt tokens are fixed headers and should not be learned."],
    ["LoRA", "rank 16, alpha 32, dropout 0.05; q,k,v,o,gate,up,down",
     "Enough capacity for 4 narrow formats without overfitting ~1.7k rows."],
    ["Optimiser", "lr 2e-4, cosine, 3% warmup, paged AdamW 8-bit", "Standard, stable range for LoRA."],
    ["Batch / epochs", "effective batch 16, 2 epochs", "About 200 steps; enough to learn the formats."],
    ["Context", "max length 512", "Longest row is under 300 tokens."],
    ["Logging", "train and val loss every 10 steps, plot; GPU type; max memory; wall-clock time; seed 42",
     "All required by the brief."],
], [26 * mm, 62 * mm, W - 88 * mm])

# ---------------------------------------------------------------- 5. Part C
p("5. Part C: Evaluate", H1)
steps([
    "Run base and fine-tuned models on all 200 test items with the <b>same</b> chat prompt and greedy decoding "
    "(temperature 0, max 256 new tokens). Save raw, unedited outputs to predictions.jsonl.",
    "Score with <b>exact match per task</b>, because each answer has one correct form: intent = label after "
    "trimming case / whitespace; extraction and tool_call = parsed JSON equal to the reference (numbers "
    "normalised); math = final Answer: number within +/- 0.01. Also report the JSON-valid rate.",
    "Measure confidence: 95% bootstrap interval per model, and a McNemar test on paired base vs fine-tuned "
    "results (n = 50 per task is small).",
    "Check 30 answers by hand, spread across tasks and both models; note any metric mistakes.",
    "Explain 10 fine-tuned errors and label each cause as <b>data</b>, <b>model</b> or <b>training</b>.",
])

# ---------------------------------------------------------------- 6. Part D
p("6. Part D: Scale-up plan for GLM-5.3-Flash (at most 2 pages)", H1)
bullets([
    "<b>Training method:</b> LoRA on the bf16 weights of the 321B MoE (18B active). Freeze the router; put adapters "
    "on attention and expert / shared MLPs; use expert parallelism (DeepSpeed or Megatron).",
    "<b>Hardware:</b> one node of 8x H100 80 GB (or H200); a few GPU-hours per epoch for data of this size, plus "
    "setup and evaluation time.",
    "<b>Quantization:</b> merge adapters, re-quantize to W4A16 (GPTQ / AWQ) with calibration data drawn from this task.",
    "<b>Release checks:</b> held-out eval in bf16 and W4A16; general-ability and safety regression suites; JSON-valid "
    "rate; latency and throughput in vLLM (tensor parallel 4); shadow traffic, canary rollout, rollback plan.",
    "<b>Cost:</b> rough GPU-hour and dollar estimate in the PDF.",
])

# ---------------------------------------------------------------- 7. deliverables
p("7. Deliverables (public GitHub repository)", H1)
table([
    ["File", "Contents"],
    ["src/gold.py, src/clean.py, src/eval.py", "Rule-based checker, cleaning pipeline, scoring (fixed seed)."],
    ["notebooks/finetune.ipynb", "QLoRA training and inference for both models, ready to run on Colab / Kaggle."],
    ["removed_rows.csv", "Every removed, fixed or masked row: id, action, reason."],
    ["predictions.jsonl", "{\"id\", \"base\", \"finetuned\"} raw outputs, one line per test item."],
    ["scale_up_plan.pdf", "Part D, at most 2 pages."],
    ["README.md", "Answers to the 8 questions, results table (base vs fine-tuned per task), loss plot, "
                  "AI usage report."],
], [55 * mm, W - 55 * mm])

p("8. Risks and how I handle them", H1)
bullets([
    "<b>No local GPU:</b> training and inference run on Colab / Kaggle; everything else runs locally.",
    "<b>Checker bias:</b> the rule-based checker could be wrong; validate it on rows where labels agree, and "
    "remove (not overwrite) the rows it disputes.",
    "<b>Running out of time:</b> cleaning and evaluation come first; if training is cut short, submit what exists "
    "and say in the README what is missing.",
])

p("Counts marked \"about\" come from first-pass profiling and will be replaced by exact numbers from clean.py.", NOTE)


def footer(c, doc):
    c.saveState()
    c.setFont("Helvetica", 7.5)
    c.setFillColor(MUTED)
    c.drawString(18 * mm, 10 * mm, "Working plan - customer-support SFT practical task")
    c.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
    c.restoreState()


SimpleDocTemplate(OUT, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                  bottomMargin=16 * mm, title="Working Plan", author="Candidate").build(
    story, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT)
