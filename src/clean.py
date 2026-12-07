"""Part A: clean raw_train.jsonl, log every change, format with the chat template, split.

Steps run in order; each step only sees rows that survived the previous ones, so every
row is counted once, under the first problem that caught it.

  1  remove  overlap with test.jsonl (normalised match)
  2  remove  empty response
  3  remove  refusal
  4  remove  truncated output (JSON does not parse / math has no Answer line)
  5  remove  math answered in another language (working is lost)
  6  fix     translated intent labels and JSON keys (one-to-one map), then re-checked
  7  remove  answer disagrees with the rule-based checker (wrong label / value / arithmetic)
  8  remove  duplicate (same task + same normalised message; first copy kept)
  9  mask    e-mail, phone, name in the customer message

Outputs:
  data/clean.jsonl            cleaned rows (id, task, instruction, response)
  data/train.jsonl, val.jsonl chat-formatted 90/10 split, stratified by task
  removed_rows.csv            id,action,reason for every removed / fixed / masked row
  reports/cleaning_report.md  counts per step and per task

Usage: python src/clean.py
"""
import collections
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from gold import solve, norm_json  # noqa: E402
from quality import (EXTRACTION_KEYS, KEY_FIX, LABEL_FIX, classify, compact,  # noqa: E402
                     has_pii, mask_pii, norm_text, wrong_detail)

SEED = 42
VAL_FRACTION = 0.10
SYSTEM_PROMPT = "You are a helpful customer-support assistant."

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REPORTS = ROOT / "reports"


def chatml(messages):
    """Qwen2.5 chat template (ChatML). The notebook asserts this equals
    tokenizer.apply_chat_template(...) so the two can never drift apart."""
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)


def main():
    raw = [json.loads(l) for l in open(DATA / "raw_train.jsonl")]
    test = [json.loads(l) for l in open(DATA / "test.jsonl")]
    rows = {r["id"]: dict(r) for r in raw}          # working copy, insertion-ordered
    log = []                                        # (id, action, reason)
    steps = []                                      # (step, action, n, per-task counts)

    def record(step, action, ids_reasons):
        tasks = collections.Counter(rows[i]["task"] for i, _ in ids_reasons)
        for i, reason in ids_reasons:
            log.append((i, action, reason))
        if action == "removed":
            for i, _ in ids_reasons:
                del rows[i]
        steps.append((step, action, len(ids_reasons), dict(tasks)))

    # 1. overlap with test ------------------------------------------------------------
    test_index = {}
    for t in test:
        test_index.setdefault((t["task"], norm_text(t["instruction"])), t["id"])
    exact_test = {t["instruction"] for t in test}
    hits = []
    for i, r in rows.items():
        key = (r["task"], norm_text(r["instruction"]))
        if key in test_index:
            how = "identical instruction" if r["instruction"] in exact_test else "same message after normalisation"
            hits.append((i, f"overlaps test item {test_index[key]} ({how})"))
    record("1 Overlap with test.jsonl", "removed", hits)

    category = {i: classify(r) for i, r in rows.items()}

    # 2-5. broken responses ----------------------------------------------------------
    for step, cat, reason in [
        ("2 Empty response", "empty", "empty response"),
        ("3 Refusal", "refusal", "refusal instead of an answer"),
        ("4 Truncated output", "truncated", None),
        ("5 Math answered in another language", "foreign_math", "math answer in French/German/Spanish, no English working"),
    ]:
        sel = []
        for i in [i for i in rows if category[i] == cat]:
            if reason:
                sel.append((i, reason if cat != "refusal" else f"refusal: {rows[i]['response'][:60]!r}"))
            elif rows[i]["task"] == "math":
                sel.append((i, "truncated working, no final Answer line"))
            else:
                sel.append((i, "truncated JSON (does not parse)"))
        record(step, "removed", sel)

    # unexpected formats we have no rule for (none expected; kept as a safety net)
    record("5b Unknown label / keys", "removed",
           [(i, f"unrecognised response format: {rows[i]['response'][:60]!r}")
            for i in rows if category[i] in ("invalid_label", "invalid_keys")])

    # 6. fix translations, then re-check against the checker ---------------------------
    fixed_label, fixed_keys = [], []
    for i, r in rows.items():
        if category[i] == "translated_label":
            old = r["response"]
            r["response"] = LABEL_FIX[old]
            fixed_label.append((i, f"translated intent label '{old}' -> '{r['response']}'"))
        elif category[i] == "translated_keys":
            obj = json.loads(r["response"])
            old_keys = list(obj)
            obj = {KEY_FIX[k]: v for k, v in obj.items()}
            r["response"] = compact({k: obj[k] for k in EXTRACTION_KEYS})
            fixed_keys.append((i, f"translated JSON keys {old_keys} -> English"))
        else:
            continue
        category[i] = classify(r)          # a fixed row must now be fully correct
    record("6a Translated intent label", "fixed", fixed_label)
    record("6b Translated JSON keys", "fixed", fixed_keys)

    # 7. wrong answers ---------------------------------------------------------------
    record("7 Wrong answer (rule-based checker)", "removed",
           [(i, wrong_detail(rows[i])) for i in rows
            if category[i] in ("wrong_label", "wrong_value", "wrong_math")])
    assert all(category[i] == "ok" for i in rows), "every surviving row must pass the checker"

    # 8. duplicates ------------------------------------------------------------------
    first = {}
    dups = []
    for i, r in rows.items():
        key = (r["task"], norm_text(r["instruction"]))
        if key in first:
            exact = r["instruction"] == rows[first[key]]["instruction"]
            dups.append((i, f"{'exact' if exact else 'near'} duplicate of {first[key]}"))
        else:
            first[key] = i
    record("8 Duplicate", "removed", dups)

    # 9. personal data ---------------------------------------------------------------
    masked = []
    for i, r in rows.items():
        if has_pii(r["instruction"]) or has_pii(r["response"]):
            kinds = [k for k, rx in (("e-mail", "@"), ("phone", "+"), ("name", "This is |Contact: "))
                     if any(s in r["instruction"] for s in rx.split("|"))]
            r["instruction"] = mask_pii(r["instruction"])
            r["response"] = mask_pii(r["response"])
            masked.append((i, f"{', '.join(kinds)} in customer message"))
    record("9 Personal data", "masked", masked)

    # final sanity checks ------------------------------------------------------------
    clean = list(rows.values())
    for r in clean:
        assert not has_pii(r["instruction"])
        g = solve(r["task"], r["instruction"])        # masking must not change the answer
        if r["task"] in ("extraction", "tool_call"):
            assert norm_json(json.loads(r["response"])) == norm_json(g), r["id"]
    leaked = {(r["task"], norm_text(r["instruction"])) for r in clean} & set(test_index)
    assert not leaked, "test overlap survived cleaning"

    # write outputs ------------------------------------------------------------------
    with open(DATA / "clean.jsonl", "w") as f:
        for r in clean:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(ROOT / "removed_rows.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "action", "reason"])
        for row in sorted(log, key=lambda x: x[0]):
            w.writerow(row)

    # stratified split
    rng = random.Random(SEED)
    by_task = collections.defaultdict(list)
    for r in clean:
        by_task[r["task"]].append(r)
    train, val = [], []
    for task in sorted(by_task):
        items = by_task[task][:]
        rng.shuffle(items)
        n_val = round(len(items) * VAL_FRACTION)
        val += items[:n_val]
        train += items[n_val:]
    rng.shuffle(train)
    rng.shuffle(val)

    def to_chat(r):
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": r["instruction"]},
                {"role": "assistant", "content": r["response"]}]
        return {"id": r["id"], "task": r["task"], "messages": msgs, "text": chatml(msgs)}

    for name, part in (("train", train), ("val", val)):
        with open(DATA / f"{name}.jsonl", "w") as f:
            for r in part:
                f.write(json.dumps(to_chat(r), ensure_ascii=False) + "\n")

    # report -------------------------------------------------------------------------
    REPORTS.mkdir(exist_ok=True)
    tasks = ["intent", "extraction", "tool_call", "math"]
    raw_counts = collections.Counter(r["task"] for r in raw)
    lines = ["# Cleaning report", "",
             f"Input: {len(raw)} rows. Output: {len(clean)} rows "
             f"({len(train)} train / {len(val)} validation, seed {SEED}).", "",
             "| Step | Action | Rows | " + " | ".join(tasks) + " |",
             "|---|---|---:|" + "---:|" * len(tasks)]
    for step, action, n, per in steps:
        if n == 0:
            continue
        lines.append(f"| {step} | {action} | {n} | " + " | ".join(str(per.get(t, 0)) for t in tasks) + " |")
    removed = sum(n for _, a, n, _ in steps if a == "removed")
    fixed = sum(n for _, a, n, _ in steps if a == "fixed")
    masked_n = sum(n for _, a, n, _ in steps if a == "masked")
    lines += ["", f"Total: {removed} removed, {fixed} fixed, {masked_n} masked "
                  f"({len(log)} lines in removed_rows.csv).", "",
              "| Task | Raw | Clean | Train | Val |", "|---|---:|---:|---:|---:|"]
    for t in tasks:
        lines.append(f"| {t} | {raw_counts[t]} | {len(by_task[t])} | "
                     f"{sum(r['task'] == t for r in train)} | {sum(r['task'] == t for r in val)} |")
    lines.append(f"| **all** | {len(raw)} | {len(clean)} | {len(train)} | {len(val)} |")
    if clean:
        dist = collections.Counter(r["response"] for r in clean if r["task"] == "intent")
        lines += ["", "Intent label balance after cleaning: " +
                  ", ".join(f"{k} {v}" for k, v in sorted(dist.items()))]
    (REPORTS / "cleaning_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
