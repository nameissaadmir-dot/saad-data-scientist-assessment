"""Part C: score predictions.jsonl against test.jsonl.

Metric: exact match per task (each test item has one correct answer):
  intent      predicted label == reference label (case / surrounding whitespace / final '.' ignored)
  extraction  parsed JSON == reference JSON (numbers compared as numbers; a ```json fence is tolerated)
  tool_call   parsed JSON == reference JSON (tool name and every argument)
  math        last 'Answer: <number>' line within 0.01 of the reference number
Secondary: format validity (valid JSON / valid label / has Answer line) and field-level accuracy
for extraction and tool_call, which shows *how close* a wrong JSON answer was.

Uncertainty: 95% bootstrap intervals (10,000 resamples of the 200 items, seed 42) and an exact
McNemar test on the paired base vs fine-tuned results.

Outputs (reports/): results.md, manual_review.csv (30 items to check by hand),
finetuned_errors.csv (every fine-tuned error with an automatic error type).

Usage: python src/eval.py [--predictions predictions.jsonl] [--out reports]
"""
import argparse
import collections
import csv
import json
import random
import re
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from gold import INTENTS, is_correct, norm_json, parse_json, parse_math_answer  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TASKS = ["intent", "extraction", "tool_call", "math"]
MODELS = ["base", "finetuned"]
SEED = 42


def format_ok(task, out):
    if task == "intent":
        return out.strip().strip(".").strip().lower() in INTENTS
    if task == "math":
        return parse_math_answer(out) is not None
    return isinstance(parse_json(out), dict)


def lenient_intent(out, ref):
    """Correct if the reference is the only one of the 8 labels mentioned anywhere in the output."""
    found = {l for l in INTENTS if l in out.lower()}
    return found == {ref.strip().lower()}


def lenient_math(out, ref):
    """Final number the model commits to, ignoring markdown / LaTeX / % / thousands commas:
    an 'Answer' line if there is one (e.g. '**Answer:** 40%'), otherwise the last number in the text."""
    clean = re.sub(r"[*$\\%]|\\\(|\\\)", "", out).replace(",", "")
    m = re.findall(r"answer\s*(?:is)?\s*:?\s*(-?\d+(?:\.\d+)?)", clean, flags=re.I)
    nums = m or re.findall(r"-?\d+(?:\.\d+)?", clean)
    return bool(nums) and abs(float(nums[-1]) - parse_math_answer(ref)) <= 0.01


def field_score(task, out, ref):
    """Fraction of reference fields reproduced exactly (extraction / tool_call only)."""
    pred, gold = parse_json(out), json.loads(ref)
    if not isinstance(pred, dict):
        return 0.0
    if task == "tool_call":
        args = pred.get("arguments") if isinstance(pred.get("arguments"), dict) else {}
        fields = [norm_json(pred.get("tool")) == norm_json(gold["tool"])]
        fields += [norm_json(args.get(k)) == norm_json(v) for k, v in gold["arguments"].items()]
    else:
        fields = [norm_json(pred.get(k)) == norm_json(v) for k, v in gold.items()]
    return sum(fields) / len(fields)


def error_type(task, out, ref):
    if task == "intent":
        o = out.strip().strip(".").strip().lower()
        return f"wrong label ({o} vs {ref})" if o in INTENTS else f"not a valid label: {out.strip()[:40]!r}"
    if task == "math":
        a = parse_math_answer(out)
        return "no 'Answer:' line" if a is None else f"wrong number ({a:g} vs {parse_math_answer(ref):g})"
    pred, gold = parse_json(out), json.loads(ref)
    if not isinstance(pred, dict):
        return "invalid JSON"
    if task == "tool_call":
        if pred.get("tool") != gold["tool"]:
            return f"wrong tool ({pred.get('tool')} vs {gold['tool']})"
        args = pred.get("arguments") or {}
        bad = [f"{k}: {args.get(k)!r} vs {v!r}" for k, v in gold["arguments"].items()
               if norm_json(args.get(k)) != norm_json(v)]
        extra = set(args) - set(gold["arguments"])
        return "wrong argument " + "; ".join(bad) + (f" (extra keys {sorted(extra)})" if extra else "")
    bad = [f"{k}: {pred.get(k)!r} vs {v!r}" for k, v in gold.items() if norm_json(pred.get(k)) != norm_json(v)]
    extra = set(pred) - set(gold)
    return "wrong field " + "; ".join(bad) + (f" (extra keys {sorted(extra)})" if extra else "")


def bootstrap_ci(values, n=10_000, seed=SEED):
    rng = random.Random(seed)
    k = len(values)
    stats = sorted(sum(values[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return stats[int(0.025 * n)], stats[int(0.975 * n) - 1]


def mcnemar_exact(a, b):
    """Two-sided exact McNemar test. a, b: lists of 0/1 for the same items."""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    tail = sum(comb(n, i) for i in range(0, min(only_a, only_b) + 1)) / 2 ** n
    return only_a, only_b, min(1.0, 2 * tail)


def keep_annotations(path, cols):
    """Hand-written columns already in a CSV, keyed by id, so re-running eval.py never erases them."""
    if not Path(path).exists():
        return {}
    return {r["id"]: {c: r.get(c, "") for c in cols} for r in csv.DictReader(open(path))}


def pct(x):
    return f"{100 * x:.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default=str(ROOT / "predictions.jsonl"))
    ap.add_argument("--test", default=str(ROOT / "data" / "test.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "reports"))
    a = ap.parse_args()

    test = {r["id"]: r for r in map(json.loads, open(a.test))}
    preds = {p["id"]: p for p in map(json.loads, open(a.predictions))}
    missing = set(test) - set(preds)
    assert not missing, f"{len(missing)} test ids missing from predictions, e.g. {sorted(missing)[:3]}"
    ids = sorted(test)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    correct = {m: {i: int(is_correct(test[i]["task"], preds[i][m], test[i]["reference"])) for i in ids}
               for m in MODELS}
    valid = {m: {i: int(format_ok(test[i]["task"], preds[i][m])) for i in ids} for m in MODELS}
    by_task = collections.defaultdict(list)
    for i in ids:
        by_task[test[i]["task"]].append(i)

    lines = ["# Results: base vs fine-tuned (test.jsonl, 200 items)", "",
             "Exact match per task. 95% CI = bootstrap over test items; "
             "p = exact McNemar test on paired outcomes (base-only correct vs fine-tuned-only correct).", "",
             "| Task | n | Base | Fine-tuned | Difference | 95% CI of difference | Base-only / FT-only correct | McNemar p |",
             "|---|---:|---:|---:|---:|---|---|---:|"]
    for t in TASKS + ["overall"]:
        sel = ids if t == "overall" else by_task[t]
        b = [correct["base"][i] for i in sel]
        f = [correct["finetuned"][i] for i in sel]
        diff = [y - x for x, y in zip(b, f)]
        lo, hi = bootstrap_ci(diff)
        oa, ob, p = mcnemar_exact(b, f)
        name = f"**{t}**" if t == "overall" else t
        lines.append(f"| {name} | {len(sel)} | {pct(sum(b)/len(sel))} | {pct(sum(f)/len(sel))} | "
                     f"{100*(sum(f)-sum(b))/len(sel):+.1f} pts | [{100*lo:+.1f}, {100*hi:+.1f}] | {oa} / {ob} | {p:.2g} |")

    lines += ["", "95% bootstrap CI of each model's overall accuracy: " + ", ".join(
        f"{m} {pct(sum(correct[m].values())/len(ids))} "
        f"[{pct(bootstrap_ci(list(correct[m].values()))[0])}, {pct(bootstrap_ci(list(correct[m].values()))[1])}]"
        for m in MODELS), "",
        "## Format validity and partial credit", "",
        "| Task | Check | Base | Fine-tuned |", "|---|---|---:|---:|"]
    check_name = {"intent": "output is one of the 8 labels", "math": "has an 'Answer: <number>' line",
                  "extraction": "valid JSON object", "tool_call": "valid JSON object"}
    for t in TASKS:
        sel = by_task[t]
        lines.append(f"| {t} | {check_name[t]} | {pct(sum(valid['base'][i] for i in sel)/len(sel))} | "
                     f"{pct(sum(valid['finetuned'][i] for i in sel)/len(sel))} |")
    sel = by_task["math"]
    lm = {m: sum(lenient_math(preds[i][m], test[i]["reference"]) for i in sel) / len(sel) for m in MODELS}
    lines.append(f"| math | lenient: final number correct, format ignored | {pct(lm['base'])} | {pct(lm['finetuned'])} |")
    sel = by_task["intent"]
    li = {m: sum(lenient_intent(preds[i][m], test[i]["reference"]) for i in sel) / len(sel) for m in MODELS}
    lines.append(f"| intent | lenient: correct label is the only label mentioned | {pct(li['base'])} | {pct(li['finetuned'])} |")
    for t in ("extraction", "tool_call"):
        sel = by_task[t]
        fs = {m: sum(field_score(t, preds[i][m], test[i]["reference"]) for i in sel) / len(sel) for m in MODELS}
        lines.append(f"| {t} | field-level accuracy | {pct(fs['base'])} | {pct(fs['finetuned'])} |")

    # error types
    lines += ["", "## Fine-tuned errors by type", ""]
    errs = [(i, error_type(test[i]["task"], preds[i]["finetuned"], test[i]["reference"]))
            for i in ids if not correct["finetuned"][i]]
    kinds = collections.Counter((test[i]["task"], e.split(" (")[0] if e.startswith("no ") else e.split(" (")[0].split(":")[0])
                                for i, e in errs)
    lines += ["| Task | Error type | Count |", "|---|---|---:|"]
    lines += [f"| {t} | {k} | {v} |" for (t, k), v in sorted(kinds.items())] or ["| - | none | 0 |"]
    (out_dir / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    err_cols = ["cause (data/model/training)", "explanation"]
    kept = keep_annotations(out_dir / "finetuned_errors.csv", err_cols)
    with open(out_dir / "finetuned_errors.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "task", "auto_error_type", "reference", "finetuned_output", "base_correct"] + err_cols)
        for i, e in errs:
            w.writerow([i, test[i]["task"], e, test[i]["reference"], preds[i]["finetuned"],
                        correct["base"][i]] + [kept.get(i, {}).get(c, "") for c in err_cols])

    # 30 items for the manual check: stratified, 8/7/8/7 across tasks, fixed seed
    rng = random.Random(SEED)
    sample = []
    for t, k in zip(TASKS, (8, 7, 8, 7)):
        sample += rng.sample(by_task[t], k)
    man_cols = ["manual_base", "manual_finetuned", "agrees_with_metric", "note"]
    kept = keep_annotations(out_dir / "manual_review.csv", man_cols)
    with open(out_dir / "manual_review.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "task", "message", "reference", "base_output", "base_auto", "finetuned_output",
                    "finetuned_auto"] + man_cols)
        for i in sample:
            w.writerow([i, test[i]["task"], test[i]["instruction"].split("\n\n", 1)[1], test[i]["reference"],
                        preds[i]["base"], correct["base"][i], preds[i]["finetuned"], correct["finetuned"][i]]
                       + [kept.get(i, {}).get(c, "") for c in man_cols])
    print(f"\nwrote {out_dir/'results.md'}, {out_dir/'finetuned_errors.csv'} ({len(errs)} errors), "
          f"{out_dir/'manual_review.csv'} (30 items)")


if __name__ == "__main__":
    main()
