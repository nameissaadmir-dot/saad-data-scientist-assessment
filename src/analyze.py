"""Data-quality analysis of raw_train.jsonl.

Reproduces every count used in the working plan:
  1. profiles the data,
  2. validates the rule-based checker (gold.py),
  3. classifies every training row into one problem category,
  4. counts personal data, duplicates and test overlap,
  5. dry-runs the ordered cleaning pipeline and prints how many rows each step affects.

Usage:  python src/analyze.py [data_dir]
Nothing is written to disk; this script only reads and reports.
"""
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from gold import norm_json, solve, is_correct  # noqa: E402
from quality import EMAIL, NAME, PHONE, classify, has_pii, norm_text  # noqa: E402

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent.parent / "data"
train = [json.loads(l) for l in open(DATA / "raw_train.jsonl")]
test = [json.loads(l) for l in open(DATA / "test.jsonl")]



def header(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def message(r):
    return r["instruction"].split("\n\n", 1)[1]


# ---------------------------------------------------------------- 1. profile
header("1. Profile")
print("train rows:", len(train), dict(collections.Counter(r["task"] for r in train)))
print("test rows: ", len(test), dict(collections.Counter(r["task"] for r in test)))
print("field sets:", dict(collections.Counter(tuple(sorted(r)) for r in train)))
print("duplicate ids:", len(train) - len({r["id"] for r in train}))
print("distinct instruction headers per task:",
      dict(collections.Counter(r["task"] for r in
                               {(r["task"], r["instruction"].split("\n\n")[0]): r for r in train}.values())))

# ---------------------------------------------------------------- 2. checker validity
header("2. Rule-based checker (gold.py)")
unsolved = [r["id"] for r in train if solve(r["task"], r["instruction"]) is None]
print("train rows the checker cannot solve:", len(unsolved), unsolved)

agree = collections.Counter()
for r in test:
    g = solve(r["task"], r["instruction"])
    if g is None:
        continue
    as_text = f"Answer: {g}" if r["task"] == "math" else (g if isinstance(g, str) else json.dumps(g))
    agree[r["task"]] += is_correct(r["task"], as_text, r["reference"])
print("agreement with test references (report only, never used to tune):",
      dict(agree), f"= {sum(agree.values())}/{len(test)}")


# ---------------------------------------------------------------- 3. classify rows
def wrong_value_subtype(r):
    obj, gold = json.loads(r["response"]), solve(r["task"], r["instruction"])
    if r["task"] == "tool_call":
        if obj["tool"] != gold["tool"]:
            return "tool_call: wrong tool"
        if obj["tool"] == "convert_currency" and obj["arguments"].get("from") == gold["arguments"]["to"]:
            return "tool_call: from/to currency swapped"
        if obj["tool"] == "book_meeting" and obj["arguments"].get("time") != gold["arguments"]["time"]:
            return "tool_call: 12h/24h time error"
        return "tool_call: other"
    for k in gold:
        if norm_json(obj.get(k)) != norm_json(gold[k]):
            if k == "delivery_date":
                a, b = obj[k], gold[k]
                if a[5:7] == b[8:10] and a[8:10] == b[5:7]:
                    return "extraction: day/month swapped"
                if a[:8] == b[:8]:
                    return "extraction: date off by one day"
                return "extraction: other date error"
            return f"extraction: wrong {k}"
    return "extraction: other"


header("3. Problem category per row")
category = {r["id"]: classify(r) for r in train}
by_cat = collections.defaultdict(collections.Counter)
for r in train:
    by_cat[category[r["id"]]][r["task"]] += 1
for c, counts in sorted(by_cat.items(), key=lambda x: -sum(x[1].values())):
    print(f"{c:18s} {sum(counts.values()):5d}  {dict(counts)}")

print("\nwrong_value subtypes:")
sub = collections.Counter(wrong_value_subtype(r) for r in train if category[r["id"]] == "wrong_value")
for k, v in sub.most_common():
    print(f"  {k:40s} {v}")

print("\nexamples per category:")
for c in by_cat:
    if c == "ok":
        continue
    r = next(r for r in train if category[r["id"]] == c)
    print(f"  [{c}] {r['id']}: {message(r)[:80]!r}\n      -> {r['response'][:90]!r}")

# ---------------------------------------------------------------- 4. PII, duplicates, overlap
header("4. Personal data, duplicates, test overlap")
print("rows with personal data:", sum(has_pii(r["instruction"]) for r in train),
      "| email:", sum(bool(EMAIL.search(r["instruction"])) for r in train),
      "| phone:", sum(bool(PHONE.search(r["instruction"])) for r in train),
      "| name:", sum(bool(NAME.search(r["instruction"])) for r in train),
      "| in test:", sum(has_pii(r["instruction"]) for r in test))

def light(s):
    """Lowercase and collapse whitespace only."""
    return re.sub(r"\s+", " ", s.lower()).strip()


def count_dups(keyfn):
    seen, n = set(), 0
    for r in train:
        k = keyfn(r)
        n += k in seen
        seen.add(k)
    return n


print("duplicates in train (instruction and response):")
print("  byte-identical:                  ", count_dups(lambda r: (r["instruction"], r["response"])))
print("  after lowercase + whitespace:    ", count_dups(lambda r: (light(r["instruction"]), light(r["response"]))))
print("  after full normalisation (task): ", count_dups(lambda r: (r["task"], norm_text(r["instruction"]))))

test_raw = {r["instruction"] for r in test}
test_light = {light(r["instruction"]) for r in test}
test_norm = {(r["task"], norm_text(r["instruction"])) for r in test}
print("train rows overlapping test.jsonl:")
print("  byte-identical instruction:      ", sum(r["instruction"] in test_raw for r in train))
print("  after lowercase + whitespace:    ", sum(light(r["instruction"]) in test_light for r in train))
print("  after full normalisation:        ",
      sum((r["task"], norm_text(r["instruction"])) in test_norm for r in train))

# ---------------------------------------------------------------- 5. pipeline dry run
header("5. Ordered cleaning pipeline (dry run)")
alive = {r["id"]: r for r in train}
steps = []


def remove(step, ids):
    ids = [i for i in ids if i in alive]
    tasks = collections.Counter(alive[i]["task"] for i in ids)
    for i in ids:
        del alive[i]
    steps.append((step, "removed", len(ids), dict(tasks)))


remove("1 overlap with test", [i for i, r in alive.items() if (r["task"], norm_text(r["instruction"])) in test_norm])
remove("2 empty response", [i for i in alive if category[i] == "empty"])
remove("3 refusal", [i for i in alive if category[i] == "refusal"])
remove("4 truncated output", [i for i in alive if category[i] == "truncated"])
remove("5 non-English math", [i for i in alive if category[i] == "foreign_math"])
for c in ("translated_label", "translated_keys"):
    steps.append((f"6 {c.replace('_', ' ')}", "fixed", sum(category[i] == c for i in alive), {}))
remove("7 wrong answer (checker)", [i for i in alive if category[i] in ("wrong_label", "wrong_value", "wrong_math")])
first_seen, dups = set(), []
for i, r in alive.items():
    key = (r["task"], norm_text(r["instruction"]))
    (dups.append(i) if key in first_seen else first_seen.add(key))
remove("8 duplicate", dups)
steps.append(("9 personal data", "masked", sum(has_pii(r["instruction"]) for r in alive.values()), {}))

for step, action, n, tasks in steps:
    print(f"{step:30s} {action:8s} {n:5d}  {tasks if tasks else ''}")
print(f"\nrows left: {len(alive)}  {dict(collections.Counter(r['task'] for r in alive.values()))}")
