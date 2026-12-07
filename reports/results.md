# Results: base vs fine-tuned (test.jsonl, 200 items)

Exact match per task. 95% CI = bootstrap over test items; p = exact McNemar test on paired outcomes (base-only correct vs fine-tuned-only correct).

| Task | n | Base | Fine-tuned | Difference | 95% CI of difference | Base-only / FT-only correct | McNemar p |
|---|---:|---:|---:|---:|---|---|---:|
| intent | 50 | 78.0% | 100.0% | +22.0 pts | [+12.0, +34.0] | 0 / 11 | 0.00098 |
| extraction | 50 | 32.0% | 100.0% | +68.0 pts | [+56.0, +80.0] | 0 / 34 | 1.2e-10 |
| tool_call | 50 | 100.0% | 100.0% | +0.0 pts | [+0.0, +0.0] | 0 / 0 | 1 |
| math | 50 | 0.0% | 92.0% | +92.0 pts | [+84.0, +98.0] | 0 / 46 | 2.8e-14 |
| **overall** | 200 | 52.5% | 98.0% | +45.5 pts | [+38.5, +52.5] | 0 / 91 | 8.1e-28 |

95% bootstrap CI of each model's overall accuracy: base 52.5% [45.5%, 59.5%], finetuned 98.0% [96.0%, 99.5%]

## Format validity and partial credit

| Task | Check | Base | Fine-tuned |
|---|---|---:|---:|
| intent | output is one of the 8 labels | 98.0% | 100.0% |
| extraction | valid JSON object | 100.0% | 100.0% |
| tool_call | valid JSON object | 100.0% | 100.0% |
| math | has an 'Answer: <number>' line | 0.0% | 98.0% |
| math | lenient: final number correct, format ignored | 74.0% | 92.0% |
| intent | lenient: correct label is the only label mentioned | 78.0% | 100.0% |
| extraction | field-level accuracy | 83.0% | 100.0% |
| tool_call | field-level accuracy | 100.0% | 100.0% |

## Fine-tuned errors by type

| Task | Error type | Count |
|---|---|---:|
| math | no 'Answer:' line | 1 |
| math | wrong number | 3 |
