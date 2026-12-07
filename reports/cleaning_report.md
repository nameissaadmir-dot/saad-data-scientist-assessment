# Cleaning report

Input: 2000 rows. Output: 1540 rows (1385 train / 155 validation, seed 42).

| Step | Action | Rows | intent | extraction | tool_call | math |
|---|---|---:|---:|---:|---:|---:|
| 1 Overlap with test.jsonl | removed | 43 | 26 | 5 | 5 | 7 |
| 2 Empty response | removed | 15 | 4 | 4 | 4 | 3 |
| 3 Refusal | removed | 14 | 3 | 4 | 4 | 3 |
| 4 Truncated output | removed | 60 | 0 | 20 | 20 | 20 |
| 5 Math answered in another language | removed | 16 | 0 | 0 | 0 | 16 |
| 6a Translated intent label | fixed | 17 | 17 | 0 | 0 | 0 |
| 6b Translated JSON keys | fixed | 17 | 0 | 17 | 0 | 0 |
| 7 Wrong answer (rule-based checker) | removed | 79 | 19 | 20 | 20 | 20 |
| 8 Duplicate | removed | 233 | 96 | 46 | 46 | 45 |
| 9 Personal data | masked | 53 | 23 | 30 | 0 | 0 |

Total: 460 removed, 34 fixed, 53 masked (547 lines in removed_rows.csv).

| Task | Raw | Clean | Train | Val |
|---|---:|---:|---:|---:|
| intent | 508 | 360 | 324 | 36 |
| extraction | 525 | 426 | 383 | 43 |
| tool_call | 476 | 377 | 339 | 38 |
| math | 491 | 377 | 339 | 38 |
| **all** | 2000 | 1540 | 1385 | 155 |

Intent label balance after cleaning: billing_issue 50, cancel_order 44, change_address 44, order_status 39, product_question 45, refund_request 50, speak_to_agent 43, technical_issue 45
