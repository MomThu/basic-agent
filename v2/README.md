# v2: agent + coder LLM (`query_data`)

v0 gave the agent raw numbers. v2 replaces `get_metrics` with a second LLM that writes pandas code:

- **LLM 1 (agent)** plans and asks questions in plain English.
- **LLM 2 (coder)**, used by `query_data(question)`: writes pandas code for the question. The code runs on the
  case DataFrame `DF` and the agent gets the result table (at most 20 rows). If the code fails, the coder gets
  the error and one retry.

The system prompt also gives a diagnosis procedure:
1. Look at the call graph.
2. Check every service for changes.
3. Keep only large, lasting changes.
4. Pick the faulty service furthest down the call chain whose fault starts first. Map its KPI to the reason
   (cpu → CPU fault, memory → memory fault, latency only → network delay).

Before accepting a final answer, the loop asks the agent once to double-check. It gets at most 20 steps.

## Tools
| Tool | What it returns |
|---|---|
| `list_components()` | services and who calls whom |
| `query_data(question)` | the result table of the coder's pandas code |

## Data
`data_hard/` (see [v0/README.md](../v0/README.md)).

## Run
```bash
python3 v2/mini-agent-2.py > v2/result_v2.txt
```
The loop in `__main__` runs `sorted(truth)[13:]`. Change the slice to choose which cases to run.
The step log is appended to `v2/log_hard_v2.txt`.

Compare with v0:
```bash
python3 evaluate.py v0/result_hard_v0.txt v2/result_v2.txt
```

## Files
| File | Content |
|---|---|
| `mini-agent-2.py` | the agent |
| `result_v2.txt`, `log_hard_v2.txt` | run on `data_hard` |
| `log_v2.txt` | log of an earlier v2 test run |

## Results (`data_hard`)
| answered | component | reason | time ≤1 min | time ≤5 min | all 3 correct (≤1 min) |
|---|---|---|---|---|---|
| 11/13 | 8/11 | 9/11 | 3/11 | 5/11 | **3/11** |

Two cases hit the step limit without an answer. v2 did worse than v0. The agent depends on asking the coder
the right questions, and the coder's free-form analysis gives different change points from case to case. As a
result, the start time is often wrong. This led to v3, which adds a fixed detection algorithm.
