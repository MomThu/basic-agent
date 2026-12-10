# v3: v2 + fixed change-detection tool

v2 relied on the coder to find change points, and that was unreliable. v3 adds a tool that runs the same
algorithm every time:

**`detect_changes()`**: for every service and every KPI (cpu, memory, latency), it finds the split minute where
the mean before and the mean after differ most. It ignores the first and last 10 minutes. It returns the start
minute, both means and the change in %. A short spike barely moves the means, so spikes are filtered out
naturally.

The agent now starts with `detect_changes` for an overview. It uses `query_data` only to check specific services.
The prompt, the double-check step and the 20-step limit are the same as in v2.

## Tools
| Tool | What it returns |
|---|---|
| `list_components()` | services and who calls whom |
| `detect_changes()` | one row per service x KPI: start, avg before, avg after, change % |
| `query_data(question)` | the result table of the coder's pandas code |

## Data
`data_hard/` (see [v0/README.md](../v0/README.md)).

## Run
```bash
python3 v3/mini-agent-3.py > v3/result_v3.txt
python3 evaluate.py v0/result_hard_v0.txt v3/result_v3.txt
```
The loop in `__main__` runs `sorted(truth)[14:]`. Change the slice to choose which cases to run.
The step log is appended to `v3/log_hard_v3.txt`.

## Files
| File | Content |
|---|---|
| `mini-agent-3.py` | the agent (synthetic-data version, as on `main`) |
| `result_v3.txt`, `log_hard_v3.txt` | run on `data_hard` |

## Results (`data_hard`)
| component | reason | time ≤1 min | time ≤5 min | all 3 correct (≤1 min) |
|---|---|---|---|---|
| 15/15 | 15/15 | 10/15 | 15/15 | **10/15** |

This is the best version on the synthetic data. Component and reason are always correct. The remaining errors
are start times a few minutes off, mostly for memory leaks, which rise slowly and have no single jump. The
next step was to move to real data (v4).
