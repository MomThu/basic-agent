"""Compare the accuracy of two agents' result files against the ground truth.

Each result line looks like:   case_01 {answer dict} {truth dict}
Lines that are not results (e.g. a printed 429 error) are ignored.
Only cases that BOTH files answered without error are compared; the others are skipped.

Run:
    python evaluate.py                                   # v0/result_hard_v0.txt vs v2/result_v2.txt on data_hard
    python evaluate.py A.txt B.txt --truth data/truth.json --tol 5
"""

import argparse
import ast
import json
import re


def read_results(path):
    """Return {case_id: answer_dict} from a result file."""
    answers = {}
    with open(path) as f:
        for line in f:
            m = re.match(r"(case_\d+)\s+(\{.*?\})\s+\{.*\}\s*$", line.strip())
            if m:
                answers[m.group(1)] = ast.literal_eval(m.group(2))
    return answers


def minutes(hhmm):
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def score(answer, truth, tol):
    """Per-case scores (True/False) for every metric."""
    if not answer or "error" in answer:
        return dict(answered=False, component=False, reason=False, time=False,
                    time_tol=False, full=False, full_tol=False)
    comp = answer.get("component", "").strip().lower() == truth["component"].lower()
    reas = answer.get("reason", "").strip().lower() == truth["reason"].lower()
    try:
        diff = abs(minutes(answer.get("time", "")) - minutes(truth["time"]))
    except ValueError:
        diff = None
    t_exact = diff == 0
    t_tol = diff is not None and diff <= tol
    return dict(answered=True, component=comp, reason=reas, time=t_exact, time_tol=t_tol,
                full=comp and reas and t_exact, full_tol=comp and reas and t_tol)


def short(answer):
    if not answer:
        return "(missing)"
    if "error" in answer:
        return "(error)"
    return f"{answer.get('component')}/{answer.get('reason')}/{answer.get('time')}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a", nargs="?", default="v0/result_hard_v0.txt")
    p.add_argument("b", nargs="?", default="v2/result_v2.txt")
    p.add_argument("--truth", default="data_hard/truth.json")
    p.add_argument("--tol", type=int, default=5, help="time tolerance in minutes")
    args = p.parse_args()

    truth = json.load(open(args.truth))
    files = [args.a, args.b]
    results = {f: read_results(f) for f in files}
    scores = {f: {c: score(results[f].get(c), truth[c], args.tol) for c in truth} for f in files}

    # keep only the cases that BOTH files answered without error
    cases = [c for c in sorted(truth) if all(scores[f][c]["answered"] for f in files)]
    skipped = [c for c in sorted(truth) if c not in cases]
    if skipped:
        print(f"Skipped (missing or error in at least one file): {', '.join(skipped)}\n")

    # per-case table
    print(f"{'case':<8} {'truth':<32} {args.a:<36} {args.b:<36}")
    for c in cases:
        t = truth[c]
        row = f"{c:<8} {t['component'] + '/' + t['reason'] + '/' + t['time']:<32} "
        for f in files:
            s = scores[f][c]
            mark = "OK " if s["full"] else ("~  " if s["full_tol"] else "X  ")
            row += f"{mark + short(results[f].get(c)):<36} "
        print(row)
    print("OK = all exact, ~ = right component and reason, time within tolerance, X = wrong\n")

    # summary
    n = len(cases)
    metrics = [("component", "component accuracy"),
               ("reason", "reason accuracy"),
               ("time", "time exact"),
               ("time_tol", f"time within ±{args.tol} min"),
               ("full", "FULL (all 3 exact)"),
               ("full_tol", f"FULL (time ±{args.tol} min)")]
    print(f"{'metric':<26} " + " ".join(f"{f:>22}" for f in files))
    for key, label in metrics:
        cells = []
        for f in files:
            k = sum(scores[f][c][key] for c in cases)
            cells.append(f"{k:>2}/{n} ({k / n:6.1%})")
        print(f"{label:<26} " + " ".join(f"{x:>22}" for x in cells))


if __name__ == "__main__":
    main()
