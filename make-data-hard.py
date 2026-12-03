"""Make a HARDER fake dataset, same format as make-data.py (data_hard/case_01.csv ... case_15.csv,
truth.json, system.json), so the same agents can run on it with DATA_DIR = "data_hard".

Same system: frontend -> checkout -> payment, frontend -> catalog, checkout -> db.
15 cases = 5 services x 3 reasons, so every component and every reason appears once.

What makes it harder than make-data.py:
1. Six hours of data (00:00-05:59, 360 minutes) instead of one: the fault starts between 01:00 and 05:00.
2. More noise (latency noise grows with the normal latency) and smaller faults:
       CPU fault      cpu +35, latency +40            (sudden)
       memory fault   memory rises slowly over 10 minutes to +25, latency to +30 (a memory leak: no single jump)
       network delay  latency +120                    (sudden)
3. Victims also show CPU: a service that calls a slow service retries, so its cpu goes up a little too.
   Propagation lag is 0, 1 or 2 minutes, so a victim can change in the SAME minute as the root cause.
4. A real but unrelated change: 30-60 minutes before the fault, a healthy service gets a lasting memory step
   (+15, "a new version was deployed"). It changes early and stays, but it does not slow anything down.
5. Noise traps: two 3-minute cpu spikes on healthy services, and a periodic job on db every 30 minutes
   (cpu +15 for 2 minutes).

Ground truth: the root service, the reason, and the minute the fault starts (for a memory leak: the minute
it starts rising).

Run:  python make-data-hard.py
"""

import json
import os
import random

import pandas as pd

CALLS = {"frontend": ["checkout", "catalog"], "checkout": ["payment", "db"],
         "payment": [], "catalog": [], "db": []}
CALLERS = {s: [c for c, callees in CALLS.items() if s in callees] for s in CALLS}

# normal cpu %, memory %, latency ms
NORMAL = {"frontend": (30, 45, 120), "checkout": (25, 50, 80), "payment": (20, 40, 40),
          "catalog": (15, 35, 30), "db": (35, 60, 15)}
# noise (std): cpu and memory about twice the easy dataset; latency noise is 7% of the normal level + 2 ms
def noise(service):
    return (3.5, 2.5, 0.07 * NORMAL[service][2] + 2)
MINUTES = 360
LEAK_MINUTES = 10


def hhmm(t):
    return f"{t // 60:02d}:{t % 60:02d}"


def make_case(root, reason, rng):
    start = rng.randint(60, 300)
    extra = {s: {"cpu": [0.0] * MINUTES, "memory": [0.0] * MINUTES, "latency": [0.0] * MINUTES} for s in CALLS}

    # 1. the fault on the root service
    for t in range(start, MINUTES):
        ramp = min(1.0, (t - start + 1) / LEAK_MINUTES)     # used by the memory leak
        if reason == "CPU fault":
            extra[root]["cpu"][t] += 35
            extra[root]["latency"][t] += 40
        elif reason == "memory fault":
            extra[root]["memory"][t] += 25 * ramp
            extra[root]["latency"][t] += 30 * ramp
        else:                                                # network delay
            extra[root]["latency"][t] += 120

    # 2. propagation: callers get slower 0-2 minutes later (1.3x), and retry, so their cpu rises a little
    todo = [root]
    while todo:
        s = todo.pop()
        for caller in CALLERS[s]:
            lag = rng.choice([0, 1, 2])
            for t in range(lag, MINUTES):
                added = 1.3 * extra[s]["latency"][t - lag]
                extra[caller]["latency"][t] += added
                extra[caller]["cpu"][t] += min(10.0, 0.06 * added)
            todo.append(caller)

    # 3. a real but unrelated change: a lasting memory step on a service that is not on the fault's path
    on_path, s = {root}, root
    while CALLERS.get(s):
        s = CALLERS[s][0]
        on_path.add(s)
    deploy = rng.choice([s for s in CALLS if s not in on_path] or [s for s in CALLS if s != root])
    deploy_at = start - rng.randint(30, 60)
    for t in range(deploy_at, MINUTES):
        extra[deploy]["memory"][t] += 15

    # 4. noise traps: two 3-minute cpu spikes on healthy services, and a periodic job on db
    for _ in range(2):
        s = rng.choice([x for x in CALLS if x != root])
        t0 = rng.randint(20, MINUTES - 10)
        for t in range(t0, t0 + 3):
            extra[s]["cpu"][t] += 25
    for t0 in range(10, MINUTES, 30):
        for t in (t0, t0 + 1):
            extra["db"]["cpu"][t] += 15

    # 5. normal level + noise + extra
    rows = []
    for t in range(MINUTES):
        for s in CALLS:
            values = [max(0.0, base + rng.gauss(0, sd) + extra[s][k][t])
                      for base, sd, k in zip(NORMAL[s], noise(s), ("cpu", "memory", "latency"))]
            rows.append({"time": hhmm(t), "service": s, "cpu": round(values[0], 1),
                         "memory": round(values[1], 1), "latency": round(values[2], 1)})
    truth = {"component": root, "reason": reason, "time": hhmm(start)}
    info = {"deploy_service": deploy, "deploy_time": hhmm(deploy_at)}
    return pd.DataFrame(rows), truth, info


def main(out="data_hard", seed=7):
    rng = random.Random(seed)                    # fixed seed: same data every time
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "system.json"), "w") as f:
        json.dump(CALLS, f, indent=2)
    pairs = [(s, r) for s in CALLS for r in ("CPU fault", "memory fault", "network delay")]
    rng.shuffle(pairs)
    truth, traps = {}, {}
    for i, (root, reason) in enumerate(pairs, 1):
        df, truth[f"case_{i:02d}"], traps[f"case_{i:02d}"] = make_case(root, reason, rng)
        df.to_csv(os.path.join(out, f"case_{i:02d}.csv"), index=False)
    with open(os.path.join(out, "truth.json"), "w") as f:
        json.dump(truth, f, indent=2)
    with open(os.path.join(out, "traps.json"), "w") as f:     # where the unrelated change is (for checking only)
        json.dump(traps, f, indent=2)
    print(f"wrote {len(truth)} cases to {out}/")


if __name__ == "__main__":
    main()