# The system: which services exist, and who calls whom? (Draw it as arrows, e.g. frontend -> checkout.)
# Normal behaviour: what are the normal CPU, memory and latency levels per service? Add a little random noise, because real data is never flat.
# Faults: for each reason (high CPU, high memory, network delay), what changes in the data? Which metric goes up, and on which service?
# Propagation: when a service is slow, what happens to its callers, and how many minutes later?
# Traps: what will make the agent’s job hard? At least two. (Hint: one is about symptoms, one is about noise.)
# Ground truth: for each case, what exactly do you store as the answer? It must use the same format as your output in question 3.
# How many cases, and how do you make sure every component and every reason appears?

import json
import os
import re
import sys

import pandas as pd
import numpy as np

import glob
import importlib.util
import inspect
import time
from datetime import datetime

from openai import OpenAI, RateLimitError, InternalServerError

from dotenv import load_dotenv
load_dotenv()

# 1. model (Gemini, OpenAI-compatible endpoint)
client = OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                api_key=os.environ["GEMINI_API_KEY"])
MODEL = "gemini-3.5-flash-lite"         # LLM 1: the agent
CODER_MODEL = "gemini-3.5-flash-lite"   # LLM 2: writes pandas code for query_data

LOG_FILE = None   # log_<dataset>.txt, opened at the first log() call

def log(text):
    global LOG_FILE
    if LOG_FILE is None:
        LOG_FILE = open(f"log_{DATASET.lower()}.txt", "a")
    LOG_FILE.write(text + "\n")
    LOG_FILE.flush()

def chat(model, messages):
    """Call the model and return the reply text ("" if the model returns None).
    429 per minute or 503 (server overloaded): wait and retry; 429 per day: stop."""
    for attempt in range(6):
        try:
            return client.chat.completions.create(
                model=model, messages=messages, temperature=0).choices[0].message.content or ""
        except RateLimitError as e:
            # 429: print the details (quotaId says PerMinute or PerDay, retryDelay says how long to wait)
            log(f"RATE LIMIT (429): {json.dumps(e.body)}")
            if "PerDay" in json.dumps(e.body) or attempt == 5:
                print(json.dumps(e.body, indent=2), file=sys.stderr)
                raise
            time.sleep(20)
        except InternalServerError as e:
            log(f"SERVER ERROR: {e}")
            if attempt == 5:
                raise
            time.sleep(15 * (attempt + 1))

# 2. Dataset: everything dataset-specific is read here, so the same agent runs on any OpenRCA dataset
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "data/Telecom"     # data/Telecom, data/Bank, data/Market
DATASET = os.path.basename(os.path.normpath(DATA_DIR))
OPENRCA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "OpenRCA")
TZ = "Asia/Shanghai"          # OpenRCA: all systems use UTC+8
BASELINE_MIN = 30             # minutes loaded before the failure window, as the normal baseline

def bullets(text, header):
    """The '- item' lines under a '## <header>' section of a markdown text."""
    m = re.search(rf"##[^\n]*{header}[^\n]*\n(.*?)(?=\n## |\Z)", text, re.S)
    return [l.strip()[2:].strip() for l in m.group(1).splitlines() if l.strip().startswith("- ")] if m else []

def load_dataset_info():
    """Candidate reasons/components and the system description, from OpenRCA's official prompt of this
    dataset (OpenRCA/rca/baseline/rca_agent/prompt/basic_prompt_<DATASET>.py). If it is missing, the
    candidates are the reasons and components that appear in record.csv."""
    path = os.path.join(OPENRCA_DIR, "rca", "baseline", "rca_agent", "prompt", f"basic_prompt_{DATASET}.py")
    if os.path.exists(path):
        spec = importlib.util.spec_from_file_location("basic_prompt", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        m = re.search(r"## CLARIFICATION OF TELEMETRY DATA:\s*(.*)", mod.schema, re.S)
        about = m.group(1).strip() if m else ""
        return bullets(mod.cand, "REASONS"), bullets(mod.cand, "COMPONENTS"), about
    rec = pd.read_csv(os.path.join(DATA_DIR, "record.csv"))
    return sorted(rec["reason"].dropna().unique()), sorted(rec["component"].dropna().unique()), ""

REASONS, COMPONENTS, ABOUT = load_dataset_info()

# 3. Tools: plain Python functions that read the data of the current query
DF = None     # metrics of the current query, set by load_case()
DATE = None   # day of the current query, "YYYY-MM-DD"
WINDOW_START = None   # first minute of the failure window, "HH:MM"

WINDOW = None        # (first, last) minute of the day of the failure window, e.g. (90, 120)
DAY = None           # the whole day of metrics, long format (the baseline of every KPI); time = minute of the day
_DAY_CACHE = {}

# Column roles. The only place with column names: hints to recognise the role of a column in a raw file.
# A column that matches no hint is recognised by its data (epoch numbers = time, first text column = entity).
ROLE_HINTS = {
    "time":     ("timestamp", "startTime", "time"),
    "entity":   ("cmdb_id", "serviceName", "service", "tc", "pod", "node", "instance"),
    "kpi":      ("kpi_name", "name", "kpi", "metric"),
    "value":    ("value",),
    # traces
    "span":     ("span_id", "id"),
    "parent":   ("parent_id", "parent_span", "pid"),
    "duration": ("duration", "elapsedTime"),
    "callee":   ("dsName",),
}
COLS = {}   # role -> column name used inside the agent, taken from the data itself (e.g. Telecom: entity = cmdb_id)

def is_epoch(s):
    """Numbers that look like Unix timestamps in seconds or milliseconds."""
    v = pd.to_numeric(s, errors="coerce").dropna()
    return len(v) > 0 and v.between(1e9, 1e10).all() or len(v) > 0 and v.between(1e12, 1e13).all()

def detect_roles(df, roles=("time", "entity", "kpi", "value")):
    """role -> column of this raw table (None if absent): first by name hints, then by the data."""
    text = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    found = {r: next((c for c in ROLE_HINTS[r] if c in df.columns), None) for r in roles}
    if "time" in roles and found["time"] is None:
        found["time"] = next((c for c in df.columns if is_epoch(df[c].head(100))), None)
    if "entity" in roles and found["entity"] is None:
        found["entity"] = next((c for c in text if c != found.get("kpi")), None)
    return found

def to_minute(t):
    """Timestamps in s or ms -> minute of the day in the system's time zone."""
    t = pd.to_numeric(t, errors="coerce")
    unit = "ms" if t.dropna().iloc[0] > 1e11 else "s"
    t = pd.to_datetime(t, unit=unit, utc=True).dt.tz_convert(TZ)
    return t.dt.hour * 60 + t.dt.minute

def hhmm(minute):
    return f"{int(minute) // 60:02d}:{int(minute) % 60:02d}"

def to_long(d, roles):
    """One raw metric table -> long format with the agent's column names COLS (time = minute of the day).
    Two layouts exist: long (entity + kpi + value columns) and wide (one entity column and one column per KPI,
    e.g. metric_app.csv / metric_service.csv). Timestamps are in s or ms."""
    T, E, K, V = COLS["time"], COLS["entity"], COLS["kpi"], COLS["value"]
    minute = to_minute(d[roles["time"]])
    if roles["kpi"] and roles["value"]:                                     # long layout
        out = d[[roles["entity"], roles["kpi"], roles["value"]]].set_axis([E, K, V], axis=1)
    else:                                                                    # wide layout
        kpis = [c for c in d.columns if c not in (roles["time"], roles["entity"]) and pd.api.types.is_numeric_dtype(d[c])]
        out = (d[[roles["entity"]] + kpis].rename(columns={roles["entity"]: E})
                .melt(id_vars=[E], value_vars=kpis, var_name=K, value_name=V))
        minute = pd.concat([minute] * len(kpis), ignore_index=True)
    return out.reset_index(drop=True).assign(**{T: minute.to_numpy()})[[T, E, K, V]]

def load_day(date):
    """All metric files of one day, long format, one value per (minute, entity, kpi). Cached: queries of the same
    day reuse it. Every metric file of that day is read (Market has several telemetry folders: cloudbed-1/2).
    The agent's column names (COLS) are the names used by the data: those of the first long-layout file."""
    if date not in _DAY_CACHE:
        files = glob.glob(os.path.join(DATA_DIR, "**", "telemetry", date.replace("-", "_"), "metric", "*.csv"),
                          recursive=True)
        raw = [pd.read_csv(f) for f in files]
        roles = [detect_roles(d) for d in raw]
        if not COLS:
            ref = next((r for r in roles if r["kpi"] and r["value"]), roles[0])
            COLS.update({r: ref[r] or r for r in ("time", "entity", "kpi", "value")})
        d = pd.concat([to_long(x, r) for x, r in zip(raw, roles)], ignore_index=True)
        d[COLS["value"]] = pd.to_numeric(d[COLS["value"]], errors="coerce")
        keys = [COLS["time"], COLS["entity"], COLS["kpi"]]
        _DAY_CACHE.clear()                                            # keep one day in memory
        _DAY_CACHE[date] = d.dropna(subset=[COLS["value"]]).groupby(keys, as_index=False)[COLS["value"]].mean()
    return _DAY_CACHE[date]

# load the day of the query (DAY, the baseline) and the query window (+30 minutes before it) into DF,
# long format with the data's own column names; in DF the time column holds "HH:MM" (UTC+8)
def load_case(instruction):
    global DF, DAY, DATE, WINDOW_START, WINDOW
    m = re.search(r"(\w+ \d+, \d{4}).*?(\d\d:\d\d) (?:to|and) (\d\d:\d\d)", instruction)
    DATE = datetime.strptime(m.group(1), "%B %d, %Y").strftime("%Y-%m-%d")
    WINDOW_START = m.group(2)
    WINDOW = tuple(int(x[:2]) * 60 + int(x[3:]) for x in (m.group(2), m.group(3)))
    DAY = load_day(DATE)
    T = COLS["time"]
    d = DAY[(DAY[T] >= WINDOW[0] - BASELINE_MIN) & (DAY[T] <= WINDOW[1])]
    DF = d.assign(**{T: d[T].map(hhmm)}).reset_index(drop=True)

def is_candidate(entity):
    """An entity of the data that is (or contains) a candidate component, e.g. 'node-1.adservice-0'."""
    return any(c in entity for c in COMPONENTS)

def list_components():
    """The full list of candidate root cause components, the other monitored entities
    (never the root cause) and the time range of the loaded data."""
    T, E, K = COLS["time"], COLS["entity"], COLS["kpi"]
    others = sorted(s for s in DF[E].unique() if not is_candidate(s))
    return (f"Candidate root cause components: {', '.join(COMPONENTS)}.\n"
            f"Other monitored entities (never the root cause): {', '.join(others[:40]) or 'none'}"
            f"{' ...' if len(others) > 40 else ''}.\n"
            f"Data loaded: {DF[T].min()} to {DF[T].max()} on {DATE} (the failure window starts at "
            f"{WINDOW_START}; earlier minutes are the normal baseline); "
            f"{DF[E].nunique()} entities, {DF[K].nunique()} KPIs.")


# The coder prompt has no column names written by hand: the schema and the column rules come from DF itself.
CODER_SYSTEM = """You write Python (pandas) code to answer a question about monitoring data.
A DataFrame named DF is already loaded ({n_rows} rows). Its columns, found in the data:
{schema}
First rows of DF:
{head}
pandas is imported as pd and numpy as np.
Rules:
- Put the answer in a variable named result (a number, string, Series or small DataFrame of at most 20 rows).
- Use only the columns listed above, with exactly these names.
{column_rules}
- Find when a change starts from the data, separately for each series; never split the period at a fixed time.
- Do not print, plot, read or write files.
- Never return the raw rows. Return a summary of at most 20 rows.
Reply with only one Python code block."""


def shorten(names, n=300):
    """Comma-separated sorted names, at most n of them (some datasets have thousands of KPIs)."""
    names = sorted(map(str, names))
    return ", ".join(names[:n]) + (f" ... ({len(names)} in total)" if len(names) > n else "")


def time_column(df):
    """The column that holds times: string values like HH:MM or HH:MM:SS, or a datetime dtype."""
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            return c
        if not pd.api.types.is_numeric_dtype(df[c]) and df[c].astype(str).head(50).str.fullmatch(r"\d\d:\d\d(:\d\d)?").all():
            return c
    return None


def describe_columns(df):
    """One line per column: name, type, number of distinct values, and its range or its values."""
    lines, tcol = [], time_column(df)
    for c in df.columns:
        s = df[c]
        if c == tcol:
            lines.append(f'- "{c}": time, {s.nunique()} distinct values from {s.min()} to {s.max()}')
        elif pd.api.types.is_numeric_dtype(s):
            lines.append(f'- "{c}": number, from {s.min():.4g} to {s.max():.4g}')
        else:
            lines.append(f'- "{c}": text, {s.nunique()} distinct values: {shorten(s.dropna().unique())}')
    return "\n".join(lines)


def column_rules(df):
    """Rules that depend on the columns: which one is the time, and which text columns identify one series."""
    tcol = time_column(df)
    keys = [c for c in df.columns if c != tcol and not pd.api.types.is_numeric_dtype(df[c])]
    rules = []
    if tcol:
        rules.append(f'- For times, use the values of the "{tcol}" column, never the row index.')
    if keys:
        keys_txt = " AND ".join(f'"{k}"' for k in keys)
        rules.append(f"- One series = one combination of {keys_txt}; rows of different series are mixed. "
                     f"Always filter or group by {keys_txt} first before diff, shift, mean or comparing over time.")
    return "\n".join(rules)


def query_data(question):
    """Ask any question about the loaded data in plain English; a helper writes and runs pandas code
    and returns the result table. Ask one clear question at a time."""
    # LLM 2 writes the code, it runs on DF, the agent only sees the result table
    system = (CODER_SYSTEM.replace("{n_rows}", str(len(DF))).replace("{schema}", describe_columns(DF))
                           .replace("{head}", DF.head(5).to_string(index=False))
                           .replace("{column_rules}", column_rules(DF)))
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    error = ""
    for attempt in range(2):                              # one retry if the code fails
        reply = chat(CODER_MODEL, messages)
        m = re.search(r"```(?:python)?\n(.*?)```", reply, re.S)
        code = m.group(1) if m else reply
        log(f"    [coder] code:\n{code.strip()}")
        try:
            env = {"DF": DF.copy(), "pd": pd, "np": np}
            exec(code, env)                               # run the code
            result = env["result"]
            if hasattr(result, "__len__") and not isinstance(result, str) and len(result) > 20:
                raise ValueError(f"result has {len(result)} rows; return a summary with at most 20 rows")    
            text = result.to_string() if hasattr(result, "to_string") else str(result)
            return f"Result of the code for '{question}':\n{text[:2000]}"
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            log(f"    [coder] error: {error}")
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": f"The code failed with: {error}\n"
                          f"The columns of DF are exactly {list(DF.columns)}. Fix the code and reply with the code only."}]
    return f"The helper could not answer (code error: {error}). Ask in a simpler way."

# ---- anomaly detection: parameter-free, the same algorithm for every dataset ----
SCALES = (1, 2, 4, 8)      # anomaly lengths tried, in samples (a doubling grid, not tuned)

def kpi_anomaly(minutes, values, window):
    """How unusual the failure window is for ONE KPI series, compared with the same series on the rest of the day.
    For each length k (samples) and direction (up / down): the most extreme level the series holds for k samples
    in a row inside the window, and the empirical p-value = share of history windows OF THE SAME LENGTH whose
    most extreme level is at least as extreme (comparing a window's maximum with single history points would
    make every window look rare). The best (k, direction) is kept, Bonferroni-corrected for the 2 x len(SCALES) tries.
    Start = first point of the fault: walk back while the value is past half-way between normal and that level."""
    win = (minutes >= window[0]) & (minutes < window[1])
    hist_v = values[~win]
    if win.sum() == 0 or len(hist_v) < 2 * max(SCALES):
        return None
    med = np.median(hist_v)
    mad = np.median(np.abs(hist_v - med)) * 1.4826 or np.std(hist_v)
    best = None
    for k in SCALES:
        if k > win.sum():
            break
        sw = np.lib.stride_tricks.sliding_window_view(values, k)
        inside = np.lib.stride_tricks.sliding_window_view(win, k).all(axis=1)
        outside = ~np.lib.stride_tricks.sliding_window_view(win, k).any(axis=1)
        if not inside.any() or not outside.any():
            continue
        L = int(inside.sum())                                  # window length, in level positions
        if outside.sum() < L + 1:
            continue
        for direction, level in (("up", sw.min(axis=1)), ("down", sw.max(axis=1))):
            obs = level[inside].max() if direction == "up" else level[inside].min()
            # history windows of length L that lie fully outside the failure window, and their extreme level
            blocks = np.lib.stride_tricks.sliding_window_view(level, L)
            clean = np.lib.stride_tricks.sliding_window_view(outside, L).all(axis=1)
            if not clean.any():
                continue
            hist = blocks[clean].max(axis=1) if direction == "up" else blocks[clean].min(axis=1)
            n_extreme = (hist >= obs).sum() if direction == "up" else (hist <= obs).sum()
            p = (1 + n_extreme) / (1 + len(hist))
            if best is None or p < best["p"]:
                pos = np.where(inside & (level == obs))[0][0]
                best = {"p": p, "k": k, "direction": direction, "pos": pos, "level": obs}
    if best is None:
        return None
    half = med + 0.5 * (best["level"] - med)
    s = best["pos"]
    beyond = (lambda x: x >= half) if best["direction"] == "up" else (lambda x: x <= half)
    while s - 1 >= 0 and win[s - 1] and beyond(values[s - 1]):
        s -= 1
    z = (best["level"] - med) / mad if mad > 0 else (0.0 if best["level"] == med else 999.0)
    return {"p": min(1.0, best["p"] * 2 * len(SCALES)), "direction": best["direction"],
            "start": int(minutes[s]), "normal": med, "level": best["level"], "robust_z": float(np.clip(z, -999, 999))}

def entity_ranking(day, window):
    """Rank candidate entities. Each KPI gets an empirical p-value (kpi_anomaly); the KPIs of one entity are
    combined with the harmonic mean p-value (valid for dependent KPIs, and an entity with many KPIs gets no
    advantage). Returns (entities table, KPI table)."""
    T, E, K, V = COLS["time"], COLS["entity"], COLS["kpi"], COLS["value"]
    rows = []
    for (s, kpi), g in day[day[E].map(is_candidate)].groupby([E, K], sort=False):
        g = g.sort_values(T)
        a = kpi_anomaly(g[T].to_numpy(), g[V].to_numpy(float), window)
        if a:
            rows.append({"entity": s, "kpi": kpi, **a})
    kpis = pd.DataFrame(rows)
    ent = kpis.groupby("entity").agg(n_kpis=("p", "size"), p_entity=("p", lambda p: len(p) / (1 / p).sum()),
                                     max_abs_z=("robust_z", lambda z: z.abs().max())).reset_index()
    ent["level"] = ent["entity"].map(pattern)
    ent = ent.sort_values(["p_entity", "max_abs_z"], ascending=[True, False]).reset_index(drop=True)
    kpis = kpis.sort_values(["p", "robust_z"], ascending=[True, False], key=lambda c: c.abs() if c.name == "robust_z" else c)
    return ent, kpis

def detect_changes(top_per_level=3, max_levels=8):
    """A fixed, parameter-free algorithm (the same every time), use it first. Every KPI of every candidate entity
    in the failure window is compared with the same KPI on the rest of the day (up and down, short and long
    anomalies): p = how rare the window is (empirical p-value, smaller = more abnormal). The KPIs of an entity are
    combined into one p per entity, corrected for its number of KPIs. Entities are ranked WITHIN each level
    (entity group, e.g. all containers), because p-values of different levels are not directly comparable.
    For each level: stands_out = how much its top entity is more abnormal than the other entities of that level
    (in orders of magnitude of p), and its top entities with their top KPIs (direction, p, first minute of the
    fault, normal value -> abnormal level)."""
    ent, kpis = entity_ranking(DAY, WINDOW)
    ent = ent.assign(lp=-np.log10(ent["p_entity"]))
    levels = []
    for lvl, g in ent.groupby("level", sort=False):
        g = g.sort_values("lp", ascending=False)
        levels.append((g["lp"].iloc[0] - g["lp"].iloc[1:].median() if len(g) > 1 else 0.0, lvl, g))
    lines = []
    for stands_out, lvl, g in sorted(levels, key=lambda x: -x[0])[:max_levels]:
        lines.append(f"== level {lvl} ({len(g)} entities), stands_out = {stands_out:.2f} ==")
        for r in g.head(top_per_level).itertuples():
            ev = kpis[kpis["entity"] == r.entity].head(3)
            ev = "; ".join(f"{k.kpi} ({k.direction}, p={k.p:.3g}, start {hhmm(k.start)}, {k.normal:.3g} -> {k.level:.3g})"
                           for k in ev.itertuples())
            lines.append(f"  {r.entity}  p={r.p_entity:.3g}  {ev}")
    return "\n".join(lines)


# ---- traces: who calls whom during the failure window ----
TRACE_ROLES = ("time", "entity", "span", "parent", "duration", "callee")
_TRACE_CACHE = {}

def load_traces():
    """Spans of the failure window (+ baseline) from every trace file of the day, read in chunks (files are ~1 GB).
    Columns are found with detect_roles and renamed to their role (time = minute of the day)."""
    key = (DATE, WINDOW)
    if key not in _TRACE_CACHE:
        files = glob.glob(os.path.join(DATA_DIR, "**", "telemetry", DATE.replace("-", "_"), "trace", "*.csv"), recursive=True)
        parts = []
        for f in files:
            cols = detect_roles(pd.read_csv(f, nrows=100), TRACE_ROLES)
            for c in pd.read_csv(f, usecols=[c for c in cols.values() if c], dtype=str, chunksize=2_000_000):
                c = c.rename(columns={v: k for k, v in cols.items() if v})
                c["time"] = to_minute(c["time"])
                parts.append(c[(c["time"] >= WINDOW[0] - BASELINE_MIN) & (c["time"] < WINDOW[1])])
        _TRACE_CACHE.clear()
        _TRACE_CACHE[key] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return _TRACE_CACHE[key]

def call_graph(entities=""):
    """Who calls whom, from the traces of the failure window: edges caller -> callee with the number of calls and
    the average duration before and during the window. Give a comma-separated list of entities to keep only
    edges that touch them (e.g. "docker_001, docker_002"). Use it to find the most downstream faulty component
    when several components of the same level are faulty. Slow the first time (traces are large)."""
    t = load_traces()
    if t.empty:
        return "This dataset has no traces for this day."
    t = t.assign(duration=pd.to_numeric(t["duration"], errors="coerce"))
    edge = ["time", "duration"]
    # a span's entity is called by the entity of its parent span
    parent = t[["span", "entity"]].rename(columns={"span": "parent", "entity": "from"})
    e = t.merge(parent, on="parent", how="inner").rename(columns={"entity": "to"})[["from", "to"] + edge]
    if "callee" in t.columns:                                     # an explicit callee column (e.g. dsName: the database)
        ext = t.dropna(subset=["callee"]).rename(columns={"entity": "from", "callee": "to"})[["from", "to"] + edge]
        e = pd.concat([e, ext], ignore_index=True)
    e = e[e["from"] != e["to"]].dropna(subset=["to"])
    keep = [x.strip() for x in entities.split(",") if x.strip()]
    if keep:
        e = e[e["from"].isin(keep) | e["to"].isin(keep)]
    if e.empty:
        return "No calls found between these entities."
    e = e.rename(columns={"from": "caller", "to": "callee"})
    during = e["time"] >= WINDOW[0]
    out = e.groupby(["caller", "callee"]).agg(calls=("time", "size")).join(
        e[~during].groupby(["caller", "callee"])["duration"].mean().rename("avg_ms_before")).join(
        e[during].groupby(["caller", "callee"])["duration"].mean().rename("avg_ms_during"))
    return out.round(1).sort_values("calls", ascending=False).head(40).to_string()

TOOLS = {"list_components": list_components, "detect_changes": detect_changes, "call_graph": call_graph,
         "query_data": query_data}


# 4. Prompt = 4 layers. Only CORE is text written by hand; it never changes.
#    card    : the dataset (description, candidate reasons and components)      -> once per dataset
#    profile : what the loaded data contains (entity groups, KPIs, time range)  -> per query, from DF
#    task    : which answer fields this question asks for                       -> per query, from the question
CORE = """You are an SRE agent. You find the root cause of one failure in a monitored system,
using only the monitoring data. The data is a table of (time, entity, KPI, value): an entity is anything
that is monitored (a host, a container, a service, a database, ...), a KPI is one metric of it.

# The system
{card}

# The data loaded for this failure
{profile}

# Tools
{tools}

# How to diagnose
1. Start with the overview tools, then use the detailed tools only to check specific entities or KPIs.
2. Keep only real anomalies: a KPI that moves far from its own normal level (the same KPI on the rest of the
   day) and stays there for several minutes. Anomalies can go up or down (a drop of traffic or success rate
   can mean packet loss). A single-minute spike, or a KPI that is always noisy, is not evidence.
3. Find the root cause among the real anomalies:
   - Level first: if faulty components are found at different levels (e.g. hosts and containers), choose the
     level whose top entity clearly stands out from its peers AND whose abnormal KPI matches a possible reason.
     Many entities of a level being slightly abnormal together is usually a symptom, not the cause.
   - Then the component within that level: faults spread from a component to the components that call it,
     so the root cause is the most downstream FAULTY component of the call chain (use call_graph), and its
     fault starts first. It is not the component with the biggest symptom, and never a healthy component.
   - The reason is the possible reason whose meaning best matches the KPI of that fault.
   - The time is the first minute of that fault.
4. Answer only with names from the possible lists, written exactly as shown.

# Answer format
Reply with ONE JSON object each turn:
{"thought": "...", "action": "<tool name>", "args": {...}}
When you know the answer:
{"thought": "...", "action": "final_answer", "args": {task}}
{task_note}"""

MAX_LIST = 60     # longer lists are shown as groups, so the prompt stays short on large systems


def pattern(name):
    """Group key of an entity name: digits -> '#', e.g. os_001 -> os_#, node-1.adservice-0 -> node-#.adservice-#."""
    return re.sub(r"\d+", "#", name)


def compact(names, max_list=MAX_LIST):
    """All names if there are few; otherwise one line per name pattern: 'os_# (22): os_001 .. os_022'."""
    names = sorted(names)
    if len(names) <= max_list:
        return ", ".join(names)
    groups = {}
    for n in names:
        groups.setdefault(pattern(n), []).append(n)
    return "; ".join(f"{p} ({len(g)}): {g[0]} .. {g[-1]}" if len(g) > 2 else ", ".join(g) for p, g in groups.items())


def card():
    """Layer 2: the dataset, from load_dataset_info()."""
    return (f"Dataset: {DATASET}\n{ABOUT or ''}\n\n"
            f"Possible reasons: {'; '.join(REASONS)}\n"
            f"Possible components: {compact(COMPONENTS)}").strip()


def profile(df, kpis_per_group=12):
    """Layer 3: what the loaded data contains, as entity groups with their KPIs (bounded size)."""
    T, E, K = COLS["time"], COLS["entity"], COLS["kpi"]
    lines = [f"Time range: {df[T].min()} to {df[T].max()} on {DATE} "
             f"(the failure window starts at {WINDOW_START}; earlier minutes are the normal baseline). "
             f"{df[E].nunique()} entities, {df[K].nunique()} KPIs."]
    ents = df.groupby(E)[K].unique()
    groups = {}
    for e, k in ents.items():
        g = groups.setdefault(pattern(e), {"names": [], "kpis": set(), "cand": False})
        g["names"].append(e)
        g["kpis"].update(k)
        g["cand"] |= is_candidate(e)
    for p, g in sorted(groups.items(), key=lambda x: -len(x[1]["names"])):
        n, kp = sorted(g["names"]), sorted(g["kpis"])
        more = f" ... ({len(kp)} in total)" if len(kp) > kpis_per_group else ""
        lines.append(f"- {p} x{len(n)} ({n[0]} .. {n[-1]}){'' if g['cand'] else ' [never the root cause]'}: "
                     f"KPIs {', '.join(kp[:kpis_per_group])}{more}")
    return "\n".join(lines)


FIELDS = {"time": '"time": "HH:MM"', "component": '"component": "..."', "reason": '"reason": "..."'}


def asked_fields(question):
    """Layer 4: which answer fields the question asks for (OpenRCA tasks ask for 1, 2 or 3 of them)."""
    q = question.lower()
    asked = [f for f, hit in [("time", re.search(r"occurrence (date)?time|datetime|time (of|when|at which) the root cause", q)),
                              ("component", "component" in q), ("reason", "reason" in q)] if hit]
    return asked or list(FIELDS)


def tool_docs():
    """The Tools section, from the signature and docstring of each tool: change a tool, the prompt follows."""
    return "\n".join(f"- {name}{inspect.signature(fn)}: {' '.join(fn.__doc__.split())}" for name, fn in TOOLS.items())


def build_prompt(question):
    fields = asked_fields(question)
    task = "{" + ", ".join(FIELDS[f] for f in fields) + "}"
    note = (f"This question asks only for: {', '.join(fields)}." if len(fields) < 3 else "") + \
           (" component and reason must be written exactly as in the possible lists.")
    return (CORE.replace("{card}", card()).replace("{profile}", profile(DF)).replace("{tools}", tool_docs())
                .replace("{task}", task).replace("{task_note}", note.strip()))


def check_answer(args, fields):
    """Plain-code check of a final answer. Returns a list of problems (empty = valid)."""
    problems = []
    if "component" in fields and args.get("component") not in COMPONENTS:
        problems.append(f"component '{args.get('component')}' is not a possible component")
    if "reason" in fields and args.get("reason") not in REASONS:
        problems.append(f"reason '{args.get('reason')}' is not one of: {'; '.join(REASONS)}")
    if "time" in fields and not re.search(r"\d\d:\d\d", str(args.get("time", ""))):
        problems.append("time must be HH:MM")
    return problems


def run(question, max_steps=20):
    # 4. memory = the message list
    fields = asked_fields(question)
    messages = [{"role": "system", "content": build_prompt(question)},
                {"role": "user", "content": question}]
    
    # 5. loop with a step limit
    reviewed = False
    for step in range(max_steps):  
        # if last step, tell the model to reply with final_answer
        if step == max_steps - 1:
            messages.append({"role": "user", "content": "Last step: reply with final_answer now."})
        
        # call the model, get the reply, temperature=0 for highest probability output 
        reply = chat(MODEL, messages)
        # append the reply to the memory
        messages.append({"role": "assistant", "content": reply})
        # 6. log every step
        log(f"--- step {step}\n{reply}")                
        # 7. parse and check the reply: must be a JSON object with "action" and optional "args"
        try:
            start = reply.index("{")                                  # where the JSON begins
            act, _ = json.JSONDecoder().raw_decode(reply[start:])     # stops at the end of the first object
            # name is the tool name or "final_answer", args is a dict with the arguments for the tool
            name, args = act["action"], act.get("args", {})
        except Exception as e:
            note = f"Invalid format ({e}). Reply with ONE JSON object only."
            log(f"Note: {note}")                                    # show it in the log
            messages.append({"role": "user", "content": note})
            continue
        
        # 8. execute the action, name is either a tool or "final_answer"
        if name == "final_answer":
            # plain-code check: every asked field present and valid, otherwise ask again
            problems = check_answer(args, fields)
            if problems and step < max_steps - 1:
                note = "Invalid answer: " + "; ".join(problems) + ". Give final_answer again."
                log(f"Note: {note}")
                messages.append({"role": "user", "content": note})
                continue
            # ask model to review the data first, if it hasn't done so yet
            if not reviewed and step < max_steps - 1:
                reviewed = True
                messages.append({"role": "user", "content":
                    "Before you answer: does another component have a real fault that starts earlier? "
                    "If yes, it is the root cause. Check if needed, then give final_answer again."})
                continue
            return args
        # case name not in TOOLS -> tell the model, case name in TOOLS -> call the function and return the observation
        if name not in TOOLS:
            obs = f"Unknown tool {name}. Use one of {list(TOOLS)}."
        else:
            try:
                obs = TOOLS[name](**args)
            except Exception as e:                        # bad arguments -> tell the model
                obs = f"Tool error: {e}"
        
        log(f"Observation: {obs}")
        # 9. append the observation to the memory
        messages.append({"role": "user", "content": f"Observation: {obs}"})
    return {"error": "no answer within the step limit"}

def to_prediction(args):
    """Answer -> OpenRCA prediction string (datetime, component, reason: the order the official scorer expects)."""
    m = re.search(r"(\d\d:\d\d)", str(args.get("time", "")))
    return json.dumps({"root cause occurrence datetime": f"{DATE} {m.group(1)}:00" if m else "",
                       "root cause component": args.get("component", ""),
                       "root cause reason": args.get("reason", "")})

if __name__ == "__main__":
    # official OpenRCA scoring function (OpenRCA/main/evaluate.py)
    sys.path.insert(0, os.path.join(OPENRCA_DIR, "main"))
    from evaluate import evaluate
    queries = pd.read_csv(os.path.join(DATA_DIR, "query.csv"))
    result_file = f"result_{DATASET.lower()}.csv"
    for i in range(0, 3):                       # e.g. range(3, len(queries)) to continue from row 3
        q = queries.loc[i]
        log(f"=== row {i} {q.task_index} ===")
        load_case(q.instruction)
        pred = to_prediction(run(q.instruction))
        passed, failed, score = evaluate(pred, q.scoring_points)
        print(i, q.task_index, pred, "| truth:", q.scoring_points.strip().replace("\n", " | "),
              "| score:", score, flush=True)
        pd.DataFrame([{"row_id": i, "task_index": q.task_index, "prediction": pred, "score": score}]).to_csv(
            result_file, mode="a", header=not os.path.exists(result_file), index=False)
