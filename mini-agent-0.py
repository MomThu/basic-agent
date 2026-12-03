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

from openai import OpenAI, RateLimitError

from dotenv import load_dotenv
load_dotenv()       

# 1. model (Ollama)
client = OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                api_key=os.environ["GEMINI_API_KEY"])
MODEL = "gemini-3.5-flash-lite"

# 2. Tools: plain Python functions that read the data of the current case
DATA_DIR = "data"
DF = None  # metrics of the current case, set by load_case()

LOG_FILE = open("log.txt", "a")

def log(text):
    LOG_FILE.write(text + "\n")
    LOG_FILE.flush()    

# load the data of the current case into the global DF variable
def load_case(case_id):
    global DF
    DF = pd.read_csv(os.path.join(DATA_DIR, f"{case_id}.csv"))

# list all components and their callers in natural language 
def list_components():
    with open(os.path.join(DATA_DIR, "system.json")) as f:
        calls = json.load(f)
    return "; ".join(f"{s} calls {', '.join(c) if c else 'nothing'}" for s, c in calls.items())

def kpi_change(component, kpi):
    """Biggest jump of one KPI during the hour, and the average before and after it.
    kpi is one of "cpu", "memory" or "latency"."""
    if kpi not in ("cpu", "memory", "latency"):
        return "kpi must be cpu, memory or latency"
    s = DF[DF["service"] == component]
    if s.empty:
        names = ", ".join(sorted(DF["service"].unique()))
        return f"'{component}' is not a component. Components are: {names}. KPIs are cpu, memory, latency."
    v, times = s[kpi].to_numpy(), s["time"].to_numpy()
    jumps = np.abs(np.diff(v))                 # change from one minute to the next
    jumps[:4] = jumps[-4:] = 0                 # keep a few minutes on both sides to compare
    k = int(np.argmax(jumps)) + 1              # minute with the biggest jump
    change = (v[k:].mean() - v[:k].mean()) / v[:k].mean() * 100
    return (f"{kpi}: biggest jump at {times[k]}, from {v[k-1]:.0f} to {v[k]:.0f}; "
            f"average before {v[:k].mean():.0f}, average after {v[k:].mean():.0f} ({change:+.0f}%)")

TOOLS = {"list_components": list_components, "kpi_change": kpi_change}


# 3. Prompt
SYSTEM = """You find the root cause of a failure.
Possible reasons: CPU fault, memory fault, network delay.
Tools:
- list_components(): all services and which services each one calls
- kpi_change(component, kpi): the biggest jump of one KPI during the hour, with the average before and after it; kpi is cpu, memory or latency
Reply with ONE JSON object each turn:
{"thought": "...", "action": "<tool name>", "args": {...}}
When you know the answer:
{"thought": "...", "action": "final_answer", "args": {"component": "...", "reason": "...", "time": "HH:MM"}}"""

QUESTION = ("Between 00:00 and 01:00 one failure happened. "
            "Find the root cause component, the reason and the time it started.")

def run(question, max_steps=15):
    # 4. memory = the message list
    messages = [{"role": "system", "content": SYSTEM},  
                {"role": "user", "content": question}]
    
    # 5. loop with a step limit
    for step in range(max_steps):  
        # if last step, tell the model to reply with final_answer
        if step == max_steps - 1:
            messages.append({"role": "user", "content": "Last step: reply with final_answer now."})
        
        # call the model, get the reply, temperature=0 for highest probability output 
        try:
            reply = client.chat.completions.create(
                model=MODEL, messages=messages, temperature=0).choices[0].message.content or ""
        except RateLimitError as e:
            # 429: print the details (quotaId says PerMinute or PerDay, retryDelay says how long to wait)
            print(json.dumps(e.body, indent=2), file=sys.stderr)
            log(f"RATE LIMIT (429): {json.dumps(e.body)}")
            raise
        # append the reply to the memory
        messages.append({"role": "assistant", "content": reply})
        # 6. log every step
        log(f"--- step {step}\n{reply}")                
        # 7. parse and check the reply: must be a JSON object with "action" and optional "args"
        try:                                              
            # decode the FIRST JSON object and ignore anything after it (e.g. an extra "}")
            act, _ = json.JSONDecoder().raw_decode(reply[reply.index("{"):])
            # name is the tool name or "final_answer", args is a dict with the arguments for the tool
            name, args = act["action"], act.get("args", {})
        except Exception:
            messages.append({"role": "user", "content": "Invalid format. Reply with ONE JSON object."})
            continue
        
        # 8. execute the action, name is either a tool or "final_answer"
        if name == "final_answer":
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


if __name__ == "__main__":
    # load_case("case_01")
    truth = json.load(open("data/truth.json"))
    for case_id in sorted(truth)[7:]:
        log(f"=== {case_id} ===")
        load_case(case_id)
        print(case_id, run(QUESTION), truth[case_id])
    # print(run(QUESTION))