"""Exploratory direct editing on the original pilot. No alternatives are supplied."""

import fcntl
import json

from .calibration import DIRECT, complete, digest, label, unfence
from .calibration_replay import frozen
from .drex import DecisionError
from .instances import TASKS
from .registry import load_task
from .repair_study import CHECKS, PLAN, canonical, file, ledger, predict, read, save

CONCERNS = {
    TASKS[0]: {
        "count": "Wrong number of distinct selected cells.",
        "required": "A required cell is missing.",
        "blocked": "A blocked cell was selected.",
        "connected": "The selected cells are disconnected.",
    },
    TASKS[1]: {
        "endpoints": "The source or target is missing.",
        "checkpoints": "The path omits a required checkpoint.",
        "edges": "A listed edge is not in the problem graph.",
        "degrees": "The selected edges give incorrect node degrees or path length.",
        "connected": "The listed edges do not form one connected chain.",
    },
    TASKS[2]: {
        "count": "A region has the wrong number of cells.",
        "overlap": "A blocked cell or an overlap is present.",
        "required": "Required equipment is missing from the fridge.",
        "connected": "The fridge is disconnected.",
        "corridor": "The corridor does not form a simple dock-to-station path.",
        "adjacent": "A corridor cell has no adjacent fridge cell.",
    },
}


def diagnosis(state):
    task = state["task"]
    options = {**CONCERNS[task], "none": "All constraints appear satisfied."}
    instructions = (
        "Identify the first violated constraint in the listed order. If none, choose none. "
        + CHECKS[task]
    )
    return state, options, instructions


def messages(state, hint):
    advice = (
        f"An independent reviewer suggests: {hint} Verify it yourself."
        if hint
        else "Review it yourself."
    )
    return [
        {
            "role": "system",
            "content": "Review the proposed answer. Reply KEEP if it meets every requirement. Otherwise correct it. "
            + DIRECT
            + " "
            + CHECKS[state["task"]],
        },
        {"role": "user", "content": json.dumps(state, sort_keys=True) + "\n" + advice},
    ]


def parse_edit(state, text):
    initial = state["candidate"]
    if text.strip() == "KEEP":
        return "keep", initial
    try:
        answer = json.loads(unfence(text))
    except (ValueError, RecursionError):
        answer = None
    if not complete(state["task"], answer):
        return "invalid", initial
    return ("keep" if canonical(initial) == canonical(answer) else "edit"), answer


def run_diagnostics(root, pilot):
    records = frozen(pilot)
    if len(records) != 24:
        raise ValueError("Expected the 24 pilot cases")
    folder = root / "decisions"
    with (folder / "session.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger(root)
        if not all(file(root, "decisions", i).exists() for i in range(len(PLAN))):
            raise DecisionError("Complete the main experiment first")
        for i in range(0, 24, 3):
            qs = [diagnosis(state) for state, _ in records[i : i + 3]]
            idx = len(PLAN) + i // 3
            dest = file(root, "decisions", idx)
            if dest.exists():
                if read(dest)["hash"] != digest(qs):
                    raise DecisionError("Pilot data changed")
                continue
            predict(root, idx, qs)
        print("Total estimated USD including diagnostics", ledger(root))


def run_edits(root, pilot, model):
    records = frozen(pilot)
    if len(records) != 24:
        raise ValueError("Expected the 24 pilot cases")
    (root / "edits").mkdir(exist_ok=True)
    for i, (state, row) in enumerate(records):
        dest = file(root, "edits", i)
        if dest.exists():
            continue
        batch = read(file(root, "decisions", len(PLAN) + i // 3))
        start = i - i % 3
        qs = [diagnosis(s) for s, _ in records[start : start + 3]]
        if not batch["complete"] or batch["hash"] != digest(qs):
            raise DecisionError("Mismatched diagnostic input")
        choice = batch["results"][i % 3]["choice"]
        hint = qs[i % 3][1][choice]
        spec = load_task(pilot / "inputs" / f"{row['profile']}-{row['seed']}" / row["task"])
        data = {"sha256": digest(state), "choice": choice, "draft": row["passed"]}
        for arm in ["guided", "qwen"] if i % 2 else ["qwen", "guided"]:
            model.calls.clear()
            response = model.generate(messages(state, hint if arm == "guided" else None), 768)
            status, answer = parse_edit(state, response.text)
            data[arm] = {"answer": answer, "status": status, "usage": model.calls[-1]}
        # No grading signal enters either conversation.
        for arm in ["guided", "qwen"]:
            data[arm]["passed"] = label(spec, data[arm]["answer"])["passed"]
        save(dest, data)
        print("Edited", i + 1, flush=True)
