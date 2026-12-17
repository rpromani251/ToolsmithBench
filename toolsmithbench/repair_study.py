"""Paired correction experiment on new problems using frozen Qwen tools."""

from __future__ import annotations

import ast
import fcntl
import json
import random
import time
from decimal import Decimal

from .calibration import (
    DIRECT,
    DRIVER,
    OPTIONS,
    QUESTION,
    complete,
    digest,
    label,
    public_input,
    unfence,
)
from .drex import INPUT_PRICE, MAX_INPUT, DecisionError, NaceSession
from .environment import DockerEnvironment, SandboxError, docker_image
from .instances import PROFILES, TASKS, generate_batch, verify_batch
from .registry import load_task

PLAN = [(seed, profile, task) for seed in range(5000, 5040) for profile in PROFILES for task in TASKS]


def assignment(i):
    """Balance original candidate, then presentation position, within each stratum."""
    order = list(range(4)) * 10
    random.Random(501 + i % 6).shuffle(order)
    return divmod(order[i // 6], 2)


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def canonical(answer):
    return {
        k: sorted(sorted(e) for e in v) if k == "path_edges" else sorted(v)
        for k, v in answer.items()
        if k != "feasible"
    }


def sources(pilot):
    """All structurally usable pilot programs. Never filter on verifier outcomes."""
    library = {task: {} for task in TASKS}
    for i, row in enumerate(read(pilot / "report.json")["rows"], 1):
        if row["mode"] != "program":
            continue
        folder = pilot / "attempts" / str(i)
        program = max(folder.glob("attempt-*.txt")).read_text()
        library[row["task"]].setdefault(digest(ast.dump(ast.parse(program))), program)
    return library


def tool_candidate(spec, program):
    env = DockerEnvironment(spec.workspace_dir)
    try:
        env.setup()
        # Bound CPU on exponential searches as well as the container's wall time.
        env.write_file("candidate.py", program + "\n" + DRIVER)
        result = env.execute_command("ulimit -t 1 && exec python3 candidate.py", timeout=6)
        if result["returncode"]:
            return None
        try:
            answer = json.loads(result["stdout"])
        except (ValueError, RecursionError):
            return None
        if complete(spec.task_id, answer):
            return answer
    finally:
        env.teardown()


def spec_for(root, i):
    seed, profile, task = PLAN[i]
    return load_task(root / "inputs" / f"{profile}-{seed}" / task)


def file(root, stage, i):
    return root / stage / f"{i:03d}.json"


def prepare(pilot, root):
    if not docker_image():
        raise SandboxError("Repair study requires Docker")
    library = sources(pilot)
    root.mkdir(parents=True, exist_ok=False)
    for name in ("tools", "pairs", "votes", "labels"):
        (root / name).mkdir()
    save(root / "plan.json", {"plan": PLAN, "tools": {k: list(v) for k, v in library.items()}})
    generate_batch(root / "inputs", 5000, 40, "both")
    print("Verified all inputs. Tool counts:", [len(library[t]) for t in TASKS], flush=True)
    for i, (_, _, task) in enumerate(PLAN):
        spec = spec_for(root, i)
        order = list(library[task])
        random.Random(10001 + i).shuffle(order)
        answers = []
        tried = []
        for key in order:
            candidate = tool_candidate(spec, library[task][key])
            tried.append(key)
            if candidate and all(canonical(candidate) != canonical(x["candidate"]) for x in answers):
                answers.append({"source": key, "candidate": candidate})
            if len(answers) == 2:
                break
        save(
            file(root, "tools", i),
            {"answers": answers, "tried": tried, "public_hash": digest(public_input(spec))},
        )
        if (i + 1) % 24 == 0:
            print(i + 1, "problems processed", flush=True)


def fill_pair(state, answers, model):
    """Ask for genuine alternatives only if the reusable tools did not produce two."""
    answers = list(answers)
    for attempt in range(3):
        if len(answers) >= 2:
            break
        request = dict(state)
        if answers:
            request["existing_answer"] = answers[0]["candidate"]
        instructions = DIRECT
        if answers:
            instructions += " Check and improve the existing answer. Propose a distinct solution."
        if attempt:
            instructions += " Check for missing required nodes, blocked nodes, counts and connectivity."
        if attempt == 2:
            instructions += (
                " Try a different construction. Return only nonempty integer arrays in the JSON object."
            )
        response = model.generate(
            [
                {"role": "system", "content": instructions},
                {"role": "user", "content": json.dumps(request)},
            ],
            768,
        )
        if response.generation_error:
            continue
        try:
            candidate = json.loads(unfence(response.text))
        except (ValueError, RecursionError):
            continue
        if complete(state["task"], candidate) and all(
            canonical(candidate) != canonical(x["candidate"]) for x in answers
        ):
            answers.append({"source": "direct", "candidate": candidate})
    return answers


def make_pairs(root, model):
    for i in range(len(PLAN)):
        dest = file(root, "pairs", i)
        if dest.exists():
            continue
        tools = file(root, "tools", i)
        if not tools.exists():
            continue
        record = read(tools)
        state = public_input(spec_for(root, i))
        if record["public_hash"] != digest(state):
            raise ValueError("Problem changed")
        model.calls.clear()
        answers = fill_pair(state, record["answers"], model)
        orig, pos = assignment(i)
        save(
            dest,
            {
                "answers": answers,
                "calls": model.calls,
                "public_hash": digest(state),
                "original": orig if len(answers) == 2 else 0,
                "position": pos,
            },
        )
        if (i + 1) % 24 == 0:
            print("Collected", i + 1, flush=True)


CHECKS = {
    TASKS[
        0
    ]: "Count distinct cells. Check required and blocked IDs. Flood-fill ONLY selected cells using four-neighbor grid edges. Every selected cell must be reached.",
    TASKS[
        1
    ]: "Check both endpoints and all checkpoints. Every listed edge must exist. Use only listed path edges to check endpoint degrees 1, internal degrees 2, connectivity, and exactly one fewer edge than nodes.",
    TASKS[
        2
    ]: "Check both exact set sizes, required cells, obstacles and disjointness. Flood-fill the fridge. Count all four-neighbor corridor edges, even implicit ones. Verify a connected path with dock and station as sole endpoints. Every corridor cell must touch the fridge.",
}
SELECT = "Choose the candidate more likely to meet ALL constraints as submitted. Judge both independently. Ignore self-reported feasibility. If equally good, choose A."
PAIR_OPTIONS = {"A": "Submit answer A unchanged.", "B": "Submit answer B unchanged."}


def questions(public, pair):
    original = pair["original"]
    answers = pair["answers"]
    draft = {**public, "candidate": answers[original]["candidate"]}
    checklist = CHECKS[public["task"]]
    result = [
        (draft, OPTIONS, QUESTION),
        (draft, OPTIONS, QUESTION + " Ignore feasibility claims. " + checklist),
    ]
    if len(answers) == 2:
        a = original ^ pair["position"]
        review = {**public, "A": answers[a]["candidate"], "B": answers[1 - a]["candidate"]}
        result.append((review, PAIR_OPTIONS, SELECT + " " + checklist))
    return result


def queries(root, i):
    pair = read(file(root, "pairs", i))
    public = public_input(spec_for(root, i))
    draft, position = assignment(i)
    if len(pair["answers"]) == 1:
        draft = 0
    if pair["public_hash"] != digest(public) or (pair["original"], pair["position"]) != (
        draft,
        position,
    ):
        raise ValueError("Changed input or assignment")
    if len(pair["answers"]) not in (1, 2) or not all(
        complete(public["task"], x["candidate"]) for x in pair["answers"]
    ):
        raise ValueError(f"Missing candidate or invalid format for problem {i}")
    return questions(public, pair)


def reserve(spent, n):
    if not 1 <= n <= 3 or spent < 0 or spent + n * MAX_INPUT * INPUT_PRICE > Decimal("1.00"):
        raise DecisionError("Cannot reserve the next batch inside $1.")


def ledger(root):
    spent = Decimal(0)
    for path in (root / "decisions").glob("*.json"):
        entry = read(path)
        if (
            not entry["complete"]
            or len(entry["results"]) != entry["expected"]
            or entry["expected"] not in (2, 3)
        ):
            raise DecisionError("Interrupted batch. Check provider usage before any recovery.")
        for result in entry["results"]:
            cost = result["input_tokens"] * INPUT_PRICE
            if cost != Decimal(result["estimated_usd"]) or not 0 < result["input_tokens"] <= MAX_INPUT:
                raise DecisionError("Invalid usage record")
            spent += cost
    return spent


def predict(root, i, queries):
    dest = file(root, "decisions", i)
    if dest.exists():
        raise DecisionError("Duplicate batch")
    spent = ledger(root)
    reserve(spent, len(queries))
    session = NaceSession(len(queries), Decimal("0.032"))
    entry = {"complete": False, "expected": len(queries), "hash": digest(queries), "results": []}
    # A crash or a request with unknown cost leaves an incomplete marker.
    dest.touch(exist_ok=False)
    save(dest, entry)
    for state, options, instructions in queries:
        answer = session.decide(state, options, instructions=instructions)
        entry["results"].append(answer)
        entry["complete"] = len(entry["results"]) == len(queries)
        save(dest, entry)


def run_predictions(root, wait=0):
    verify_batch(root / "inputs")
    folder = root / "decisions"
    folder.mkdir(exist_ok=True)
    with (folder / "session.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger(root)
        for i in range(len(PLAN)):
            until = time.monotonic() + wait
            while not file(root, "pairs", i).exists() and time.monotonic() < until:
                time.sleep(2)
            if not file(root, "pairs", i).exists():
                raise ValueError(f"Collection not ready at {i}")
            qs = queries(root, i)
            path = file(root, "decisions", i)
            if path.exists():
                if read(path)["hash"] != digest(qs):
                    raise ValueError("Changed question or candidate")
                continue
            predict(root, i, qs)
            if (i + 1) % 12 == 0:
                print(f"{i + 1} problems, cumulative estimated USD {ledger(root)}", flush=True)


def review(model, question, recommendation, guided_first):
    state, _, instructions = question
    messages = {
        "role": "system",
        "content": instructions + " Return exactly A or B, without explanations.",
    }
    choice = recommendation["choice"]
    prob = recommendation["probabilities"][choice]
    advice = f"An independent reviewer recommends {choice} with choice probability {prob:.4f}. You may disagree."
    votes = {}
    for arm in ["guided", "qwen"] if guided_first else ["qwen", "guided"]:
        hint = advice if arm == "guided" else "Make your own choice."
        response = model.chat(
            [messages, {"role": "user", "content": json.dumps(state, sort_keys=True) + "\n" + hint}]
        )
        text = response.text.strip()
        votes[arm] = text.strip('"') if text in ("A", "B", '"A"', '"B"') else None
    return votes


def run_reviews(root, model, wait=0):
    verify_batch(root / "inputs")
    for i in range(len(PLAN)):
        path = file(root, "decisions", i)
        dest = file(root, "votes", i)
        if dest.exists():
            continue
        until = time.monotonic() + wait
        while True:
            d = read(path) if path.exists() and path.stat().st_size else None
            if d and d["complete"]:
                break
            if time.monotonic() >= until:
                raise ValueError(f"Missing decision at {i}")
            time.sleep(2)
        qs = queries(root, i)
        if d["hash"] != digest(qs):
            raise ValueError("Unmatched decision")
        model.calls.clear()
        first = bool((i // 6 + i % 6) % 2)
        votes = review(model, qs[-1], d["results"][-1], first) if len(qs) == 3 else {}
        save(dest, {"hash": digest(d), "votes": votes, "guided_first": first, "calls": model.calls})
        if (i + 1) % 24 == 0:
            print(i + 1, "reviewed", flush=True)


def grade(spec, candidate):
    # Run the supplied public validator separately in a clean sandbox.
    env = DockerEnvironment(spec.workspace_dir)
    try:
        env.setup()
        env.write_file("output.json", json.dumps(candidate))
        result = env.execute_command("python3 tools/validate.py")
    finally:
        env.teardown()
    code = result["returncode"]
    if code not in (0, 1) or not result["stdout"].startswith("FAIL:" if code else "PASS:"):
        raise SandboxError("Public validator crashed")
    outcome = label(spec, candidate)
    return {"validator": code == 0, "passed": outcome["passed"], "checks": outcome["checks"]}


def grade_all(root, wait=0):
    verify_batch(root / "inputs")
    for i in range(len(PLAN)):
        path = file(root, "votes", i)
        dest = file(root, "labels", i)
        if dest.exists():
            continue
        until = time.monotonic() + wait
        while not path.exists() and time.monotonic() < until:
            time.sleep(2)
        if not path.exists():
            raise ValueError(f"Missing review at {i}")
        pair = read(file(root, "pairs", i))
        spec = spec_for(root, i)
        results = [grade(spec, x["candidate"]) for x in pair["answers"]]
        save(dest, {"hash": digest(pair), "labels": results})
        if (i + 1) % 24 == 0:
            print(i + 1, "graded", flush=True)


def outcomes(pair, decisions, votes, labels):
    original = pair["original"]
    alternative = 1 - original if len(labels) == 2 else original

    def chosen(answer):
        return original if not answer or answer == "AB"[pair["position"]] else alternative

    best = chosen(decisions[2]["choice"]) if len(decisions) == 3 else original
    switches = {
        "draft": original,
        "alternative": alternative,
        "qwen": chosen(votes.get("qwen")),
        "guided": chosen(votes.get("guided")),
        "drex": best,
        "gate": alternative if decisions[0]["choice"] == "fail" else original,
        "checklist_gate": alternative if decisions[1]["choice"] == "fail" else original,
        "validator": alternative
        if not labels[original]["validator"] and labels[alternative]["validator"]
        else original,
    }
    return {
        **{arm: labels[idx]["passed"] for arm, idx in switches.items()},
        "available": any(x["passed"] for x in labels),
    }


def reverse_presentation(question, decision):
    """Preserve the recommendation's meaning when exchanging the A and B labels."""
    state, options, instructions = question
    flip = {"A": "B", "B": "A"}
    swapped = {**state, "A": state["B"], "B": state["A"]}
    recommendation = {
        "choice": flip[decision["choice"]],
        "probabilities": {flip[k]: p for k, p in decision["probabilities"].items()},
    }
    return (swapped, options, instructions), recommendation


def check_position(root, model):
    """Post-hoc order check on the first two paired cases in each task/profile cell."""
    (root / "reversed").mkdir(exist_ok=True)
    for stratum in range(6):
        selected = 0
        for i in range(stratum, len(PLAN), 6):
            qs = queries(root, i)
            if len(qs) != 3:
                continue
            selected += 1
            dest = file(root, "reversed", i)
            if not dest.exists():
                d = read(file(root, "decisions", i))
                if d["hash"] != digest(qs):
                    raise ValueError("Mismatched decision")
                prev = read(file(root, "votes", i))
                question, hint = reverse_presentation(qs[2], d["results"][2])
                model.calls.clear()
                votes = review(model, question, hint, prev["guided_first"])
                save(
                    dest,
                    {"original_votes": prev["votes"], "reversed_votes": votes, "calls": model.calls},
                )
            if selected == 2:
                break
