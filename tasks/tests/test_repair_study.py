import json

import pytest

from toolsmithbench import repair_study as study
from toolsmithbench.instances import TASKS


def test_study_balanced_and_disjoint():
    assert len(study.PLAN) == len(set(study.PLAN)) == 240
    assert not {4100, 4101, 4102, 4103} & {s for s, p, t in study.PLAN}
    for t in TASKS:
        for p in ("standard", "constrained"):
            for j in range(4):
                assert (
                    sum(
                        study.assignment(i) == (j // 2, j % 2)
                        for i, (_, profile, task) in enumerate(study.PLAN)
                        if profile == p and task == t
                    )
                    == 10
                )


def test_equivalent_output_order_and_extra_flag_are_not_a_repair():
    a = {"path_nodes": [0, 1, 3], "path_edges": [[0, 1], [1, 3]]}
    b = {"path_nodes": [1, 0, 3], "path_edges": [[3, 1], [0, 1]], "feasible": True}
    assert study.canonical(a) == study.canonical(b)
    assert study.canonical(a) != study.canonical({**a, "path_nodes": [2, 3]})


def test_tools_require_docker(tmp_path, monkeypatch):
    monkeypatch.setenv("TOOLSMITH_UNSAFE_LOCAL", "1")
    monkeypatch.delenv("TOOLSMITH_DOCKER_IMAGE", raising=False)
    with pytest.raises(study.SandboxError):
        study.prepare(tmp_path, tmp_path / "run")


def test_duplicate_attempts_not_counted_as_distinct(monkeypatch):
    from types import SimpleNamespace

    calls = []

    class Model:
        def generate(self, messages, limit):
            calls.append(messages)
            return SimpleNamespace(text='{"selected_cells":[2,1]}', generation_error=None)

    base = [{"source": "tool", "candidate": {"selected_cells": [1, 2]}}]
    pair = study.fill_pair({"task": TASKS[0]}, base, Model())
    assert len(pair) == 1 and len(calls) == 3
    assert all("passed" not in json.dumps(m) for m in calls)


def test_fill_only_empty_slots():
    from types import SimpleNamespace

    stream = iter(["oops", '{"selected_cells":[1]}', '{"selected_cells":[3]}'])

    class Model:
        def generate(self, messages, limit):
            return SimpleNamespace(text=next(stream), generation_error=None)

    result = study.fill_pair({"task": TASKS[0]}, [], Model())
    assert [x["candidate"]["selected_cells"] for x in result] == [[1], [3]]


def mock_pair():
    return {
        "answers": [
            {"candidate": {"selected_cells": [1]}, "source": "hidden"},
            {"candidate": {"selected_cells": [2]}, "source": "hidden"},
        ],
        "original": 1,
        "position": 0,
        "passed": True,
    }


def test_questions_do_not_expose_partner_or_grade():
    questions = study.questions({"task": TASKS[0], "problem": {}}, mock_pair())
    assert len(questions) == 3
    a, b, c = questions
    assert a[0] == b[0] and a[0]["candidate"] == {"selected_cells": [2]}
    assert c[0]["A"] == a[0]["candidate"] and c[0]["B"] == {"selected_cells": [1]}
    assert "hidden" not in json.dumps(questions) and "passed" not in json.dumps(questions)
    assert a[2] != b[2]


def test_reserve_checks_whole_next_batch():
    from decimal import Decimal

    study.reserve(Decimal("0.96"), 3)
    with pytest.raises(study.DecisionError):
        study.reserve(Decimal("0.97"), 3)
    with pytest.raises(study.DecisionError):
        study.reserve(Decimal(0), 4)


def test_interrupted_trial_blocks_billing(tmp_path):
    folder = tmp_path / "decisions"
    folder.mkdir()
    study.save(folder / "000.json", {"complete": False, "results": []})
    with pytest.raises(study.DecisionError):
        study.ledger(tmp_path)


def test_fake_live_batch_is_checked_and_charged_once(tmp_path, monkeypatch):
    requests = []

    class Session:
        def __init__(self, n, limit):
            assert n == 3

        def decide(self, state, options, *, instructions):
            requests.append(state)
            return {
                "estimated_usd": "0.00008",
                "input_tokens": 2000,
                "probabilities": {k: 0.5 for k in options},
                "choice": next(iter(options)),
            }

    monkeypatch.setattr(study, "NaceSession", Session)
    (tmp_path / "decisions").mkdir()
    queries = study.questions({"task": TASKS[0]}, mock_pair())
    study.predict(tmp_path, 0, queries)
    assert len(requests) == 3 and float(study.ledger(tmp_path)) == pytest.approx(0.00024)
    with pytest.raises(study.DecisionError):
        study.predict(tmp_path, 0, queries)
    assert len(requests) == 3


def test_no_alternative_keeps_the_same_draft(tmp_path, monkeypatch):
    pair = mock_pair()
    pair["answers"] = pair["answers"][:1]
    pair["original"] = 0
    pair["position"] = study.assignment(0)[1]
    public = {"task": TASKS[0]}
    pair["public_hash"] = study.digest(public)
    (tmp_path / "pairs").mkdir()
    study.save(study.file(tmp_path, "pairs", 0), pair)
    monkeypatch.setattr(study, "spec_for", lambda *args: None)
    monkeypatch.setattr(study, "public_input", lambda spec: public)
    assert len(study.queries(tmp_path, 0)) == 2


def test_two_blind_votes_share_inputs_and_only_advice_differs():
    from types import SimpleNamespace

    seen = []

    class Model:
        def chat(self, messages):
            seen.append(messages)
            return SimpleNamespace(text='"B"')

    q = study.questions({"task": TASKS[0]}, mock_pair())[-1]
    decision = {"choice": "A", "probabilities": {"A": 0.75, "B": 0.25}}
    votes = study.review(Model(), q, decision, False)
    assert votes == {"qwen": "B", "guided": "B"}
    assert seen[0][0] == seen[1][0]
    assert seen[0][1]["content"].split("\n")[0] == seen[1][1]["content"].split("\n")[0]
    assert "recommends" not in str(seen[0]) and "recommends A" in str(seen[1])


@pytest.mark.parametrize("p", [0, 1])
@pytest.mark.parametrize("a", [0, 1])
def test_order_does_not_leak_or_change_correction(p, a):
    pair = mock_pair()
    pair.update(position=p, original=a)
    choice = "AB"[1 - p]
    decision = [{"choice": "fail"}, {"choice": "pass"}, {"choice": choice}]
    labels = [{"passed": k != a, "validator": k != a} for k in [0, 1]]
    row = study.outcomes(pair, decision, {"qwen": None, "guided": choice}, labels)
    assert row == {
        "draft": False,
        "alternative": True,
        "qwen": False,
        "guided": True,
        "drex": True,
        "gate": True,
        "checklist_gate": False,
        "validator": True,
        "available": True,
    }


def test_single_answer_cannot_change():
    pair = mock_pair()
    pair.update(answers=pair["answers"][:1], original=0)
    row = study.outcomes(pair, [{"choice": "fail"}] * 2, {}, [{"passed": False, "validator": False}])
    assert not any(row.values())


def test_signed_hint_never_includes_verifier_data():
    from toolsmithbench import repair_edits as edits

    state = {"task": TASKS[0], "problem": {}, "candidate": {"selected_cells": [3]}}
    public, options, _question = edits.diagnosis(state)
    assert public == state
    assert "none" in options and "connected" in options
    arm = edits.messages(public, options["connected"])
    plain = edits.messages(public, None)
    assert arm[0] == plain[0] and arm[1]["content"].split("\n")[0] == plain[1]["content"].split("\n")[0]
    assert options["connected"] not in str(plain)


def test_direct_edits_keep_bad_format_but_allow_real_corrections():
    from toolsmithbench import repair_edits as edits

    state = {"task": TASKS[0], "candidate": {"selected_cells": [3]}}
    assert edits.parse_edit(state, "KEEP") == ("keep", state["candidate"])
    assert edits.parse_edit(state, "not json") == ("invalid", state["candidate"])
    assert edits.parse_edit(state, '{"selected_cells":[1,2]}') == ("edit", {"selected_cells": [1, 2]})


def test_report_counts_both_fixes_and_regressions():
    from toolsmithbench.repair_report import transitions

    assert transitions([(False, True), (True, True), (True, False), (False, False)]) == {
        "n": 4,
        "passed": 2,
        "fixed": 1,
        "broken": 1,
        "net": 0,
    }


def test_cluster_resampling_keeps_whole_seeds():
    from toolsmithbench.repair_report import interval

    assert interval([(1, 1), (1, -1), (2, 1), (2, -1)]) == [0, 0]
    assert interval([(1, 1), (1, 1), (2, 1), (2, 1)]) == [1, 1]


def test_rank_metric_has_tie_and_one_class_behavior():
    from toolsmithbench.repair_report import auc

    assert auc([(0.9, True), (0.1, False), (0.9, False)]) == 0.75
    assert auc([(0.9, True)]) is None


def test_reversal_swaps_advice_and_contents_without_changing_recommendation():
    pair = mock_pair()
    question = study.questions({"task": TASKS[0]}, pair)[2]
    decision = {"choice": "A", "probabilities": {"A": 0.72, "B": 0.28}}
    reversed_q, reversed_d = study.reverse_presentation(question, decision)
    assert reversed_q[0]["B"] == question[0]["A"]
    assert reversed_q[0]["A"] == question[0]["B"]
    assert reversed_q[1:] == question[1:]
    assert reversed_d["choice"] == "B" and reversed_d["probabilities"]["B"] == 0.72
    assert study.reverse_presentation(reversed_q, reversed_d) == (question, decision)


@pytest.mark.parametrize("step", ["predict", "diagnose"])
def test_study_cli_no_implicit_paid_steps(step, tmp_path, monkeypatch):
    from click.testing import CliRunner

    from toolsmithbench.repair_experiment import main

    monkeypatch.setenv("NACE_API_KEY", "fake-key")
    result = CliRunner().invoke(main, [step, "--root", str(tmp_path), "--pilot", str(tmp_path)])
    assert result.exit_code and "--allow-nace" in result.output
    assert not list(tmp_path.iterdir())


def test_review_pipeline_with_fixed_decisions_and_private_grades(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from toolsmithbench.environment import DirectoryEnvironment, docker_image
    from toolsmithbench.instances import generate_batch, solve

    if not docker_image():
        monkeypatch.setattr(study, "DockerEnvironment", DirectoryEnvironment)
    monkeypatch.setattr(study, "PLAN", study.PLAN[:1])
    generate_batch(tmp_path / "inputs", 5000, 1, "standard")
    for stage in ("pairs", "decisions", "votes", "labels"):
        (tmp_path / stage).mkdir()
    state = study.public_input(study.spec_for(tmp_path, 0))
    good = solve(TASKS[0], state["problem"])
    bad = {"selected_cells": [1]}
    original, pos = study.assignment(0)
    candidates = [bad, good] if original == 0 else [good, bad]
    pair = {
        "answers": [{"source": "tool", "candidate": c} for c in candidates],
        "public_hash": study.digest(state),
        "original": original,
        "position": pos,
    }
    study.save(study.file(tmp_path, "pairs", 0), pair)
    questions = study.queries(tmp_path, 0)
    best = "AB"[1 - pos]
    decisions = [
        {"choice": "fail"},
        {"choice": "pass"},
        {"choice": best, "probabilities": {best: 1, "AB"[pos]: 0}},
    ]
    study.save(
        study.file(tmp_path, "decisions", 0),
        {"results": decisions, "hash": study.digest(questions), "complete": True},
    )

    class Model:
        def __init__(self):
            self.calls = []

        def chat(self, messages):
            assert not study.file(tmp_path, "labels", 0).exists()
            self.calls.append({})
            return SimpleNamespace(text=best if "recommends" in messages[1]["content"] else "AB"[pos])

    study.run_reviews(tmp_path, Model())
    study.grade_all(tmp_path)
    v = study.read(study.file(tmp_path, "votes", 0))
    g = study.read(study.file(tmp_path, "labels", 0))
    assert g["hash"] == study.digest(pair)
    result = study.outcomes(pair, decisions, v["votes"], g["labels"])
    assert result["guided"] and result["validator"] and not result["qwen"]


def test_report_separates_feasibility_shortcut():
    from toolsmithbench.repair_report import flags

    pair = mock_pair()
    pair["answers"][0]["candidate"]["feasible"] = True
    pair["answers"][1]["candidate"]["feasible"] = False
    labels = [{"passed": True}, {"passed": False}]
    assert flags(pair, labels) == {"both_claim_success": False, "flag_policy": True}
    pair["answers"][1]["candidate"]["feasible"] = True
    assert flags(pair, labels) == {"both_claim_success": True, "flag_policy": False}
