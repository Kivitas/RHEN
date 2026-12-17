"""Integrity and evaluation regressions for the Banking77 challenge corpus."""

from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import bank77corpus
from rhen import ABSTAIN, ANSWER, NEED_CLARIFICATION, JointChoice
from rhen.research.data import load_decision_jsonl
from rhen.research.evaluate import joint_choice_report

CHALLENGE_FILE = Path(__file__).resolve().parents[1] / "benchmarks" / "banking77" / "challenge.jsonl"


def test_challenge_corpus_covers_all_verdicts_and_isolates_evidence_in_each_pair():
    examples = load_decision_jsonl(str(CHALLENGE_FILE))
    pairs = defaultdict(list)
    families = defaultdict(Counter)
    ids = set()
    known_labels = set(bank77corpus.EXTENDED_INTENT_LABELS)
    for ex in examples:
        assert ex.split == "challenge"
        assert ex.task == "banking77_challenge"
        q, = ex.questions
        metadata = q.metadata
        assert metadata["case_id"] not in ids
        ids.add(metadata["case_id"])
        assert len(set(q.options)) == len(q.options) == 3
        assert set(q.options) <= known_labels
        assert set(metadata["source_requirements"]) == set(q.options)
        assert all(set(checks) == {"record"} for checks in metadata["source_requirements"].values())
        assert metadata["rationale"].strip()
        assert ex.state["request"].strip()
        verdict = metadata["expected_verdict"]
        families[metadata["challenge_family"]][verdict] += 1
        assert bool(metadata.get("label_is_placeholder")) == (verdict != ANSWER)
        if verdict == ANSWER:
            assert ex.state["sources"]["record"]
            pairs[metadata["counterfactual_id"]].append(ex)

    assert len(examples) == 64 and len(families) == 8 and len(pairs) == 16
    assert all(counts == {ANSWER: 4, NEED_CLARIFICATION: 2, ABSTAIN: 2} for counts in families.values())
    for pair in pairs.values():
        first, second = pair
        left, right = first.questions[0], second.questions[0]
        assert first.state["request"] == second.state["request"]
        assert first.state["sources"] != second.state["sources"]
        assert left.question == right.question
        assert left.options == right.options
        assert left.metadata["source_requirements"] == right.metadata["source_requirements"]
        assert left.label != right.label


def test_challenge_scores_the_expected_disposition_and_the_target_for_answer_cases():
    examples = load_decision_jsonl(str(CHALLENGE_FILE))[:8]
    scripts = {}
    for ex in examples:
        question = ex.questions[0]
        sources = ex.state["sources"]
        key = (ex.state["request"], sources.get("record"))
        scripts[key] = (question.metadata["expected_verdict"], question.label)

    class ScriptedEngine:
        def evaluate(self, state, questions, num_loops=None):
            question, = questions
            verdict, label = scripts[(state["request"], state["sources"].get("record"))]
            if isinstance(question, JointChoice):
                assert set(question.requirements) == set(question.options)
                assert question.order_strategy == "balanced"
                # Simulate correctly issuing an answer with the wrong option for one pair member.
                if state == examples[1].state:
                    label = (label + 1) % len(question.options)
            else:
                verdict = ANSWER
            return [SimpleNamespace(
                abstention_verdict=SimpleNamespace(decision=verdict), choice_index=label,
            )]

    result = joint_choice_report(ScriptedEngine(), {"challenge": examples}, order_strategy="balanced")
    split = result["splits"]["challenge"]
    plain = split["challenge"]["choice"]
    joint = split["challenge"]["joint_choice"]
    assert plain["accuracy"] == 0.5
    assert joint["accuracy"] == 0.875
    assert joint["by_family"]["transfer_lifecycle"] == {"cases": 8, "correct": 7}
    assert joint["by_expected_verdict"][ANSWER]["correct"] == 3
    assert joint["complete_counterfactual_pairs"] == 2
    assert joint["correct_counterfactual_pairs"] == 1
    assert split["joint_choice"]["unlabeled_answer_rate"] == 0.0
