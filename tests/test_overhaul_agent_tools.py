"""Overhaul Task 1: action-card safety (ENG-01, ENG-04, ENG-08, ENG-14, ENG-43)."""

import hashlib
import hmac
import json
import sys
import threading
import time
import unittest

from rhen.agent_tools import (
    ActionCard,
    ActionStagingEngine,
    canonical_payload_json,
)
from rhen.rhen import AbstentionVerdict, ChoiceResult

KEY = b"k" * 32
COSIGNER = "SecurityAgent"
COSIGNER_KEY = b"cosigner-key-0123456789"
BFT_KEYS = {"A": b"bft-key-a-0123456789", "B": b"bft-key-b-0123456789", "C": b"bft-key-c-0123456789"}


def make_engine(**kwargs):
    kwargs.setdefault("secret_key", KEY)
    return ActionStagingEngine(**kwargs)


def stage_medium(engine, confidence=0.9, **kwargs):
    return engine.stage_action({"confidence": confidence}, payload={"op": "x"}, risk_tier="medium", **kwargs)


def failing(result):
    return [c["name"] for c in result["checks"] if not c["passed"]]


def critical_engine():
    engine = make_engine(registered_bft_agents=dict(BFT_KEYS))
    engine.register_cosigner_agent(COSIGNER, COSIGNER_KEY)
    return engine


def finish_critical(engine, card):
    assert engine.request_dual_custody_cosign(card.id, COSIGNER, COSIGNER_KEY)
    for voter, key in BFT_KEYS.items():
        engine.collect_bft_ballot(card.id, voter, True, key)


def abstained_choice():
    verdict = AbstentionVerdict("Abstain", ["ood"], free_energy=99.0)
    return ChoiceResult("q", 0, "wipe", {"wipe": 0.99, "no": 0.01}, [0.99, 0.01], 0.98, 1.0,
                        free_energy=99.0, abstention_verdict=verdict)


class ConcurrencyTests(unittest.TestCase):
    """ENG-01: one card must execute exactly once even when two threads race."""

    def test_two_threads_execute_each_card_exactly_once(self):
        old = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        try:
            engine = make_engine()
            for _ in range(100):
                card = stage_medium(engine)
                runs = []
                barrier = threading.Barrier(2)

                def go():
                    barrier.wait()
                    try:
                        engine.execute_action(card.id, lambda p: runs.append(1) or {"ok": True})
                    except (RuntimeError, KeyError):
                        pass

                threads = [threading.Thread(target=go) for _ in range(2)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                self.assertEqual(len(runs), 1, "executor must run exactly once per card")
                self.assertEqual(card.status, "executed")
        finally:
            sys.setswitchinterval(old)

    def test_executor_runs_outside_the_engine_lock(self):
        engine = make_engine()
        card = stage_medium(engine)
        other = stage_medium(engine)
        seen = {}

        def executor(payload):
            # Another thread must be able to use the engine while an executor runs.
            t = threading.Thread(target=lambda: seen.setdefault("pf", engine.preflight_verification(other.id)))
            t.start()
            t.join(5)
            return {"ok": True}

        engine.execute_action(card.id, executor)
        self.assertTrue(seen["pf"]["allowed"])


class ReplayAndExpiryTests(unittest.TestCase):
    """ENG-08: replay after restart, stale cards, signed critical certificates."""

    def test_replay_in_fresh_engine_with_shared_store_is_refused(self):
        from rhen.agent_tools import InMemoryExecutedIdStore

        store = InMemoryExecutedIdStore()
        first = make_engine(executed_id_store=store)
        card = stage_medium(first)
        blob = card.to_json()
        self.assertEqual(first.execute_action(card.id).status, "executed")
        second = make_engine(executed_id_store=store)
        with self.assertRaises(ValueError):
            second.stage_action(ActionCard.from_json(blob))

    def test_card_staged_in_two_engines_executes_once(self):
        from rhen.agent_tools import InMemoryExecutedIdStore

        store = InMemoryExecutedIdStore()
        first = make_engine(executed_id_store=store)
        second = make_engine(executed_id_store=store)
        card = stage_medium(first)
        copy = second.stage_action(ActionCard.from_json(card.to_json()))
        self.assertEqual(first.execute_action(card.id).status, "executed")
        self.assertIn("Replay Protection", failing(second.preflight_verification(copy.id)))
        runs = []
        with self.assertRaises(RuntimeError):
            second.execute_action(copy.id, lambda p: runs.append(1) or {})
        self.assertEqual(runs, [])

    def test_default_store_refuses_reexecution_in_the_same_engine_only(self):
        first = make_engine()
        card = stage_medium(first)
        blob = card.to_json()
        first.execute_action(card.id)
        with self.assertRaises(RuntimeError):
            first.execute_action(card.id)
        # Documented T2 behaviour: the default store is per engine, so a fresh engine with
        # its own store accepts the replay while the card is within max_card_age_s.
        second = make_engine()
        replay = second.stage_action(ActionCard.from_json(blob))
        self.assertEqual(second.execute_action(replay.id).status, "executed")

    def test_custom_store_with_seen_and_add_only(self):
        class Store:
            def __init__(self):
                self.ids = set()

            def seen(self, card_id):
                return card_id in self.ids

            def add(self, card_id):
                self.ids.add(card_id)

        store = Store()
        engine = make_engine(executed_id_store=store)
        card = stage_medium(engine)
        engine.execute_action(card.id)
        self.assertIn(card.id, store.ids)
        with self.assertRaises(ValueError):
            make_engine(executed_id_store=store).stage_action(ActionCard.from_json(card.to_json()))

    def test_failed_executor_still_consumes_the_id(self):
        engine = make_engine()
        card = stage_medium(engine)

        def boom(payload):
            raise OSError("down")

        self.assertEqual(engine.execute_action(card.id, boom).status, "failed")
        self.assertTrue(engine.executed_id_store.seen(card.id))

    def test_invalid_store_is_refused(self):
        with self.assertRaises(TypeError):
            make_engine(executed_id_store=object())

    def test_card_older_than_max_age_is_refused(self):
        engine = make_engine()
        card = ActionCard(id="act-old-1", title="t", risk_tier="medium", confidence=0.9, payload={"op": "x"},
                          timestamp=1.0)
        engine.stage_action(card)
        runs = []
        result = engine.execute_action(card.id, lambda p: runs.append(1) or {})
        self.assertEqual(result.status, "failed")
        self.assertEqual(runs, [])
        self.assertIn("Card Freshness", [c["name"] for c in card.verification_checks if not c["passed"]])

    def test_signed_old_card_from_json_is_refused(self):
        engine = make_engine()
        card = stage_medium(engine)
        old = ActionCard.from_json(card.to_json())
        old.id = "act-old-2"
        old.timestamp = time.time() - 86400 - 60
        engine.sign_action(old)
        fresh = make_engine()
        fresh.stage_action(old)
        self.assertEqual(fresh.execute_action(old.id).status, "failed")

    def test_future_timestamp_beyond_skew_is_refused_within_skew_accepted(self):
        engine = make_engine()
        far = ActionCard(id="act-future-1", title="t", confidence=0.9, payload={}, timestamp=time.time() + 3600)
        near = ActionCard(id="act-future-2", title="t", confidence=0.9, payload={}, timestamp=time.time() + 60)
        engine.stage_action(far)
        engine.stage_action(near)
        self.assertIn("Card Freshness", failing(engine.preflight_verification(far.id)))
        self.assertTrue(engine.preflight_verification(near.id)["allowed"])

    def test_max_age_none_disables_and_custom_value_applies(self):
        engine = make_engine(max_card_age_s=None)
        card = ActionCard(id="act-old-3", title="t", confidence=0.9, payload={}, timestamp=1.0)
        engine.stage_action(card)
        self.assertEqual(engine.execute_action(card.id).status, "executed")

        short = make_engine(max_card_age_s=10)
        card = ActionCard(id="act-old-4", title="t", confidence=0.9, payload={}, timestamp=time.time() - 30)
        short.stage_action(card)
        self.assertIn("Card Freshness", failing(short.preflight_verification(card.id)))

    def test_default_max_age_is_one_day(self):
        self.assertEqual(make_engine().max_card_age_s, 86400)

    def test_invalid_max_age_is_refused(self):
        for bad in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                make_engine(max_card_age_s=bad)
        for bad in ("60", True):
            with self.assertRaises(TypeError):
                make_engine(max_card_age_s=bad)

    def test_critical_certificate_is_signed_and_metadata_edits_do_not_count(self):
        engine = critical_engine()
        card = engine.stage_action(
            {"confidence": 0.99}, payload={}, risk_tier="critical",
            metadata={"conformal_set": {"is_singleton": False, "set_size": 3}},
        )
        finish_critical(engine, card)
        self.assertFalse(engine.preflight_verification(card.id)["allowed"])
        # Editing unsigned metadata no longer reaches the gate.
        card.metadata["conformal_set"] = {"is_singleton": True, "calibrated": False}
        self.assertIn("Conformal Singleton Gate", failing(engine.preflight_verification(card.id)))
        # Editing the signed certificate breaks the signature.
        card.decision_certificate["conformal_set"] = {"is_singleton": True, "set_size": 1}
        result = engine.preflight_verification(card.id)
        self.assertIn("Cryptographic Integrity", failing(result))
        self.assertEqual(engine.execute_action(card.id).status, "failed")

    def test_critical_certificate_with_calibrated_false_is_refused(self):
        engine = critical_engine()
        card = engine.stage_action(
            {"confidence": 0.99}, payload={}, risk_tier="critical",
            metadata={"conformal_set": {"is_singleton": True, "set_size": 1, "calibrated": False}},
        )
        finish_critical(engine, card)
        self.assertEqual(failing(engine.preflight_verification(card.id)), ["Conformal Singleton Gate"])

    def test_critical_card_with_singleton_certificate_executes(self):
        engine = critical_engine()
        card = engine.stage_action(
            {"confidence": 0.99}, payload={}, risk_tier="critical",
            decision_certificate={"conformal_set": {"is_singleton": True, "set_size": 1, "calibrated": True}},
        )
        finish_critical(engine, card)
        self.assertTrue(engine.preflight_verification(card.id)["allowed"])
        self.assertEqual(engine.execute_action(card.id).status, "executed")

    def _legacy_v2_card(self, tier, **kw):
        card = ActionCard(id=f"act-v2-{tier}", title="t", risk_tier=tier, confidence=0.99, payload={"a": 1},
                          required_permissions=sorted({"execute_privileged", "write"} if tier in ("high", "critical")
                                                      else {"execute", "write"}), **kw)
        material = json.dumps(
            ["eos-action-v2", card.id, card.risk_tier, card.action_type, card.title, card.persona,
             sorted(card.required_permissions), canonical_payload_json(card.payload),
             f"{card.confidence:.6f}", f"{card.timestamp:.6f}"],
            separators=(",", ":"),
        ).encode("ascii")
        card.signature = hmac.new(KEY, material, hashlib.sha256).hexdigest()
        return card

    def test_legacy_v2_card_still_verifies_for_non_critical_tiers(self):
        engine = make_engine()
        card = self._legacy_v2_card("high")
        self.assertIsNone(card.decision_certificate)
        self.assertTrue(engine.verify_action_digest(card))
        engine.stage_action(card)
        self.assertEqual(engine.execute_action(card.id).status, "executed")

    def test_legacy_v2_card_cannot_pass_critical(self):
        engine = critical_engine()
        card = self._legacy_v2_card("critical", metadata={"conformal_set": {"is_singleton": True}})
        engine.stage_action(card)
        finish_critical(engine, card)
        self.assertEqual(failing(engine.preflight_verification(card.id)), ["Conformal Singleton Gate"])

    def test_new_cards_are_v3_and_survive_json_round_trip(self):
        engine = make_engine()
        card = stage_medium(engine)
        self.assertIsInstance(card.decision_certificate, dict)
        self.assertIs(card.decision_certificate["abstained"], False)
        copy = ActionCard.from_json(card.to_json())
        self.assertEqual(copy.decision_certificate, card.decision_certificate)
        self.assertTrue(engine.verify_action_digest(copy))
        # Stripping the certificate does not downgrade the card to a valid v2 card.
        copy.decision_certificate = None
        self.assertFalse(engine.verify_action_digest(copy))

    def test_invalid_explicit_certificate_is_refused(self):
        engine = make_engine()
        with self.assertRaises(TypeError):
            stage_medium(engine, decision_certificate=["not", "a", "dict"])
        with self.assertRaises(TypeError):
            stage_medium(engine, decision_certificate={"abstained": "no"})
        with self.assertRaises(TypeError):
            stage_medium(engine, decision_certificate={"energy": float("nan")})
        with self.assertRaises(TypeError):
            stage_medium(engine, decision_certificate={"conformal_set": [1]})


class AbstentionGateTests(unittest.TestCase):
    """ENG-04 (R3): abstained decisions are staged, carry a signed marker and cannot execute."""

    def test_abstained_choice_result_is_staged_but_fails_preflight(self):
        engine = make_engine()
        card = engine.stage_action(abstained_choice())
        self.assertEqual(card.status, "staged")
        cert = card.decision_certificate
        self.assertIs(cert["abstained"], True)
        self.assertEqual(cert["abstention_verdict"], "Abstain")
        self.assertEqual(cert["abstention_reasons"], ["ood"])
        self.assertEqual(cert["free_energy"], 99.0)
        result = engine.preflight_verification(card.id)
        self.assertFalse(result["allowed"])
        self.assertIn("Decision Abstention Gate", failing(result))
        runs = []
        self.assertEqual(engine.execute_action(card.id, lambda p: runs.append(1) or {}).status, "failed")
        self.assertEqual(runs, [])

    def test_abstention_from_dict_and_explicit_certificate(self):
        engine = make_engine()
        a = engine.stage_action({"confidence": 0.9, "should_abstain": True}, payload={}, risk_tier="medium")
        b = stage_medium(engine, decision_certificate={"abstained": True, "abstention_reasons": ["energy"]})
        for card in (a, b):
            self.assertIn("Decision Abstention Gate", failing(engine.preflight_verification(card.id)))

    def test_explicit_certificate_cannot_clear_a_derived_abstention(self):
        engine = make_engine()
        card = engine.stage_action(abstained_choice(), decision_certificate={"abstained": False})
        self.assertIs(card.decision_certificate["abstained"], True)

    def test_clearing_the_marker_breaks_the_signature(self):
        engine = make_engine()
        card = engine.stage_action(abstained_choice())
        card.decision_certificate["abstained"] = False
        self.assertIn("Cryptographic Integrity", failing(engine.preflight_verification(card.id)))

    def test_answered_decision_passes_the_gate(self):
        engine = make_engine()
        card = stage_medium(engine)
        result = engine.preflight_verification(card.id)
        self.assertTrue(result["allowed"])
        self.assertIn("Decision Abstention Gate", [c["name"] for c in result["checks"]])

    def test_abstained_escalate_card_fails_the_gate(self):
        engine = make_engine()
        card = engine.stage_action(abstained_choice(), action_type="escalate", payload={})
        self.assertIn("Decision Abstention Gate", failing(engine.preflight_verification(card.id)))
        runs = []
        self.assertEqual(engine.execute_action(card.id, lambda p: runs.append(1) or {}).status, "failed")
        self.assertEqual(runs, [])

    def test_uncoercible_should_abstain_fails_closed(self):
        class Flag:
            def __bool__(self):
                raise ValueError("ambiguous")

        engine = make_engine()
        card = engine.stage_action({"confidence": 0.9, "should_abstain": Flag()}, payload={}, risk_tier="medium")
        self.assertIs(card.decision_certificate["abstained"], True)
        self.assertIn("Decision Abstention Gate", failing(engine.preflight_verification(card.id)))

    def test_should_abstain_is_not_read_under_the_engine_lock(self):
        engine = make_engine()
        holder = {}

        class Result:
            confidence = 0.9

            @property
            def should_abstain(self):
                # Probe the engine lock from another thread (an RLock held here would block it).
                def probe():
                    got = engine._lock.acquire(timeout=1)
                    holder["free"] = got
                    if got:
                        engine._lock.release()

                t = threading.Thread(target=probe)
                t.start()
                t.join(5)
                return False

        engine.stage_action(Result(), payload={}, risk_tier="medium")
        self.assertTrue(holder["free"], "should_abstain was evaluated while the engine lock was held")


class GrantBindingTests(unittest.TestCase):
    """ENG-14: a narrowed grant from preflight binds later execution."""

    def test_denied_preflight_grant_binds_execute(self):
        engine = make_engine()
        card = stage_medium(engine)
        self.assertFalse(engine.preflight_verification(card.id, granted_permissions=["read"])["allowed"])
        runs = []
        self.assertEqual(engine.execute_action(card.id, lambda p: runs.append(1) or {}).status, "failed")
        self.assertEqual(runs, [])

    def test_narrowed_grant_cannot_be_widened_by_later_preflight(self):
        engine = make_engine()
        card = stage_medium(engine)
        engine.preflight_verification(card.id, granted_permissions=["read"])
        self.assertFalse(engine.preflight_verification(card.id)["allowed"])
        self.assertFalse(engine.preflight_verification(card.id, granted_permissions=["execute", "write"])["allowed"])

    def test_execute_accepts_granted_permissions(self):
        engine = make_engine()
        card = stage_medium(engine)
        self.assertEqual(engine.execute_action(card.id, granted_permissions=["read"]).status, "failed")
        ok = stage_medium(engine)
        self.assertEqual(engine.execute_action(ok.id, granted_permissions=["execute", "write"]).status, "executed")

    def test_require_approval_is_opt_in(self):
        engine = make_engine()
        card = stage_medium(engine)
        with self.assertRaises(PermissionError):
            engine.execute_action(card.id, require_approval=True)
        self.assertIn(card.id, engine.staged_cards)
        engine.preflight_verification(card.id)
        self.assertEqual(engine.execute_action(card.id, require_approval=True).status, "executed")


class EscalationTests(unittest.TestCase):
    """ENG-43: low-confidence escalations are accepted."""

    def test_low_confidence_escalate_is_accepted(self):
        engine = make_engine()
        card = engine.stage_action({"confidence": 0.3}, action_type="escalate", payload={})
        self.assertEqual(engine.execute_action(card.id).status, "executed")

    def test_escalate_with_explicit_tier_keeps_the_floor(self):
        engine = make_engine()
        for tier in ("low", "medium", "high"):
            card = engine.stage_action({"confidence": 0.1}, action_type="escalate", payload={}, risk_tier=tier)
            self.assertIs(card.decision_certificate["risk_tier_inferred"], False)
            self.assertIn(f"Confidence Threshold Check ({tier.upper()})",
                          failing(engine.preflight_verification(card.id)))

    def test_caller_cannot_claim_an_inferred_tier(self):
        engine = make_engine()
        card = engine.stage_action({"confidence": 0.1}, action_type="escalate", payload={}, risk_tier="high",
                                   decision_certificate={"risk_tier_inferred": True})
        self.assertIs(card.decision_certificate["risk_tier_inferred"], False)
        self.assertFalse(engine.preflight_verification(card.id)["allowed"])
        unsigned = ActionCard(id="act-esc-1", title="t", action_type="escalate", risk_tier="medium",
                              confidence=0.1, payload={}, decision_certificate={"risk_tier_inferred": True})
        engine.stage_action(unsigned)
        self.assertFalse(engine.preflight_verification(unsigned.id)["allowed"])

    def test_critical_escalation_keeps_the_confidence_floor(self):
        engine = critical_engine()
        card = engine.stage_action({"confidence": 0.3}, action_type="escalate", payload={}, risk_tier="critical",
                                   metadata={"conformal_set": {"is_singleton": True}})
        finish_critical(engine, card)
        self.assertIn("Critical Confidence Safety Gate", failing(engine.preflight_verification(card.id)))

    def test_execute_floor_unchanged(self):
        engine = make_engine()
        card = engine.stage_action({"confidence": 0.3}, payload={}, risk_tier="medium")
        self.assertEqual(engine.execute_action(card.id).status, "failed")


if __name__ == "__main__":
    unittest.main()
