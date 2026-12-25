"""Overhaul Task 2: Merkle ledger and verifier hardening (ENG-01 ledger part, ENG-11, ENG-12,
ENG-13, incremental Merkle append)."""

import copy
import sys
import threading
import time
import unittest

from rhen.agent_tools import (
    ActionStagingEngine,
    BFTConsensusEngine,
    MerkleActionLedger,
    MerkleInclusionPath,
)

KEY = b"k" * 32


def make_engine(**kwargs):
    kwargs.setdefault("secret_key", KEY)
    return ActionStagingEngine(**kwargs)


def stage_medium(engine, confidence=0.9, **kwargs):
    return engine.stage_action({"confidence": confidence}, payload={"op": "x"}, risk_tier="medium", **kwargs)


def signed_cards(count):
    engine = make_engine()
    return [stage_medium(engine) for _ in range(count)]


def ledger_with(count, cards=None):
    cards = cards if cards is not None else signed_cards(count)
    ledger = MerkleActionLedger()
    for card in cards[:count]:
        ledger.record_event(card, "stage")
    return ledger


def honest_path_from(levels, level, index):
    """Sibling path for the node at ``levels[level][index]``, built the way the ledger builds one."""
    path = []
    idx = index
    for nodes in levels[level:-1]:
        if idx % 2 == 0:
            if idx + 1 < len(nodes):
                path.append({"hash": nodes[idx + 1], "direction": "right"})
        else:
            path.append({"hash": nodes[idx - 1], "direction": "left"})
        idx //= 2
    return path


def full_rebuild_levels(leaves):
    probe = MerkleActionLedger()
    probe.leaves = list(leaves)
    probe._rebuild_tree()
    return probe.tree_levels


class InteriorNodesAndLeafIndex(unittest.TestCase):
    """ENG-11: the verifier must bind the path shape to a real leaf position."""

    CARDS = signed_cards(9)

    def test_no_interior_node_verifies_as_a_leaf(self):
        for count in range(1, 10):
            ledger = ledger_with(count, self.CARDS)
            root = ledger.get_merkle_root()
            leaves = set(ledger.leaves)
            levels = ledger.tree_levels
            for level in range(1, len(levels)):
                for index, node in enumerate(levels[level]):
                    if node in leaves:
                        continue  # a promoted leaf is the leaf itself
                    path = honest_path_from(levels, level, index)
                    self.assertFalse(
                        ledger.verify_inclusion_proof(node, path, root, leaf_count=count),
                        f"interior node level={level} index={index} n={count} verified",
                    )
                    for claimed in range(count):
                        bundle = {"proof": path, "leaf_count": count, "leaf_index": claimed}
                        self.assertFalse(ledger.verify_inclusion_proof(node, bundle, root), (count, level, claimed))

    def test_top_node_with_empty_path_is_refused(self):
        for count in range(2, 10):
            ledger = ledger_with(count, self.CARDS)
            top = ledger.tree_levels[-1][0]
            self.assertFalse(ledger.verify_inclusion_proof(top, [], ledger.get_merkle_root(), leaf_count=count))

    def test_no_wrong_leaf_index_verifies(self):
        for count in range(1, 10):
            ledger = ledger_with(count, self.CARDS)
            root = ledger.get_merkle_root()
            for index in range(count):
                bundle = ledger.generate_inclusion_proof(index)
                leaf = bundle["leaf_hash"]
                self.assertTrue(ledger.verify_inclusion_proof(leaf, bundle, root))
                self.assertTrue(ledger.verify_inclusion_proof(leaf, bundle, root, leaf_index=index))
                for wrong in list(range(count)) + [-1, count, True]:
                    if wrong is not True and wrong == index:
                        continue
                    forged = dict(bundle, leaf_index=wrong)
                    self.assertFalse(ledger.verify_inclusion_proof(leaf, forged, root), (count, index, wrong))
                    self.assertFalse(
                        ledger.verify_inclusion_proof(leaf, bundle["proof"], root, leaf_index=wrong),
                        (count, index, wrong),
                    )

    def test_path_carries_its_leaf_index(self):
        ledger = ledger_with(5, self.CARDS)
        root = ledger.get_merkle_root()
        bundle = ledger.generate_inclusion_proof(3)
        path = bundle["proof"]
        self.assertIsInstance(path, MerkleInclusionPath)
        self.assertEqual(path.leaf_index, 3)
        self.assertTrue(ledger.verify_inclusion_proof(bundle["leaf_hash"], path, root))
        forged = MerkleInclusionPath(list(path), leaf_count=5, leaf_index=1)
        self.assertFalse(ledger.verify_inclusion_proof(bundle["leaf_hash"], forged, root))

    def test_conflicting_leaf_counts_are_refused(self):
        ledger = ledger_with(4, self.CARDS)
        bundle = ledger.generate_inclusion_proof(0)
        self.assertFalse(
            ledger.verify_inclusion_proof(bundle["leaf_hash"], bundle, ledger.get_merkle_root(), leaf_count=5)
        )

    def test_verify_card_inclusion_recomputes_the_leaf(self):
        cards = signed_cards(3)
        ledger = ledger_with(3, cards)
        root = ledger.get_merkle_root()
        bundle = ledger.generate_inclusion_proof(1)
        self.assertTrue(ledger.verify_card_inclusion(cards[1], "stage", bundle, root))
        self.assertFalse(ledger.verify_card_inclusion(cards[1], "approve", bundle, root))
        self.assertFalse(ledger.verify_card_inclusion(cards[0], "stage", bundle, root))
        tampered = copy.deepcopy(cards[1])
        tampered.risk_tier = "low"
        self.assertFalse(ledger.verify_card_inclusion(tampered, "stage", bundle, root))
        self.assertFalse(ledger.verify_card_inclusion(object(), "stage", bundle, root))

    def test_verify_card_inclusion_accepts_the_recorded_status(self):
        engine = make_engine()
        card = stage_medium(engine)
        engine.execute_action(card.id)
        ledger = engine.merkle_ledger
        root = ledger.get_merkle_root()
        stage_proof = ledger.generate_inclusion_proof(0)
        self.assertFalse(ledger.verify_card_inclusion(card, "stage", stage_proof, root))
        self.assertTrue(ledger.verify_card_inclusion(card, "stage", stage_proof, root, status="staged"))
        exec_proof = ledger.generate_inclusion_proof(1)
        self.assertTrue(ledger.verify_card_inclusion(card, "execute", exec_proof, root))


class SurrogateInputs(unittest.TestCase):
    """ENG-12: "never raises" verifiers must return False on lone surrogates."""

    def test_inclusion_proof_with_surrogates(self):
        ledger = ledger_with(4)
        root = ledger.get_merkle_root()
        bundle = ledger.generate_inclusion_proof(1)
        leaf = bundle["leaf_hash"]
        self.assertFalse(ledger.verify_inclusion_proof(leaf, bundle, "\ud800"))
        self.assertFalse(ledger.verify_inclusion_proof(leaf, bundle, "\ud800" * 64))
        self.assertFalse(ledger.verify_inclusion_proof("\ud800" * 64, bundle, root))
        bad = [dict(step, hash="\ud800" * 64) for step in bundle["proof"]]
        self.assertFalse(ledger.verify_inclusion_proof(leaf, bad, root, leaf_count=4))
        bad_dir = [dict(step, direction="\ud800") for step in bundle["proof"]]
        self.assertFalse(ledger.verify_inclusion_proof(leaf, bad_dir, root, leaf_count=4))

    def test_action_digest_with_surrogate_signature(self):
        engine = make_engine()
        card = stage_medium(engine)
        card.signature = "\ud800"
        self.assertFalse(engine.verify_action_digest(card))
        verified, _ = engine.verify_action(card)
        self.assertFalse(verified)

    def test_quorum_with_surrogate_ballot_signature(self):
        engine = make_engine()
        card = stage_medium(engine)
        bft = BFTConsensusEngine()
        bft.register_agent("a", KEY)
        ballot = {"card_id": card.id, "voter_agent_id": "a", "vote": True, "signature": "\ud800"}
        result = bft.evaluate_quorum(card, [ballot])
        self.assertFalse(result["approved"])
        self.assertEqual(result["valid_count"], 0)

    def test_preflight_survives_a_surrogate_ballot(self):
        engine = make_engine(registered_bft_agents={"a": KEY})
        card = stage_medium(engine)
        ballot = {"card_id": card.id, "voter_agent_id": "a", "vote": True, "signature": "\ud800"}
        result = engine.preflight_verification(card.id, ballots=[ballot])
        self.assertIn("allowed", result)

    def test_cosigner_digest_with_surrogate_signature(self):
        engine = make_engine()
        engine.register_cosigner_agent("s", b"cosigner-key-0123456789")
        card = stage_medium(engine)
        card.cosigner_agent_id = "s"
        card.cosigner_signature = "\ud800"
        self.assertFalse(engine.verify_cosigner_digest(card))


class BypassNeedsALedgerRecord(unittest.TestCase):
    """ENG-13: the executor must not run when the execute event cannot be recorded."""

    def _assert_refused_before_executor(self, engine, card, **kwargs):
        runs = []
        events_before = list(engine.merkle_ledger.events)
        with self.assertRaises(ValueError):
            engine.execute_action(card.id, lambda payload: runs.append(1) or {}, **kwargs)
        self.assertEqual(runs, [], "executor ran although the ledger could not record the event")
        self.assertEqual(engine.merkle_ledger.events, events_before)
        self.assertIn(card.id, engine.staged_cards, "a refused card stays staged")
        self.assertFalse(engine.executed_id_store.seen(card.id), "a refused card is not consumed")

    def test_unsigned_card_with_bypass(self):
        engine = make_engine()
        card = stage_medium(engine)
        card.signature = None
        self._assert_refused_before_executor(engine, card, bypass_verification=True)

    def test_unsigned_card_without_bypass(self):
        engine = make_engine()
        card = stage_medium(engine)
        card.signature = ""
        self._assert_refused_before_executor(engine, card)

    def test_non_numeric_timestamp_with_bypass(self):
        engine = make_engine()
        card = stage_medium(engine)
        card.timestamp = "yesterday"
        self._assert_refused_before_executor(engine, card, bypass_verification=True)

    def test_recordable_bypass_still_executes(self):
        engine = make_engine()
        card = stage_medium(engine, confidence=0.10)
        runs = []
        result = engine.execute_action(card.id, lambda payload: runs.append(1) or {}, bypass_verification=True)
        self.assertEqual(runs, [1])
        self.assertEqual(result.status, "executed")
        self.assertEqual(engine.merkle_ledger.events, ["stage", "execute"])


class IncrementalAppend(unittest.TestCase):
    """Improvement 1: appending updates only the right edge of the tree."""

    def test_levels_match_a_full_rebuild_for_every_size(self):
        card = signed_cards(1)[0]
        ledger = MerkleActionLedger()
        for count in range(1, 301):
            ledger.record_event(card, ("stage", "approve", "execute", "reject")[count % 4])
            self.assertEqual(ledger.tree_levels, full_rebuild_levels(ledger.leaves), count)

    def test_proofs_verify_after_incremental_appends(self):
        cards = signed_cards(1)
        ledger = MerkleActionLedger()
        for count in range(1, 40):
            ledger.record_event(cards[0], "stage")
            root = ledger.get_merkle_root()
            for index in range(count):
                bundle = ledger.generate_inclusion_proof(index)
                self.assertTrue(ledger.verify_inclusion_proof(bundle["leaf_hash"], bundle, root), (count, index))

    def test_four_thousand_appends_are_fast(self):
        card = signed_cards(1)[0]
        ledger = MerkleActionLedger()
        start = time.perf_counter()
        for _ in range(4000):
            ledger.record_event(card, "stage")
        elapsed = time.perf_counter() - start
        self.assertLess(elapsed, 1.0, f"4000 appends took {elapsed:.2f} s")
        self.assertEqual(ledger.tree_levels, full_rebuild_levels(ledger.leaves))

    def test_externally_edited_leaves_trigger_a_full_rebuild(self):
        card = signed_cards(1)[0]
        ledger = MerkleActionLedger()
        for _ in range(5):
            ledger.record_event(card, "stage")
        ledger.leaves.append(MerkleActionLedger._leaf_hash(b"external"))
        ledger.record_event(card, "approve")
        self.assertEqual(ledger.tree_levels, full_rebuild_levels(ledger.leaves))


class ConcurrentAppends(unittest.TestCase):
    """ENG-01 remainder: the ledger has its own lock around appends and tree updates."""

    def test_concurrent_record_event(self):
        card = signed_cards(1)[0]
        ledger = MerkleActionLedger()
        threads, per_thread = 8, 150
        barrier = threading.Barrier(threads)
        records, errors = [], []
        records_lock = threading.Lock()
        old_interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)

        def worker():
            try:
                barrier.wait()
                local = [ledger.record_event(card, "stage") for _ in range(per_thread)]
                with records_lock:
                    records.extend(local)
            except Exception as exc:  # pragma: no cover - reported below
                errors.append(exc)

        try:
            pool = [threading.Thread(target=worker) for _ in range(threads)]
            for thread in pool:
                thread.start()
            for thread in pool:
                thread.join()
        finally:
            sys.setswitchinterval(old_interval)

        total = threads * per_thread
        self.assertEqual(errors, [])
        self.assertEqual(len(ledger.leaves), total)
        self.assertEqual(len(ledger.events), total)
        self.assertEqual(len(ledger.cards), total)
        self.assertEqual(sorted(r["leaf_index"] for r in records), list(range(total)))
        for record in records:
            self.assertEqual(ledger.leaves[record["leaf_index"]], record["leaf_hash"])
        self.assertEqual(ledger.tree_levels, full_rebuild_levels(ledger.leaves))

    def test_ledger_lock_is_its_own(self):
        engine = make_engine()
        ledger = engine.merkle_ledger
        self.assertTrue(hasattr(ledger, "_lock"))
        self.assertIsNot(ledger._lock, engine._lock)
        # Re-entrant: a subclass may call record_event from within the lock.
        with ledger._lock:
            ledger.record_event(stage_medium(engine), "approve")

    def test_ledger_still_copies_and_pickles(self):
        import pickle

        ledger = ledger_with(3)
        for clone in (copy.deepcopy(ledger), pickle.loads(pickle.dumps(ledger))):
            self.assertEqual(clone.get_merkle_root(), ledger.get_merkle_root())
            self.assertIsNot(clone._lock, ledger._lock)
            clone.record_event(clone.cards[0], "approve")
            self.assertEqual(clone.tree_levels, full_rebuild_levels(clone.leaves))


if __name__ == "__main__":
    unittest.main()
