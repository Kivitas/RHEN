"""Task 13: rhen/rhen.py split into abstention, primitives, latent_search,
result_builders and latent_ops. ``rhen.rhen`` must keep every name, as the same
object, and patches of ``rhen.rhen.X`` must still reach the moved code."""

import ast
import logging
import pathlib

import pytest
import torch

import rhen
import rhen.abstention as abstention
import rhen.latent_ops as latent_ops
import rhen.latent_search as latent_search
import rhen.primitives as primitives
import rhen.result_builders as result_builders
import rhen.rhen as R

#: name -> module it now lives in. Frozen: removing a name breaks users.
MOVED = {
    abstention: [
        "ANSWER", "ABSTAIN", "NEED_CLARIFICATION", "AbstentionVerdict", "GeometricAbstentionGate",
        "_affine_min_norm_weights", "_min_norm_point", "_json_safe", "_strict_json_dumps",
        "_restore_nonfinite", "_restore_nonfinite_fields", "_leaf_value_types", "_is_numeric_field",
        "_NONFINITE_TO_JSON", "_JSON_TO_NONFINITE",
    ],
    primitives: [
        "ResultBase", "SCHEMA_MUTATION_TYPES", "SchemaMutation", "LatentRolloutResult",
        "LatentSearchResult", "Noul", "NoulResult", "Choice", "ChoiceResult", "JointChoice",
        "JointChoiceResult", "MultiChoice", "MultiChoiceResult", "Range", "RangeResult",
        "Extract", "ExtractResult", "Score", "ScoreResult", "Cascade", "CascadeResult",
        "_robust_serialize_value", "_stable_seed", "_require_unique_options",
    ],
    latent_search: ["LatentSearchEngine"],
    result_builders: [
        "_ResultContext", "_forced_abstain", "_raw_temperature", "_raw_probabilities",
        "_build_noul_result", "_build_choice_result", "_build_score_result",
        "_build_multichoice_result", "_build_range_result", "_build_extract_result",
        "_RESULT_BUILDERS", "_LEAF_PRIMITIVES", "_build_result", "_stage_context_value",
        "_assemble_cascade_result", "_flatten_questions", "_assemble_plan",
        "_check_packed_matches", "_primitive_from_branch", "_primitive_kind",
        "_schema_mutation_from_raw",
    ],
    latent_ops: ["LatentOpsMixin"],
}

#: Names that must stay defined in rhen.rhen itself (they read rhen.rhen globals).
KEPT = [
    "RhenEngine", "AdvancedRhenEngine", "RhenAbstentionError", "_DEFAULT_ENGINE",
    "get_default_engine", "reset_default_engine", "decide", "evaluate",
    "_model_inference_lock", "_MODEL_LOCKS", "_gate_keywords",
]

#: Names rhen.rhen imports from other rhen modules and must keep exposing.
REIMPORTED = {
    "ConformalPredictionEngine": "rhen.meta_cognitive_monitor",
    "EnergyOODDetector": "rhen.meta_cognitive_monitor",
    "PackedRhenSequence": "rhen.rhen_packer",
    "get_rhen_packer": "rhen.rhen_packer",
    "_robust_serialize_value": "rhen.agent_tools",
}


@pytest.mark.parametrize(
    "module,name", [(m, n) for m, names in MOVED.items() for n in names], ids=lambda x: getattr(x, "__name__", x)
)
def test_moved_name_is_reexported_as_the_same_object(module, name):
    assert name in vars(R)
    assert getattr(R, name) is getattr(module, name)


@pytest.mark.parametrize("name", KEPT)
def test_kept_names_still_in_rhen_rhen(name):
    assert name in vars(R)


@pytest.mark.parametrize("name,home", sorted(REIMPORTED.items()))
def test_reimported_names_are_the_home_objects(name, home):
    import importlib

    assert getattr(R, name) is getattr(importlib.import_module(home), name)


def test_robust_serialize_value_has_one_definition():
    from rhen import agent_tools

    assert primitives._robust_serialize_value is agent_tools._robust_serialize_value
    assert R._robust_serialize_value is agent_tools._robust_serialize_value


def test_rhen_rhen_is_a_plain_module():
    import types

    assert type(R) is types.ModuleType


def test_extract_conformal_and_energy_reads_engine_state_lazily():
    # Values present in the raw branch are used as is; the engine's conformal engine
    # and OOD detector are not consulted, so a bare engine works.
    engine = R.RhenEngine.__new__(R.RhenEngine)
    assert engine._extract_conformal_and_energy({"conformal_set": {"a": 1}, "free_energy": 1.0}) == ({"a": 1}, 1.0)


def test_engine_classes_stay_in_rhen_rhen():
    for name in ("RhenEngine", "AdvancedRhenEngine", "RhenAbstentionError", "decide", "get_default_engine"):
        assert getattr(R, name).__module__ == "rhen.rhen"
    assert issubclass(R.RhenEngine, latent_ops.LatentOpsMixin)


def test_package_exports_point_at_the_same_objects():
    for name in ("RhenEngine", "ChoiceResult", "GeometricAbstentionGate", "LatentSearchEngine", "decide"):
        assert getattr(rhen, name) is getattr(R, name)


def test_patched_latent_search_engine_on_rhen_rhen_is_used_by_the_mixin(monkeypatch):
    calls = []

    class _Spy(R.LatentSearchEngine):
        def __init__(self, **kw):
            calls.append(kw)
            super().__init__(**kw)

    monkeypatch.setattr(R, "LatentSearchEngine", _Spy)
    engine = R.RhenEngine.__new__(R.RhenEngine)
    engine.device = torch.device("cpu")
    res = engine._latent_search_from_repr("s", "q", ["a", "b"], torch.ones(8), beam_width=2, max_depth=1)
    assert calls and isinstance(res, R.LatentSearchResult)


def test_patched_packer_factory_on_rhen_rhen_is_used_by_the_mixin(monkeypatch):
    marker = object()
    monkeypatch.setattr(R, "get_rhen_packer", lambda tok: marker)
    engine = R.RhenEngine.__new__(R.RhenEngine)
    engine.packer = None
    engine.tokenizer = None
    assert engine._engine_packer() is marker


def test_model_lock_map_is_one_object():
    assert R._MODEL_LOCKS is vars(R)["_MODEL_LOCKS"]
    for mod in MOVED:
        assert "_MODEL_LOCKS" not in vars(mod)


def test_latent_search_logger_keeps_historical_name():
    assert latent_search.logger is logging.getLogger("rhen.rhen")


def test_split_modules_do_not_import_rhen_rhen():
    root = pathlib.Path(R.__file__).parent
    for name in ("abstention", "primitives", "latent_search", "result_builders", "latent_ops", "joint_choice"):
        tree = ast.parse((root / f"{name}.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not (node.level == 1 and node.module == "rhen"), name
                assert node.module != "rhen.rhen", name


def test_extractors_still_work_without_init():
    engine = R.RhenEngine.__new__(R.RhenEngine)
    logits = [0.0] * len(R.SCHEMA_MUTATION_TYPES)
    logits[2] = 5.0
    sm = engine._extract_schema_mutation({"schema_logits": logits}, "q")
    assert sm.mutation_type == R.SCHEMA_MUTATION_TYPES[2]


def test_action_store_and_certificate_are_package_exports():
    from rhen import agent_tools

    for name in ("ExecutedIdStore", "InMemoryExecutedIdStore", "build_decision_certificate"):
        assert getattr(rhen, name) is getattr(agent_tools, name)
        assert name in rhen.__all__
    store = rhen.InMemoryExecutedIdStore()
    assert isinstance(store, rhen.ExecutedIdStore)
    assert not store.seen("x")
    store.add("x")
    assert store.seen("x")


def test_deleting_a_reexport_on_rhen_rhen_leaves_the_gate_working(monkeypatch):
    monkeypatch.delattr(R, "_min_norm_point")
    monkeypatch.undo()
    assert abstention._min_norm_point is R._min_norm_point
    d = R.GeometricAbstentionGate().convex_hull_distance([[1.0, 0.0], [0.0, 1.0]], [0.5, 0.5])
    assert d <= 0
