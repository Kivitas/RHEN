"""Regression tests for the non-finite restore on PEP 604 unions (Task 14 review).

``_restore_nonfinite_fields`` must restore ``Infinity``/``NaN`` strings for
``float | None`` fields, not only for ``Optional[float]`` or bare ``float``.
Before the fix, ``types.UnionType`` carried no ``__origin__``, so the field was
treated as non-numeric and the sentinel string was left in place.
"""

import json
import math
import unittest
from dataclasses import dataclass
from typing import Optional

from rhen.abstention import _is_numeric_field, _json_safe, _leaf_value_types, _restore_nonfinite_fields


@dataclass
class _PepUnionRecord:
    score: float | None = None
    count: int | None = None
    label: str | None = None


@dataclass
class _OptionalRecord:
    score: Optional[float] = None


class PepUnionNonfiniteRestoreTests(unittest.TestCase):
    def _roundtrip(self, cls, record):
        return _restore_nonfinite_fields(cls, json.loads(json.dumps(_json_safe(record), allow_nan=False)))

    def test_pep604_optional_float_restores_infinity(self):
        out = self._roundtrip(_PepUnionRecord, {"score": math.inf, "count": 3, "label": "x"})
        self.assertEqual(out["score"], math.inf)
        self.assertEqual(out["count"], 3)
        self.assertEqual(out["label"], "x")

    def test_pep604_optional_float_restores_negative_infinity_and_nan(self):
        out = self._roundtrip(_PepUnionRecord, {"score": -math.inf})
        self.assertEqual(out["score"], -math.inf)
        out = self._roundtrip(_PepUnionRecord, {"score": math.nan})
        self.assertTrue(math.isnan(out["score"]))

    def test_pep604_optional_float_field_is_numeric(self):
        field = _PepUnionRecord.__dataclass_fields__["score"]
        self.assertTrue(_is_numeric_field(field))

    def test_text_field_still_keeps_nan_string(self):
        out = self._roundtrip(_PepUnionRecord, {"label": "NaN"})
        self.assertEqual(out["label"], "NaN")

    def test_typing_optional_still_restores(self):
        out = self._roundtrip(_OptionalRecord, {"score": math.inf})
        self.assertEqual(out["score"], math.inf)

    def test_leaf_types_for_union_annotations(self):
        self.assertEqual(_leaf_value_types(float | None), [float, type(None)])
        self.assertEqual(_leaf_value_types(Optional[float]), [float, type(None)])
        self.assertEqual(_leaf_value_types(dict[str, float | None]), [float, type(None)])
        self.assertEqual(_leaf_value_types(float), [float])


if __name__ == "__main__":
    unittest.main()
