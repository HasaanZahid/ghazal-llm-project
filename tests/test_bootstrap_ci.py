"""Per-couplet values and intervals in bootstrap_ci."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eval.bootstrap_ci import couplet_values, interval  # noqa: E402

ROW = {"in_meter": [True, False], "similarity": [1.0, 0.8], "radif": "نہیں کہ تم سے کہیں",
       "radif_ok": True, "qafia_ok": False, "full_form": False}


def test_couplet_values_average_the_two_misras():
    values = couplet_values(ROW)
    assert values["meter_acc"] == 0.5
    assert values["couplet_meter"] == 0.0
    assert math.isclose(values["similarity"], 0.9)
    assert values["radif"] == 1.0 and values["qafia"] == 0.0


def test_prompt_without_radif_is_left_out_of_the_radif_rate():
    assert math.isnan(couplet_values(ROW | {"radif": "", "radif_ok": True})["radif"])


def test_interval_covers_the_middle_95_percent():
    low, high = interval(np.arange(1001, dtype=float))
    assert math.isclose(low, 25.0) and math.isclose(high, 975.0)
