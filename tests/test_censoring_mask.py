"""The censoring mask on the fitted channel's own stamps is an exact per-sample lookup.

The bracketing rule (a time between two samples is censored only when both are) read
an exact stamp as bracketed by the sample BEFORE it, so the first sample of every
censored stretch, and every isolated censored sample, came out unmasked: flags at
5, 10, 11, 12 and 30 gave a mask at 11 and 12 only.
"""

from __future__ import annotations

import numpy as np
import pytest

from tcat_kinetics import data


def _document(flag_column="co2_censored"):
    return {"dataset_id": "synthetic", "channels": {"co2_frac": {"censoring": {
        "kind": "left", "flag_column": flag_column, "lower_bound": 0.0}}}}


def _table(n=40):
    stamps = 0.1 + 0.3 * np.arange(n)
    flags = np.zeros(n)
    flags[[5, 10, 11, 12, 30]] = 1.0
    return {"co2_time_s": stamps, "co2_frac": np.ones(n), "co2_censored": flags}, stamps


def test_isolated_and_leading_censored_samples_are_masked_at_their_own_stamps():
    table, stamps = _table()
    mask, bound = data._censoring_for(_document(), table, "CO2", stamps)
    assert np.flatnonzero(mask).tolist() == [5, 10, 11, 12, 30]
    assert bound == 0.0


def test_a_time_between_samples_is_censored_only_when_both_neighbours_are():
    table, stamps = _table()
    between = 0.5 * (stamps[:-1] + stamps[1:])
    mask, _ = data._censoring_for(_document(), table, "CO2", between)
    assert np.flatnonzero(mask).tolist() == [10, 11]


def test_the_bed_refuses_a_censoring_declaration_whose_flag_column_is_missing():
    table, _ = _table()
    with pytest.raises(ValueError, match="flag column 'missing'"):
        data.axial_censoring(_document("missing"), table, "CO2")


def test_the_physical_scale_is_computed_without_importing_jax():
    """A data spoke simulating records imports `tcat_kinetics.scale` alone."""
    import subprocess
    import sys

    code = ("import sys, tcat_kinetics.scale as s; "
            "s.physical_log10_scale(0.005, 4.0, 100.0); print('jax' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
