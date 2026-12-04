"""A tool rebuilding a fit's problem reads the scale box the fit RECORDED.

Since the fitter centres the scale box on the record's physical value, the fixed
default box is the fitter's box only for a record that states none; a profile walk
or a design prior built in the default box would sit in a box the fit never used.
"""

from __future__ import annotations

import pytest

from tcat_kinetics.scale import LOG10_SCALE_BOUNDS, fitted_scale_box, scale_box


def test_the_recorded_bounds_are_the_box():
    assert fitted_scale_box({"policy": "fitted", "bounds": [-3.0, 1.5]}) == (-3.0, 1.5)


def test_a_policy_with_a_physical_value_and_no_bounds_is_centred_on_it():
    assert fitted_scale_box({"policy": "fitted", "physical_log10_scale": 0.5}) == scale_box(0.5)
    assert fitted_scale_box({"physical_log10_scale": 0.5}) != LOG10_SCALE_BOUNDS


def test_a_report_without_a_scale_policy_reads_the_default_box():
    assert fitted_scale_box(None) == LOG10_SCALE_BOUNDS
    assert fitted_scale_box({}) == LOG10_SCALE_BOUNDS


def test_recorded_bounds_that_are_not_an_interval_are_refused_by_name():
    with pytest.raises(ValueError, match="scale_policy.bounds"):
        fitted_scale_box({"bounds": [1.0, 1.0]})
