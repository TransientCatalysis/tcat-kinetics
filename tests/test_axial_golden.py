"""The axially dispersed bed, tested on an INVENTED problem that ships with the repository.

The bed's other tests compare against an external reference trajectory that is not
distributed here (`test_axial.py`), so without these the bed would have no running
test outside one private campaign. Everything in the problem is made up and labelled
so (`make_axial_golden.py`): bed, flows, inlet and constants.

Three claims. The default bed solver reproduces its recorded outlet bit for bit (on
the recording platform), so a library change that moves the bed is seen. The
error-controlled solver integrates the SAME semi-discrete equations, so the two agree
to within the fixed-step scheme's first-order error -- and the gap closes as the
step is halved, which is what first order means. And the error-controlled solver's
certificate means what every other certificate means: zero for a finished solve,
+inf for a failed one, with rejected steps reported apart.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import make_axial_golden as g                                       # noqa: E402

GOLDEN = HERE / "fixtures" / "golden_axial_synthetic.npz"

#: The fixed-step bed's largest outlet gap to Kvaerno5 at rtol 1e-6, as a fraction of
#: each channel's range, on the invented problem at the golden's 8 ms step. Measured
#: below 0.02 on every channel; the band leaves room for platform rounding only.
FIRST_ORDER_GAP = 0.03


@pytest.fixture(scope="module")
def golden():
    with np.load(GOLDEN) as z:
        return json.loads(str(z["meta"])), np.asarray(z["outlet"])


def test_the_axial_golden_was_recorded_by_the_running_kinetics_source(golden):
    from tcat_data.spoke import normalised_source_digest
    from tcat_tool.sdk.identity import package_dir

    meta, _ = golden
    running = normalised_source_digest(package_dir("tcat_kinetics"))[0]
    assert meta["kinetics_digest"] == running, (
        f"axial golden recorded at tcat_kinetics {meta['kinetics_digest'][:8]}, running "
        f"{running[:8]}: regenerate tests/fixtures/golden_axial_synthetic.npz in the same "
        "commit (tests/make_axial_golden.py) and say whether the arrays moved.")


def test_the_default_bed_solver_reproduces_the_golden(golden):
    meta, sample = golden
    outlet, certificate = g.outlet_and_certificate("backward-euler-damped")
    assert outlet.shape[0] == meta["n_grid"]
    assert certificate < 1e-6, f"the invented problem is not a solution: {certificate:.2e}"
    if meta["platform"] == f"{platform.system()}-{platform.machine()}":
        np.testing.assert_array_equal(outlet[::meta["sample_stride"]], sample)
        assert hashlib.sha256(outlet.tobytes()).hexdigest() == meta["sha256"]
        assert certificate == meta["certificate"]
    else:
        np.testing.assert_allclose(outlet[::meta["sample_stride"]], sample,
                                   rtol=1e-12, atol=1e-15)


def test_the_error_controlled_bed_agrees_within_the_fixed_step_schemes_first_order_error():
    pytest.importorskip("diffrax")
    fixed, _ = g.outlet_and_certificate("backward-euler-damped")
    adaptive, certificate = g.outlet_and_certificate("kvaerno5-diffrax")
    assert certificate == 0.0
    span = fixed.max(axis=0) - fixed.min(axis=0)
    gap = np.abs(fixed - adaptive).max(axis=0) / span
    assert (gap < FIRST_ORDER_GAP).all(), gap


def test_halving_the_step_closes_the_gap_to_the_error_controlled_bed(monkeypatch):
    """First order in dt: the fixed-step bed's gap to Kvaerno5 falls by about two
    when the step halves (measured 2-4.6x per channel); a gap that did not move
    would say the two integrate different equations."""
    pytest.importorskip("diffrax")
    gaps = []
    for dt in (0.008, 0.004):
        monkeypatch.setattr(g, "DT", dt)
        fixed, _ = g.outlet_and_certificate("backward-euler-damped")
        adaptive, _ = g.outlet_and_certificate("kvaerno5-diffrax")
        gaps.append(np.abs(fixed - adaptive).max(axis=0) / (fixed.max(axis=0) - fixed.min(axis=0)))
    assert (gaps[0] / gaps[1] > 1.5).all(), gaps


def test_the_error_controlled_certificate_is_zero_or_infinite_with_rejected_steps_apart():
    """The certificate slot used to carry the REJECTED-step count, which a reader
    gating on 1e-6 read as a non-solution whenever the controller redid a step."""
    pytest.importorskip("diffrax")
    from tcat_kinetics import adaptive

    mech, bed, grid, operators, k, inlet, theta0, c0, reactor = g.problem()
    integrate, outlet = adaptive.compile_kvaerno5_integrator(
        mech, bed, grid, operators, rtol=1e-6, velocity=reactor["velocity"],
        rate_basis=reactor["rate_basis"])
    _gas, _theta, certificate = integrate(k, inlet, theta0, c0)
    assert float(certificate) == 0.0
    rejected = float(outlet.rejected_steps(k, inlet, theta0, c0))
    assert np.isfinite(rejected) and rejected >= 0.0

    _i, starved = adaptive.compile_kvaerno5_integrator(
        mech, bed, grid, operators, rtol=1e-6, velocity=reactor["velocity"],
        rate_basis=reactor["rate_basis"], max_steps=5)
    _conc, failed = starved.with_certificate(k, inlet, theta0, c0)
    assert float(failed) == np.inf


def test_the_bed_refuses_a_constant_vector_of_the_wrong_length():
    from tcat_kinetics import axial as ax

    mech, bed, grid, operators, k, inlet, theta0, c0, reactor = g.problem()
    integrate, outlet = ax.compile_axial_integrator(
        mech, bed, grid, operators, velocity=reactor["velocity"],
        rate_basis=reactor["rate_basis"])
    with pytest.raises(ValueError, match="slots"):
        outlet.with_certificate(k[:-1], inlet, theta0, c0)


def test_a_grid_that_names_no_outlet_closure_is_the_conservative_one():
    """A specification that wants the reference's non-conservative last cell says
    `outlet: psu`; one that says nothing gets the closure that conserves mass."""
    from tcat_kinetics import axial as ax

    assert ax.AxialGrid().outlet == "convective"
    assert ax.DEFAULT_OUTLET == "convective"


def test_an_error_controlled_solver_without_diffrax_is_refused_with_the_install_line(monkeypatch):
    from tcat_kinetics import integrate as it

    monkeypatch.setitem(sys.modules, "diffrax", None)
    with pytest.raises(ValueError, match=r"pip install 'tcat-kinetics\[adaptive\]'"):
        it.import_diffrax(it.KVAERNO3_SOLVER)
    mech = g.problem()[0]
    with pytest.raises(ValueError, match="kvaerno3-diffrax-rtol1e-3' needs diffrax"):
        it._compile_integrator(mech, it.KVAERNO3_SOLVER)
