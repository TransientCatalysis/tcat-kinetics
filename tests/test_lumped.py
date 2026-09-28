"""A step lumped through a quasi-equilibrated intermediate: the rate law, and the limit.

With S4 (`CO* + O* <=> CO2* + *`) at equilibrium and S5 (`CO2* -> CO2 + *`) slow,
theta_CO2* = K4 theta_CO theta_O / theta_* and the CO2 rate is k5 K4 theta_CO theta_O /
theta_*. The limit K4 -> 0, k5 -> inf at fixed product removes CO2* and leaves ONE step
`CO* + O* -> CO2 + 2 *` whose forward rate carries theta_* to the power -1 -- one site
released in the equilibrium before the slow step. That exponent is what
`rate_law.site_exponent` declares, and these tests hold the lumped mechanism to being that
limit of the equilibrated parent, on the gradientless path.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from tcat_kinetics import integrate as it
from tcat_kinetics import mechanism as mech_mod

SPECS = Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples"
PARENT = SPECS / "model-spec-co-ox-reversible-full.json"

pytestmark = pytest.mark.skipif(not PARENT.exists(), reason="spec examples not generated")

LOG10_K = {"k1": 3.4, "k_1": 0.6, "k2": -0.3, "k_2": -3.0, "k3": 0.2, "k_3": 5.0,
           "k4": 4.0, "k_4": 4.5, "k5": 3.0, "k_5": -6.0}
DT = 0.05


def _switching_gas(n=1201):
    co = 0.01 + 0.004 * np.sign(np.sin(np.arange(n) * 0.05))
    return jnp.asarray(np.column_stack([co, np.full(n, 0.19), np.full(n, 0.001)]))


def _equilibrated_parent():
    """The rung-2 shape: S4 equilibrated, S5 irreversible, everything else reversible."""
    doc = json.loads(PARENT.read_text("utf-8"))
    doc["mechanism"]["steps"][3]["constraint"] = {"kind": "equilibrated"}
    doc["mechanism"]["steps"][4]["reversible"] = False
    doc["free_parameters"] = [p for p in doc["free_parameters"] if p["name"] != "k_5"]
    return doc


def _lumped_child():
    doc = json.loads(PARENT.read_text("utf-8"))
    doc["mechanism"]["steps"][3] = {"equation": "CO* + O* -> CO2 + 2 *", "reversible": False,
                                    "name": "S4+S5 lumped", "rate_law": {"site_exponent": -1}}
    del doc["mechanism"]["steps"][4]
    doc["mechanism"]["adsorbates"] = [a for a in doc["mechanism"]["adsorbates"] if a["name"] != "CO2*"]
    doc["free_parameters"] = [p for p in doc["free_parameters"] if p["name"] not in ("k_4", "k5", "k_5")]
    return doc


def test_the_parser_records_the_declared_site_exponent_and_defaults_to_the_left_count():
    child = mech_mod.from_document(_lumped_child())
    assert child.steps[3]["rate_sites"] == -1 and child.steps[3]["sites_left"] == 0
    assert child.steps[0]["rate_sites"] == child.steps[0]["sites_left"] == 1
    assert child.constant_names == ("k1", "k_1", "k2", "k_2", "k3", "k_3", "k4")
    assert "theta_*^-1" in child.describe()


def test_the_lumped_step_is_the_fixed_product_limit_of_the_equilibrated_parent():
    """K4 -> 0 and k5 -> inf at fixed k5 K4: the parent (S4 equilibrated, on the DAE
    path) converges to the lumped child (plain path, rate ~ theta_*^-1)."""
    parent = mech_mod.from_document(_equilibrated_parent())
    child = mech_mod.from_document(_lumped_child())
    log10_keff = LOG10_K["k5"] + (LOG10_K["k4"] - LOG10_K["k_4"])       # k5 * K4
    child_log10 = {n: LOG10_K[n] for n in child.constant_names if n != "k4"}
    child_log10["k4"] = log10_keff
    kc = 10.0 ** jnp.asarray([child_log10[n] for n in child.constant_names])
    y = _switching_gas()
    ip, pp = it.compile_integrator(parent)
    ic, pc = it.compile_integrator(child)
    theta0_c = jnp.zeros(len(child.adsorbates))
    traj_c, worst_c = ic(kc, y, DT, theta0_c)
    co2_c = pc(kc, y, DT, theta0_c, "CO2")
    assert float(worst_c) < 1e-9
    gaps = []
    for m in (2, 4, 6):
        log10 = {n: LOG10_K[n] for n in parent.constant_names if n not in ("K4", "k5")}
        log10["k5"] = log10_keff + m                                      # k5 -> inf
        log10["K4"] = -m                                                  # K4 -> 0
        kp = 10.0 ** jnp.asarray([log10[n] for n in parent.constant_names])
        traj_p, worst_p = ip(kp, y, DT, jnp.zeros(len(parent.adsorbates)))
        assert float(worst_p) < 1e-6, (m, float(worst_p))
        co2_p = pp(kp, y, DT, jnp.zeros(len(parent.adsorbates)), "CO2")
        # The parent carries CO2* as a state; compare the three surviving coverages
        # and the CO2 production, which is the observable.
        keep = [parent.adsorbates.index(a) for a in child.adsorbates]
        gap = float(jnp.max(jnp.abs(traj_p[:, keep] - traj_c)))
        gap_co2 = float(jnp.max(jnp.abs(co2_p[1:] - co2_c[1:])) / jnp.max(jnp.abs(co2_c)))
        gaps.append((gap, gap_co2))
    assert gaps[0][0] > gaps[1][0] > gaps[2][0], gaps
    assert gaps[2][0] < 1e-4 and gaps[2][1] < 1e-3, gaps


def test_the_paths_that_read_the_left_site_count_for_a_rate_refuse_a_lumped_step():
    from tcat_kinetics import axial

    child = mech_mod.from_document(_lumped_child())
    with pytest.raises(ValueError, match="rate_law"):
        axial.gas_affine_terms(child)
    with pytest.raises(ValueError, match="rate_law"):
        it.verify_against_discopt(child, np.ones(child.n_constants), 460.0)
    with pytest.raises(ValueError, match="rate_law"):
        it.compile_rhs(child)                       # covers the bed and the adaptive solver


def test_the_vacancy_is_carried_as_a_log_unknown_so_newton_never_divides_by_zero():
    """A rate ~ 1/theta_v is singular at a full surface. The step carries
    z = ln theta_v beside the coverages with the site balance as a row, so a
    globalising iterate on the simplex edge -- theta_v exactly zero, where the
    plain body's 1/theta_v poisoned every later iterate -- is ordinary. From a
    clean surface, a saturated state and an interior point alike: a finite root
    with theta_v > 0 and a certificate at rounding."""
    child = mech_mod.from_document(_lumped_child())
    dtheta_dt, rates, dtheta_dt_at = it.compile_rational_rhs(child)
    k = 10.0 ** jnp.asarray([LOG10_K["k1"], LOG10_K["k_1"], LOG10_K["k2"], LOG10_K["k_2"],
                             LOG10_K["k3"], LOG10_K["k_3"], 2.5])
    y1 = jnp.asarray([0.014, 0.19, 0.001])
    theta = jnp.asarray([0.3, 0.2, 0.1])
    np.testing.assert_allclose(np.asarray(dtheta_dt_at(theta, 0.4, y1, k)),
                               np.asarray(dtheta_dt(theta, y1, k)), rtol=1e-12)
    step = it._make_rational_step(dtheta_dt, dtheta_dt_at, 3)
    for start in ([0.0, 0.0, 0.0], [0.3, 0.2, 0.1], [0.8, 0.15, 0.05]):
        x, resnorm = step(jnp.asarray(start), y1, k, DT)
        assert bool(jnp.isfinite(x).all()) and float(resnorm) < 1e-9, (start, x, float(resnorm))
        assert float(1.0 - jnp.sum(x)) > 0.0, (start, x)


# ------------------------------------------------- the Briggs-Haldane denominator

def _bh_child():
    """CO2* quasi-steady: `CO* + O* -> CO2 + 2 *` with rate k4 theta_CO theta_O / (1 + Q4a theta_*)."""
    doc = json.loads(PARENT.read_text("utf-8"))
    doc["mechanism"]["steps"][3] = {
        "equation": "CO* + O* -> CO2 + 2 *", "reversible": False, "name": "S4+S5 Briggs-Haldane",
        "rate_law": {"denominator": {"constant_term": 1.0,
                                     "terms": [{"constant": "Q4a", "factors": {"*": 1}}]}}}
    del doc["mechanism"]["steps"][4]
    doc["mechanism"]["adsorbates"] = [a for a in doc["mechanism"]["adsorbates"] if a["name"] != "CO2*"]
    params = [p for p in doc["free_parameters"] if p["name"] not in ("k_4", "k5", "k_5")]
    params.insert(7, {"name": "Q4a", "bounds": [-21.0, 21.0]})
    doc["free_parameters"] = params
    return doc


def test_the_parser_packs_a_denominator_constant_after_its_steps_forward_constant():
    child = mech_mod.from_document(_bh_child())
    assert child.constant_names == ("k1", "k_1", "k2", "k_2", "k3", "k_3", "k4", "Q4a")
    block = child.steps[3]["denominator"]
    assert block["constant_term"] == 1.0 and block["terms"][0]["slot"] == 7 and block["terms"][0]["sites"] == 1
    assert "Q4a" in child.describe()


def test_the_briggs_haldane_child_is_the_fast_intermediate_limit_of_the_mass_action_parent():
    """k_4 = Q k5 with k5 -> inf: the parent (S4 reversible, S5 irreversible, CO2* a
    state) converges to the child on the plain path, denominator bounded, no
    log-vacancy needed."""
    parent_doc = json.loads(PARENT.read_text("utf-8"))
    parent_doc["mechanism"]["steps"][4]["reversible"] = False
    parent_doc["free_parameters"] = [p for p in parent_doc["free_parameters"] if p["name"] != "k_5"]
    parent = mech_mod.from_document(parent_doc)
    child = mech_mod.from_document(_bh_child())
    Q = 1.5                                                   # log10 (k_4 / k5)
    child_log10 = {n: LOG10_K[n] for n in child.constant_names if n != "Q4a"}
    child_log10["Q4a"] = Q
    kc = 10.0 ** jnp.asarray([child_log10[n] for n in child.constant_names])
    y = _switching_gas()
    ic, pc = it.compile_integrator(child)
    ip, pp = it.compile_integrator(parent)
    traj_c, worst_c = ic(kc, y, DT, jnp.zeros(3))
    co2_c = pc(kc, y, DT, jnp.zeros(3), "CO2")
    assert float(worst_c) < 1e-9
    gaps = []
    for m in (3, 5, 7):
        log10 = {n: LOG10_K[n] for n in parent.constant_names}
        log10["k5"] = float(m)
        log10["k_4"] = float(m) + Q
        kp = 10.0 ** jnp.asarray([log10[n] for n in parent.constant_names])
        traj_p, worst_p = ip(kp, y, DT, jnp.zeros(4))
        assert float(worst_p) < 1e-6, (m, float(worst_p))
        co2_p = pp(kp, y, DT, jnp.zeros(4), "CO2")
        keep = [parent.adsorbates.index(a) for a in child.adsorbates]
        gaps.append(float(jnp.max(jnp.abs(traj_p[:, keep] - traj_c))))
        assert float(jnp.max(jnp.abs(co2_p[1:] - co2_c[1:])) / jnp.max(jnp.abs(co2_c))) < 10.0 ** (1 - m) * 5
    assert gaps[0] > gaps[1] > gaps[2] and gaps[2] < 1e-4, gaps


def test_the_bed_and_the_transcription_refuse_a_denominator_step_while_the_plain_path_takes_it():
    from tcat_kinetics import axial

    child = mech_mod.from_document(_bh_child())
    it.compile_rhs(child)                                     # the gradientless body accepts it
    with pytest.raises(ValueError, match="rate_law"):
        axial.gas_affine_terms(child)
