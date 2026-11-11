"""Quasi-equilibrated steps: the parser, the DAE path, and every refusal.

A step marked `equilibrated` has no rate constants -- k_i and k_-i have gone to
infinity at a fixed ratio K_i -- and its net rate is the multiplier that keeps
``K_i * Pf_i = Pr_i`` true. Until 2026-09-28 the parser gave such a step a
forward slot and no reverse slot, so the integrator ran it forward-only. These
tests pin what the kind means now, and they pin it the only way that is
evidence rather than self-consistency: the child mechanism must be the
LARGE-RATE LIMIT of its parent, integrated by the untouched mass-action path.

Measured 2026-09-28 on the reversible-full CO-oxidation example at the step
tests' saturated constants and the switching feed, dt = 0.05: with S1 or S5
equilibrated the parent at k_-i = 10^m, k_i = K 10^m approaches the child as
1/k^2 (max |dtheta| 6e-4, 6e-6, 6e-8 at m = 4, 6, 8 for S1; 1.5e-5, 1.5e-7,
1.5e-9 for S5), the child's certificate is 4e-14 / 4e-13, and AD agrees with
central differences on every column including K to 6e-5. With S3 equilibrated
(`O2* + * <=> 2 O*`, a quadratic constraint) the child reproduces the parent at
m = 8 to 5e-4 -- and inherits the parent's own defects at those constants: a
backward-Euler root with theta_O = -5e-3 on the first step from the clean
surface, and a kink in k2 that central differences see at h >= 3e-3 decades.
Both numbers are identical on the parent, so they are properties of the
mechanism under this solver at dt = 0.05, not of the DAE; at milder constants
neither appears and the two paths agree to 3e-7.

2026-11-11: the DAE step's Newton solve starts from the previous solution
instead of an explicit Euler step through the kinetic steps (the tests under
"which root" say why). Measured on the cases above: with S1, S5, or both
equilibrated the coverages are the old ones to rounding (2e-16; 3e-14 under
the gated solver). With S2 and S3 equilibrated together the old start took the
root with theta_O < 0 on 62 of 401 rows; the new one takes the non-negative
root on every row, and agrees with the parent to 2e-7 at m = 8 where the parent
is itself non-negative. Under SDIRK2 a stage that used to miss its certificate
at a front, and was retaken by backward Euler, can now converge, so a
trajectory with S3 equilibrated moves by 2e-2 on those steps.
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

#: The step tests' saturated regime, extended to the two reverse constants the
#: irreversible example lacks (k_4, k_5 modest, so S4/S5 stay mostly forward).
LOG10_K = {"k1": 6.6, "k_1": 2.3, "k2": 4.0, "k_2": 0.9, "k3": 3.9, "k_3": 5.4,
           "k4": 3.6, "k_4": 2.4, "k5": 3.0, "k_5": 1.0}
DT = 0.05


def _switching_gas(n=2001):
    co = 0.01 + 0.004 * np.sign(np.sin(np.arange(n) * 0.05))
    return jnp.asarray(np.column_stack([co, np.full(n, 0.19), np.full(n, 0.001)]))


def _parent_document():
    return json.loads(PARENT.read_text("utf-8"))


def _equilibrated(document, *positions):
    doc = copy.deepcopy(document)
    for pos in positions:
        doc["mechanism"]["steps"][pos]["constraint"] = {"kind": "equilibrated"}
    return doc


def _child(pos):
    """The parent with step `pos` equilibrated, plus its constants at the limit."""
    parent = mech_mod.from_document(_parent_document())
    child = mech_mod.from_document(_equilibrated(_parent_document(), pos))
    i = pos + 1
    K = LOG10_K[f"k{i}"] - LOG10_K[f"k_{i}"]
    log10 = {n: LOG10_K[n] for n in child.constant_names if n in LOG10_K}
    log10[f"K{i}"] = K
    return parent, child, jnp.asarray([log10[n] for n in child.constant_names]), K


def _parent_at_limit(parent, pos, K, m):
    i = pos + 1
    log10 = dict(LOG10_K)
    log10[f"k_{i}"] = float(m)
    log10[f"k{i}"] = float(m) + K
    return jnp.asarray([log10[n] for n in parent.constant_names])


def _synthetic(steps, adsorbates=("A*", "B*", "C*"), gas=("A", "B")):
    return {
        "schema_version": "0.5.0", "spec_id": "synthetic", "family": "microkinetic",
        "name": "synthetic",
        "mechanism": {
            "sites": [{"name": "*"}],
            "gas": [{"name": g} for g in gas],
            "adsorbates": [{"name": a, "site": "*"} for a in adsorbates],
            "steps": [{"equation": eq, "reversible": True,
                       "constraint": {"kind": "equilibrated"} if eq_ else None}
                      for eq, eq_ in steps],
        },
    }


# ---------------------------------------------------------------- the parser

def test_an_equilibrated_step_gets_one_free_constant_named_K_in_step_order():
    child = mech_mod.from_document(_equilibrated(_parent_document(), 2))
    assert child.constant_names == ("k1", "k_1", "k2", "k_2", "K3", "k4", "k_4", "k5", "k_5")
    assert child.equilibrated_steps == (2,)
    step = child.steps[2]
    assert step["forward_index"] is None and step["reverse_index"] is None
    assert step["equilibrium_index"] == 4
    assert child.n_constants == 9 and child.n_slots == 9


def test_a_mechanism_without_equilibrated_steps_parses_exactly_as_before():
    parent = mech_mod.from_document(_parent_document())
    assert parent.equilibrated_steps == ()
    assert all(s["equilibrium_index"] is None for s in parent.steps)
    assert parent.constant_names == tuple(LOG10_K)


def test_an_equilibrated_step_that_is_not_reversible_is_refused():
    doc = _equilibrated(_parent_document(), 3)
    doc["mechanism"]["steps"][3]["reversible"] = False
    with pytest.raises(ValueError, match="equilibrated but not reversible"):
        mech_mod.from_document(doc)


# --------------------------------------------------------------- the refusals

def test_compile_rhs_refuses_an_equilibrated_mechanism_by_step_name():
    """The one refusal that covers the bed, the error-controlled solver and the
    gas twin, because each of them starts from `compile_rhs`."""
    child = mech_mod.from_document(_equilibrated(_parent_document(), 0))
    with pytest.raises(ValueError, match="S1 CO adsorption") as err:
        it.compile_rhs(child)
    assert "compile_rhs" in str(err.value)


def test_equilibrating_a_dependent_cycle_of_steps_is_refused_naming_the_steps():
    doc = _synthetic([("A + * -> A*", False), ("A* -> B*", True),
                      ("B* -> C*", True), ("A* -> C*", True), ("C* -> B + *", False)])
    mech = mech_mod.from_document(doc)
    with pytest.raises(ValueError, match="stoichiometrically dependent"):
        it.compile_dae_rhs(mech)


def test_a_constraint_that_is_flat_on_the_clean_surface_is_refused():
    """`2 A* <=> 2 B*` has zero gradient at theta = 0, so Newton cannot start
    from the surface every fit starts from; the compile-time check says so."""
    doc = _synthetic([("A + * -> A*", False), ("2 A* -> 2 B*", True), ("B* -> B + *", False)],
                     adsorbates=("A*", "B*"))
    mech = mech_mod.from_document(doc)
    with pytest.raises(ValueError, match="singular on the clean surface"):
        it.compile_dae_rhs(mech)


@pytest.mark.parametrize("equation", ["A + * -> A*", "A* -> B*", "A* + * -> 2 B*", "2 A* -> B* + *"])
def test_the_augmented_jacobian_is_nonsingular_at_the_clean_surface_for_every_step_shape(equation):
    ads = ("A*", "B*")
    doc = _synthetic([("A + * -> A*", False), (equation, True), ("B* -> B + *", False)]
                     if equation != "A + * -> A*" else
                     [("A + * -> A*", True), ("A* -> B*", False), ("B* -> B + *", False)],
                     adsorbates=ads)
    mech = mech_mod.from_document(doc)
    _rhs, _rates, S, _constraint = it.compile_dae_rhs(mech)
    assert S.shape == (2, 1)


def test_verify_against_discopt_refuses_an_equilibrated_mechanism_with_discopts_reason():
    child = mech_mod.from_document(_equilibrated(_parent_document(), 4))
    with pytest.raises(ValueError, match="discopt cannot integrate quasi-equilibrated"):
        it.verify_against_discopt(child, np.ones(child.n_constants), 460.0)


def _closure_document():
    closure = SPECS / "model-spec-co-ox-reversible.json"
    if not closure.exists():
        pytest.skip("closure example not generated")
    return json.loads(closure.read_text("utf-8"))


def _log10_vector(mech, extra=None):
    log10 = dict(LOG10_K, **(extra or {}))
    return np.asarray([log10[n] for n in mech.constant_names])


def test_closure_map_takes_a_free_equilibrated_step_and_derives_the_same_reverse_as_the_parent():
    """Equilibrating S1 at K1 = k1/k_1 changes nothing about the closure cycle,
    so k_4~closure must come out identical; the K row is the (kf, kr) row with
    the ratio already taken."""
    from tcat_kinetics import thermo

    parent = mech_mod.from_document(_closure_document())
    child = mech_mod.from_document(_equilibrated(_closure_document(), 0))
    assert child.derived_names == ("k_4~closure",)
    cm_parent = thermo.closure_map(parent, 460.0)
    cm_child = thermo.closure_map(child, 460.0)
    K1 = LOG10_K["k1"] - LOG10_K["k_1"]
    ext_parent = np.asarray(cm_parent.extend_log10(_log10_vector(parent)))
    ext_child = np.asarray(cm_child.extend_log10(_log10_vector(child, {"K1": K1})))
    np.testing.assert_allclose(np.log10(ext_child[-1]), np.log10(ext_parent[-1]), atol=1e-10)
    assert cm_child.derived_names == cm_parent.derived_names


def test_a_closure_equilibrated_step_derives_its_K_from_the_other_constants_and_drops_its_forward():
    """`constraint: {thermodynamic_closure, equilibrated: true}`: the step keeps
    neither constant; its K is what closure fixes. Equal to the parent's
    k4 - k_4~closure for ANY k4, because k4 cancels out of that difference."""
    from tcat_kinetics import thermo

    doc = _closure_document()
    doc["mechanism"]["steps"][3]["constraint"]["equilibrated"] = True
    doc["free_parameters"] = [p for p in doc["free_parameters"] if p["name"] != "k4"]
    child = mech_mod.from_document(doc)
    parent = mech_mod.from_document(_closure_document())
    assert "k4" not in child.constant_names and child.derived_names == ("K4~closure",)
    assert child.steps[3]["equilibrium_index"] == child.n_constants
    assert child.equilibrated_steps == (3,)
    cm_child = thermo.closure_map(child, 460.0)
    cm_parent = thermo.closure_map(parent, 460.0)
    for k4 in (1.0, 3.6, 9.0):
        ext_parent = np.asarray(cm_parent.extend_log10(_log10_vector(parent, {"k4": k4})))
        parent_K4 = k4 - np.log10(ext_parent[-1])
        ext_child = np.asarray(cm_child.extend_log10(_log10_vector(child)))
        np.testing.assert_allclose(np.log10(ext_child[-1]), parent_K4, atol=1e-10)
    # and the DAE path reads the derived K straight from the extended vector. Pinned
    # to backward Euler: at these constants (K4 ~ 3e20) its root leaves the simplex
    # (theta 1.017 and -0.019 at the end, measured 2026-09-29) and SDIRK2's stage
    # solve does not converge (certificate 0.087) -- the loud failure is the right
    # one, and this test is about the plumbing, not the regime.
    integrate, _production = it.compile_integrator(child, it.BACKWARD_EULER_SOLVER)
    k_full = cm_child.extend_log10(_log10_vector(child))
    traj, worst = integrate(k_full, _switching_gas(201), DT, jnp.zeros(4))
    assert float(worst) < 1e-9 and bool(jnp.isfinite(traj).all())


def test_a_derived_denominator_constant_is_the_affine_ratio_or_product_of_the_slots_it_names():
    from tcat_kinetics import thermo

    doc = _closure_document()
    doc["mechanism"]["steps"][3] = {
        "equation": "CO* + O* -> CO2 + 2 *", "reversible": False, "name": "S4+S5 Briggs-Haldane",
        "rate_law": {"denominator": {"constant_term": 1.0,
                                     "terms": [{"constant": "Q4a", "factors": {"*": 1},
                                                "derived": {"kind": "ratio", "of": ["k_3", "k4"]}}]}}}
    doc["mechanism"]["steps"][3]["constraint"] = None
    del doc["mechanism"]["steps"][4]
    doc["mechanism"]["adsorbates"] = [a for a in doc["mechanism"]["adsorbates"] if a["name"] != "CO2*"]
    doc["free_parameters"] = [p for p in doc["free_parameters"] if p["name"] not in ("k_4", "k5", "k_5")]
    doc["free_parameters"].append({"name": "k5", "bounds": [-21.0, 21.0]})
    mech = mech_mod.from_document(doc)
    assert mech.derived_names == ("Q4a",) and mech.steps[3]["denominator"]["terms"][0]["slot"] == mech.n_constants
    cm = thermo.closure_map(mech, 460.0)
    assert cm is not None and cm.derived_names == ("Q4a",)
    ext = np.asarray(cm.extend_log10(_log10_vector(mech)))
    np.testing.assert_allclose(np.log10(ext[-1]), LOG10_K["k_3"] - LOG10_K["k4"], atol=1e-12)


def _thermo_document():
    thermo_spec = SPECS / "model-spec-co-ox-thermo.json"
    if not thermo_spec.exists():
        pytest.skip("thermo example not generated")
    return json.loads(thermo_spec.read_text("utf-8"))


def test_the_joint_thermo_model_writes_an_equilibrated_steps_K_from_the_fitted_thermochemistry():
    """Dropping S2's (prefactor, barrier) pair loses two parameters and nothing
    else: every other slot is bit-identical to the parent model at the same
    thermochemistry, and the K slot is the parent's log10 kf - log10 kr."""
    from tcat_kinetics import thermo_model

    parent = thermo_model.build_from_spec(mech_mod.from_document(_thermo_document()), [])
    child = thermo_model.build_from_spec(
        mech_mod.from_document(_equilibrated(_thermo_document(), 1)), [])
    assert child.n_params == parent.n_params - 2
    assert child.kinetic_positions == (0, 2, 3, 4) and child.eq_positions == (1,)
    rng = np.random.default_rng(3)
    theta_p = parent.lower + rng.uniform(0.2, 0.8, parent.n_params) * (parent.upper - parent.lower)
    drop = [parent.names.index("log10A_k2"), parent.names.index("Ea_k2")]
    theta_c = np.delete(theta_p, drop)
    gas = np.zeros(len(parent.mech.steps))
    kp = np.asarray(parent.log10_constants(jnp.asarray(theta_p), 460.0, gas))
    kc = np.asarray(child.log10_constants(jnp.asarray(theta_c), 460.0, gas))
    pm, cm = parent.mech, child.mech
    for name in cm.constant_names:
        if name == "K2":
            expected = kp[pm.constant_names.index("k2")] - kp[pm.constant_names.index("k_2")]
        else:
            expected = kp[pm.constant_names.index(name)]
        np.testing.assert_allclose(kc[cm.constant_names.index(name)], expected, atol=1e-12, err_msg=name)


def test_the_joint_thermo_model_gives_a_briggs_haldane_constant_an_enthalpy_entropy_pair():
    from tcat_kinetics import thermo_model
    from tcat_kinetics.thermo import LN10

    doc = _thermo_document()
    doc["mechanism"]["steps"][3] = {
        "equation": "CO* + O* -> CO2 + 2 *", "reversible": False, "name": "S4+S5 Briggs-Haldane",
        "rate_law": {"denominator": {"constant_term": 1.0,
                                     "terms": [{"constant": "Q4a", "factors": {"*": 1}}]}}}
    del doc["mechanism"]["steps"][4]
    doc["mechanism"]["adsorbates"] = [a for a in doc["mechanism"]["adsorbates"] if a["name"] != "CO2*"]
    mech = mech_mod.from_document(doc)
    model = thermo_model.build_from_spec(mech, [])
    assert model.q_names == ("Q4a",) and "dH_Q4a" in model.names and "dS_Q4a" in model.names
    theta = 0.5 * (model.lower + model.upper)
    theta[model.names.index("dH_Q4a")] = 12.0      # kJ/mol
    theta[model.names.index("dS_Q4a")] = -30.0     # J/(mol K)
    T = 460.0
    k = np.asarray(model.log10_constants(jnp.asarray(theta), T, np.zeros(len(mech.steps))))
    R = mech.gas_constant
    expected = -30.0 / (R * LN10) - 12.0e3 / (R * T * LN10)
    np.testing.assert_allclose(k[mech.constant_names.index("Q4a")], expected, atol=1e-12)


def test_the_gas_affine_decomposition_refuses_an_equilibrated_step():
    from tcat_kinetics import axial

    child = mech_mod.from_document(_equilibrated(_parent_document(), 0))
    with pytest.raises(ValueError, match="gas_affine_terms"):
        axial.gas_affine_terms(child)


# ------------------------------------------------------------ the DAE path

def test_to_discopt_spec_renders_an_equilibrated_step_with_its_Keq_and_validates():
    child = mech_mod.from_document(_equilibrated(_parent_document(), 2))
    k = np.ones(child.n_constants)
    k[child.steps[2]["equilibrium_index"]] = 0.25
    spec = mech_mod.to_discopt_spec(child, k, 460.0)
    rxn = spec["reactions"][2]
    assert rxn["equilibrated"] is True and rxn["Keq"] == 0.25 and "kf" not in rxn
    assert "<=>" in rxn["equation"]
    assert mech_mod.validate_with_discopt(child, k, 460.0)["ok"]


@pytest.mark.parametrize("pos", [0, 4])
def test_the_first_step_from_a_clean_surface_lands_on_the_equilibrium_manifold_with_a_converged_certificate(pos):
    _parent, child, log10, _K = _child(pos)
    integrate, _production = it.compile_integrator(child)
    traj, worst = integrate(10.0 ** log10, _switching_gas(), DT, jnp.zeros(4))
    assert float(worst) < 1e-9, float(worst)
    _rhs, _rates, _S, constraint = it.compile_dae_rhs(child)
    y = _switching_gas()
    g = jax.vmap(lambda th, y1: constraint(th, y1, 10.0 ** log10))(traj[1:], y[1:])
    assert float(jnp.max(jnp.abs(g))) < 1e-12


@pytest.mark.parametrize("pos,tolerances", [(0, (1e-3, 1e-5, 1e-7)), (4, (1e-4, 1e-6, 1e-8))])
def test_the_equilibrated_child_is_the_large_rate_limit_of_its_parent(pos, tolerances):
    """The cross-check that replaces discopt for this path: the mass-action
    parent at k_-i = 10^m, k_i = K 10^m -- integrated by the untouched plain
    path -- converges to the child as m grows, second order in 1/k."""
    parent, child, log10, K = _child(pos)
    y = _switching_gas()
    theta0 = jnp.zeros(4)
    integrate_p, _ = it.compile_integrator(parent)
    integrate_c, _ = it.compile_integrator(child)
    traj_c, worst_c = integrate_c(10.0 ** log10, y, DT, theta0)
    assert float(worst_c) < 1e-9
    gaps = []
    for m, tol in zip((4, 6, 8), tolerances):
        traj_p, worst_p = integrate_p(10.0 ** _parent_at_limit(parent, pos, K, m), y, DT, theta0)
        assert float(worst_p) < 1e-6, (m, float(worst_p))
        gap = float(jnp.max(jnp.abs(traj_p - traj_c)))
        assert gap < tol, (m, gap)
        gaps.append(gap)
    assert gaps[0] > gaps[1] > gaps[2], gaps


# ------------------------------------------- which root: the parent's branch
#
# The limit tests above run at constants where the solve has one root to find.
# These run where it has several, on the smallest mechanism that shows it: a
# three-step Langmuir-Hinshelwood CO oxidation whose CO adsorption sits at the
# collision limit. Every constant below is INVENTED, round, and describes no
# catalyst. Until 2026-11-11 the DAE step started its Newton solve from an
# explicit Euler step through the kinetic steps; from a clean surface that
# start put a monolayer of O* where the equilibrated CO* belongs, and the solve
# converged -- certificate at rounding -- to a root outside the simplex and
# then to the oxygen-covered surface, where the parent is CO-covered and
# reacting. The solve now starts from the previous solution.

LH3_STEPS = ("CO + * -> CO*", "O2 + 2 * -> 2 O*", "CO* + O* -> CO2 + 2 *")
#: log10 constants, per site, mole-fraction basis. K1 = 10^2.5 and K3 = 10^17.5.
LH3_LOG10_K = {"k1": 12.5, "k_1": 10.0, "k2": 2.0, "k_2": -12.0, "k3": 4.5, "k_3": -13.0}


def _lh3(*equilibrated):
    return mech_mod.from_document({
        "schema_version": "0.5.0", "spec_id": "lh3", "family": "microkinetic", "name": "lh3",
        "mechanism": {
            "sites": [{"name": "*"}],
            "gas": [{"name": g} for g in ("CO", "O2", "CO2")],
            "adsorbates": [{"name": "CO*", "site": "*"}, {"name": "O*", "site": "*"}],
            "steps": [{"equation": eq, "reversible": True,
                       **({"constraint": {"kind": "equilibrated"}} if i in equilibrated else {})}
                      for i, eq in enumerate(LH3_STEPS)],
        },
    })


def _lh3_gas(n=401, period=80):
    """CO switched between 1% and 3% (rising and falling fronts), O2 at 10%."""
    t = np.arange(n)
    co = 0.02 + 0.01 * np.sign(np.sin(2 * np.pi * (t + 0.5) / period))
    return jnp.asarray(np.column_stack([co, np.full(n, 0.10), np.full(n, 1e-4)]))


def _lh3_pair(pos, log10_k):
    """(parent, child with step `pos` equilibrated, the child's constants, and
    the parent's constants with that step's SLOWER direction at 10^m)."""
    parent, child = _lh3(), _lh3(pos)
    i = pos + 1
    K = log10_k[f"k{i}"] - log10_k[f"k_{i}"]
    log10_c = dict(log10_k, **{f"K{i}": K})
    k_child = 10.0 ** jnp.asarray([log10_c[n] for n in child.constant_names])

    def parent_at(m):
        fast = dict(log10_k)
        fast[f"k{i}"], fast[f"k_{i}"] = (m + K, m) if K < 6 else (m, m - K)
        return 10.0 ** jnp.asarray([fast[n] for n in parent.constant_names])

    return parent, child, k_child, parent_at


def _inside_the_simplex(traj, tol=1e-12):
    return float(traj.min()) >= -tol and float((1.0 - traj.sum(axis=1)).min()) >= -tol


@pytest.mark.parametrize("solver, tolerances, co2_rtol", [
    (it.BACKWARD_EULER_SOLVER, (1e-5, 1e-7, 1e-9), 1e-6),
    (it.DEFAULT_SOLVER, (1e-5, 1e-6, 1e-6), 1e-2),
])
def test_an_equilibrated_adsorption_starts_on_its_parents_branch_from_a_clean_surface(
        solver, tolerances, co2_rtol):
    """CO adsorption equilibrated at the constants its parent has it fast at.
    The child must be where the parent is -- CO-covered and reacting -- from
    the first step, and the parent at k_-1 = 10^m must converge onto it.

    Backward Euler is held to first order in 1/k, step for step. SDIRK2 is
    held more loosely: on an instantaneous front it retakes a step by backward
    Euler when a stage misses its certificate, parent and child need not retake
    the same steps, and the trace O* coverage (10^-5) that sets the rate then
    differs by a percent on that one step."""
    parent, child, k_child, parent_at = _lh3_pair(0, LH3_LOG10_K)
    y, theta0 = _lh3_gas(), jnp.zeros(2)
    integrate_c, production_c = it.compile_integrator(child, solver)
    integrate_p, production_p = it.compile_integrator(parent, solver)
    traj_c, worst_c = integrate_c(k_child, y, DT, theta0)
    assert float(worst_c) < 1e-9, float(worst_c)
    assert _inside_the_simplex(traj_c), (float(traj_c.min()), float((1 - traj_c.sum(axis=1)).min()))
    assert float(traj_c[1, 0]) > 0.5 and float(traj_c[:, 1].max()) < 1e-3, np.asarray(traj_c[1])
    gaps = []
    for m, tol in zip((6, 8, 10), tolerances):
        traj_p, worst_p = integrate_p(parent_at(m), y, DT, theta0)
        assert float(worst_p) < 1e-6, (m, float(worst_p))
        gaps.append(float(jnp.max(jnp.abs(traj_p - traj_c))))
        assert gaps[-1] < tol, (m, gaps)
    assert gaps[0] > gaps[1], gaps
    if solver == it.BACKWARD_EULER_SOLVER:          # first order in 1/k, step for step
        assert gaps[1] > gaps[2], gaps
    co2_c = production_c(k_child, y, DT, theta0, "CO2")
    co2_p = production_p(parent_at(10), y, DT, theta0, "CO2")
    assert float(jnp.max(co2_c)) > 0.1                  # the reactive branch, not a dead surface
    assert float(jnp.max(jnp.abs(co2_c[1:] - co2_p[1:]))) < co2_rtol * float(jnp.max(co2_p))


@pytest.mark.parametrize("solver, tolerances", [
    (it.BACKWARD_EULER_SOLVER, (1e-5, 1e-7, 1e-9)),
    (it.DEFAULT_SOLVER, (1e-5, 1e-6, 1e-6)),
])
def test_an_equilibrated_surface_reaction_keeps_its_branch_when_a_fast_kinetic_step_meets_a_front(
        solver, tolerances):
    """The surface reaction equilibrated: K3 theta_CO* theta_O* = y_CO2 theta_*^2
    has a CO-covered branch and an oxygen-covered one. CO adsorption stays
    kinetic and fast (k1 y dt ~ 10^6), so an explicit step through it at a
    falling CO front empties the surface of CO*; started there, the solve left
    for the other branch in one step. The parent never does."""
    log10_k = dict(LH3_LOG10_K, k1=9.5, k_1=7.0)
    parent, child, k_child, parent_at = _lh3_pair(2, log10_k)
    y, theta0 = _lh3_gas(), jnp.zeros(2)
    integrate_c, _ = it.compile_integrator(child, solver)
    integrate_p, _ = it.compile_integrator(parent, solver)
    traj_c, worst_c = integrate_c(k_child, y, DT, theta0)
    assert float(worst_c) < 1e-9, float(worst_c)
    assert _inside_the_simplex(traj_c), (float(traj_c.min()), float((1 - traj_c.sum(axis=1)).min()))
    assert float(traj_c[1:, 0].min()) > 0.5 and float(traj_c[:, 1].max()) < 1e-6
    gaps = []
    for m, tol in zip((6, 8, 10), tolerances):
        traj_p, worst_p = integrate_p(parent_at(m), y, DT, theta0)
        assert float(worst_p) < 1e-6, (m, float(worst_p))
        gaps.append(float(jnp.max(jnp.abs(traj_p - traj_c))))
        assert gaps[-1] < tol, (m, gaps)
    assert gaps[0] > gaps[1], gaps
    if solver == it.BACKWARD_EULER_SOLVER:
        assert gaps[1] > gaps[2], gaps


@pytest.mark.parametrize("solver", [it.BACKWARD_EULER_SOLVER, it.DEFAULT_SOLVER])
def test_an_extent_above_one_monolayer_per_step_converges_and_is_the_parents_rate(solver):
    """An equilibrated adsorption feeding a fast cycle turns the surface over
    many times in one step: here O2 adsorption and the surface reaction are
    fast enough that CO adsorption's extent is tens of monolayers per step.
    The globalising phase used to clip every extent to one monolayer, on the
    reasoning that no honest extent is larger; the damped polish could not
    cover the rest, so the coverages came out right, the multiplier -- the
    RATE -- did not, and the certificate read the miss as a non-solution."""
    log10_k = dict(LH3_LOG10_K, k2=5.5, k3=8.5)
    parent, child, k_child, parent_at = _lh3_pair(0, log10_k)
    y, theta0 = _lh3_gas(), jnp.zeros(2)
    integrate_c, production_c = it.compile_integrator(child, solver)
    _, production_p = it.compile_integrator(parent, solver)
    traj_c, worst_c = integrate_c(k_child, y, DT, theta0)
    assert float(worst_c) < 1e-9, float(worst_c)
    assert _inside_the_simplex(traj_c)
    co_c = production_c(k_child, y, DT, theta0, "CO")
    assert float(jnp.max(jnp.abs(co_c))) * DT > 10.0     # CO consumed: monolayers per step
    co_p = production_p(parent_at(10), y, DT, theta0, "CO")
    assert float(jnp.max(jnp.abs(co_c[2:] - co_p[2:]))) < 1e-4 * float(jnp.max(jnp.abs(co_p)))


def test_production_of_a_gas_released_by_an_equilibrated_step_is_the_multiplier():
    """With S5 (`CO2* <=> CO2 + *`) equilibrated there is no rate law for CO2
    release; the extent carried out of the scan is the rate, and it matches the
    parent's CO2 production at the limit."""
    pos = 4
    parent, child, log10, K = _child(pos)
    y = _switching_gas()
    theta0 = jnp.zeros(4)
    _, production_c = it.compile_integrator(child)
    _, production_p = it.compile_integrator(parent)
    co2_c = production_c(10.0 ** log10, y, DT, theta0, "CO2")
    co2_p = production_p(10.0 ** _parent_at_limit(parent, pos, K, 8), y, DT, theta0, "CO2")
    assert float(co2_c[0]) == 0.0                       # no step taken yet: the convention
    assert float(jnp.max(jnp.abs(co2_c[1:] - co2_p[1:]))) < 1e-6 * float(jnp.max(jnp.abs(co2_p)))
    assert float(jnp.max(jnp.abs(co2_c))) > 1.0        # and it is not trivially zero


@pytest.mark.parametrize("pos", [0, 4])
def test_ad_matches_fd_on_every_column_including_K_on_the_dae_path(pos):
    """Per-column, no normalisation by the largest column -- the same standard
    `test_integrate_step` holds the plain path to."""
    _parent, child, log10, _K = _child(pos)
    y = _switching_gas()
    theta0 = jnp.zeros(4)
    _, production = it.compile_integrator(child)

    def predict(l10):
        return production(10.0 ** l10, y, DT, theta0, "CO2")

    analytic = np.asarray(jax.jacfwd(predict)(log10))
    h = 3e-3
    for j, name in enumerate(child.constant_names):
        e = np.zeros(len(log10)); e[j] = 1.0
        column = (np.asarray(predict(log10 + h * e)) - np.asarray(predict(log10 - h * e))) / (2 * h)
        assert np.linalg.norm(analytic[:, j] - column) < 1e-3 * np.linalg.norm(column) + 1e-10, name


def test_two_equilibrated_steps_integrate_and_match_the_parent_at_the_joint_limit():
    parent = mech_mod.from_document(_parent_document())
    child = mech_mod.from_document(_equilibrated(_parent_document(), 0, 4))
    assert child.constant_names == ("K1", "k2", "k_2", "k3", "k_3", "k4", "k_4", "K5")
    K1 = LOG10_K["k1"] - LOG10_K["k_1"]
    K5 = LOG10_K["k5"] - LOG10_K["k_5"]
    log10_c = {n: LOG10_K[n] for n in child.constant_names if n in LOG10_K}
    log10_c.update(K1=K1, K5=K5)
    log10_p = dict(LOG10_K)
    log10_p.update(k_1=8.0, k1=8.0 + K1, k_5=8.0, k5=8.0 + K5)
    y = _switching_gas()
    theta0 = jnp.zeros(4)
    integrate_p, _ = it.compile_integrator(parent)
    integrate_c, _ = it.compile_integrator(child)
    traj_c, worst_c = integrate_c(10.0 ** jnp.asarray([log10_c[n] for n in child.constant_names]),
                                  y, DT, theta0)
    traj_p, worst_p = integrate_p(10.0 ** jnp.asarray([log10_p[n] for n in parent.constant_names]),
                                  y, DT, theta0)
    assert float(worst_c) < 1e-9 and float(worst_p) < 1e-6
    assert float(jnp.max(jnp.abs(traj_p - traj_c))) < 1e-6


def test_two_equilibrated_steps_sharing_an_intermediate_integrate_from_a_saturating_clean_start():
    """S2 and S3 equilibrated (O2 adsorption and its dissociation, sharing O2*)
    at the reduction notebook's constants: k1 = 10^6.6 puts 2800 monolayers of
    CO* on the clean surface in the explicit predictor, `_project` used to
    rescale that onto theta_* = 0 EXACTLY, and on that edge the S3 row
    (K3 theta_O2* theta_* - theta_O^2) has no derivative in any unknown -- the
    first Newton Jacobian was singular and the trajectory NaN from step 1 at
    every K3 (2026-09-29). The DAE solve keeps a vacancy since then, and since
    2026-11-11 it starts from the previous solution, so there is no explicit
    step left to saturate the surface; the margin still guards a start that is
    itself saturated, and every projected iterate."""
    child = mech_mod.from_document(_equilibrated(_parent_document(), 1, 2))
    assert child.constant_names == ("k1", "k_1", "K2", "K3", "k4", "k_4", "k5", "k_5")
    integrate, _production = it.compile_integrator(child)
    y = _switching_gas(401)
    for K3 in (-12.6, -6.0, -1.5):
        log10 = {"k1": 6.6, "k_1": 2.3, "K2": 2.8, "K3": K3, "k4": 3.6, "k_4": 2.4, "k5": 3.0, "k_5": 1.0}
        k = 10.0 ** jnp.asarray([log10[n] for n in child.constant_names])
        traj, worst = integrate(k, y, DT, jnp.zeros(4))
        assert bool(jnp.isfinite(traj).all()), K3
        assert float(worst) < 1e-9, (K3, float(worst))
        assert float(traj.sum(axis=1).max()) < 1.0 + 1e-6


def test_the_dae_predictor_keeps_a_vacancy_and_the_mass_action_projection_is_untouched():
    """The margin is the DAE path's alone: `_project` (the mass-action step's
    globalisation, and the goldens' bit-for-bit contract) still lands on the
    simplex edge."""
    saturated = jnp.asarray([2.0, 1.0, 0.5, 0.5])
    assert float(jnp.sum(it._project(saturated))) == pytest.approx(1.0)
    dae = it._project_dae(saturated)
    assert float(jnp.sum(dae)) == pytest.approx(1.0 - it.DAE_VACANCY_MARGIN)
    inside = jnp.asarray([0.1, 0.2, 0.0, 0.05])
    assert bool(jnp.array_equal(it._project_dae(inside), inside))
