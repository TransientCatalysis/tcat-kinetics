"""Quasi-steady species: a coverage that vanishes in a limit, and the limit itself.

The 186 C reduction of 2026-09-29 left two flat directions no step move could take:
k1 + k2 + k3 (every site-consuming step faster, the vacancy smaller -- the saturated
surface) and k_3 + k4 / 2 (O* consumed faster, its coverage smaller). Both are the
same limit on a SPECIES: every rate term carrying theta_X^p has its constant scaled by
lambda^p while theta_X ~ 1/lambda, the scaled coverage w_X = lambda theta_X stays
finite, and in the child it is an algebraic unknown. These tests hold the child to
being that limit of the parent's backward-Euler step -- gaps shrinking as 1/lambda --
and every other slot reader to refusing it.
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
IRREV = SPECS / "model-spec-co-ox-irreversible.json"

pytestmark = pytest.mark.skipif(not IRREV.exists(), reason="spec examples not generated")

#: Near the B29 186 C optimum of the merged eight-constant fit, softened so the
#: parent is cheap: the vacancy is small and O* is nearly absent, which is the
#: regime that asked for both limits.
PARENT_LOG10 = {"k1": 4.7, "k_1": 0.98, "k2": 3.4, "k_2": 1.07, "k3": 1.9, "k_3": 8.0,
                "k4": 3.4}
DT = 0.05
VACANCY = {"species": "*", "reference": {"step": 1, "direction": "forward"}}
OXYGEN = {"species": "O*", "reference": {"step": 4, "direction": "forward"}}


def _merged() -> dict:
    """The irreversible example with S4 and S5 merged (CO2* removed): the parent
    both limits act on. Written out here because the kinetics library may not
    import the reduction tool."""
    doc = copy.deepcopy(json.loads(IRREV.read_text("utf-8")))
    body = doc["mechanism"]
    body["adsorbates"] = [a for a in body["adsorbates"] if a["name"] != "CO2*"]
    body["steps"] = body["steps"][:3] + [
        {"equation": "CO* + O* -> CO2 + 2 *", "name": "S4+S5", "reversible": False}]
    doc["free_parameters"] = [p for p in doc["free_parameters"] if p["name"] != "k5"]
    doc["spec_id"] = "test-merged-45"
    return doc


#: The terms each limit scales (their constants become k / k_ref^p and carry a
#: prime), as tcat-reduce's rewrite marks them.
_SCALED = {"*": {1: [], 2: ["forward"], 3: ["forward"]}, "O*": {3: ["reverse"]}}


def _child(*species) -> dict:
    doc = _merged()
    doc["mechanism"]["quasi_steady"] = [dict(s) for s in species]
    refs = {f"k{s['reference']['step']}" for s in species}
    doc["free_parameters"] = [p for p in doc["free_parameters"] if p["name"] not in refs]
    for s_ in species:
        for number, marks in _SCALED[s_["species"]].items():
            raw = doc["mechanism"]["steps"][number - 1]
            raw["modified"] = sorted(set(raw.get("modified", [])) | set(marks))
            if not raw["modified"]:
                raw.pop("modified")
    for p in doc["free_parameters"]:
        number = int(p["name"].lstrip("k_"))
        direction = "reverse" if p["name"].startswith("k_") else "forward"
        if direction in doc["mechanism"]["steps"][number - 1].get("modified", []):
            p["name"] += "'"
    doc["spec_id"] = "test-child-" + "-".join("vacancy" if s["species"] == "*" else "oxygen"
                                              for s in species)
    return doc


def _child_constants(species) -> dict:
    """The child's constants at the parent's point: k / k_ref^p per scaled term,
    under their primed names."""
    c = dict(PARENT_LOG10)
    names = {s["species"] for s in species}
    if "*" in names:
        c["k2'"] = c.pop("k2") - c["k1"]
        c["k3'"] = c.pop("k3") - c["k1"]
        del c["k1"]
    if "O*" in names:
        c["k_3'"] = c.pop("k_3") - 2 * c["k4"]
        del c["k4"]
    return c


def _gas(n=401):
    co = 0.01 + 0.004 * np.sign(np.sin(np.arange(n) * 0.05))
    return jnp.asarray(np.column_stack([co, np.full(n, 0.19), np.full(n, 0.001)]))


def _production(doc, log10):
    mech = mech_mod.from_document(doc)
    k = jnp.asarray(10.0 ** np.array([log10[n] for n in mech.constant_names]))
    integrate, production = it.compile_integrator(mech)
    y = _gas()
    theta0 = jnp.zeros(len(mech.adsorbates))
    traj, worst = integrate(k, y, DT, theta0)
    return (np.asarray(production(k, y, DT, theta0, "CO2")), np.asarray(traj), float(worst))


def _parent_at(species, m):
    """The parent with every scaled constant multiplied by lambda^p, lambda = 10^m,
    starting from the child's constants: the path along which the child is a limit."""
    child = _child_constants(species)
    out = {n: v for n, v in child.items() if not n.endswith("'")}
    names = {s["species"] for s in species}
    if "*" in names:
        out["k1"] = m
        out["k2"] = child["k2'"] + m
        out["k3"] = child["k3'"] + m
    if "O*" in names:
        out["k4"] = PARENT_LOG10["k4"] + m if "*" not in names else m
        out["k_3"] = child["k_3'"] + 2 * out["k4"]
    for n in PARENT_LOG10:
        out.setdefault(n, PARENT_LOG10[n])
    return out


@pytest.mark.parametrize("species", [(VACANCY,), (OXYGEN,), (VACANCY, OXYGEN)],
                         ids=["vacancy", "O*", "both"])
def test_the_child_is_the_limit_of_the_parents_discrete_step(species):
    """The gap between the parent's backward-Euler production and the child's
    shrinks by the factor lambda does: first order, as the limit of a step in
    which the vanished coverage is O(1/lambda) must."""
    child_prod, _traj, worst = _production(_child(*species), _child_constants(species))
    assert worst <= it.NEWTON_ADMISSIBLE
    scale = np.max(np.abs(child_prod))
    gaps = []
    for m in (6.0, 8.0, 10.0):
        parent_prod, _t, parent_worst = _production(_merged(), _parent_at(species, m))
        assert parent_worst <= it.NEWTON_ADMISSIBLE
        gaps.append(np.max(np.abs(parent_prod[1:] - child_prod[1:])) / scale)
    assert gaps[0] < 1e-2
    for a, b in zip(gaps, gaps[1:]):
        assert 50.0 < a / b < 200.0, gaps


def test_the_saturated_surface_sums_to_one_and_a_vanished_adsorbate_reads_zero():
    _p, traj, _w = _production(_child(VACANCY, OXYGEN), _child_constants((VACANCY, OXYGEN)))
    mech = mech_mod.from_document(_child(VACANCY, OXYGEN))
    o = mech.adsorbates.index("O*")
    assert np.all(traj[:, o] == 0.0)
    assert np.allclose(traj[1:].sum(axis=1), 1.0, atol=1e-12)     # row 0 is the clean surface
    assert np.allclose(traj[0], 0.0)


def test_a_reference_term_has_no_slot_and_what_survives_keeps_its_name():
    mech = mech_mod.from_document(_child(VACANCY, OXYGEN))
    assert mech.constant_names == ("k_1", "k2'", "k_2", "k3'", "k_3'")   # modified -> primed
    assert mech.steps[0]["forward_unit"] and mech.steps[0]["forward_index"] is None
    assert mech.steps[3]["forward_unit"] and mech.steps[3]["forward_index"] is None
    assert mech.quasi_steady_species == ("*", "O*")


def test_the_child_production_is_differentiable_and_ad_agrees_with_fd():
    doc = _child(VACANCY, OXYGEN)
    mech = mech_mod.from_document(doc)
    base = np.array([_child_constants((VACANCY, OXYGEN))[n] for n in mech.constant_names])
    _integ, production = it.compile_integrator(mech)
    y = _gas(201)
    theta0 = jnp.zeros(len(mech.adsorbates))

    def f(log10):
        return production(10.0 ** log10, y, DT, theta0, "CO2")[1:]

    jac = np.asarray(jax.jacfwd(f)(jnp.asarray(base)))
    assert np.isfinite(jac).all()
    h = 1e-5
    for j in range(len(base)):
        e = np.zeros(len(base)); e[j] = h
        fd = (np.asarray(f(jnp.asarray(base + e))) - np.asarray(f(jnp.asarray(base - e)))) / (2 * h)
        cos = fd @ jac[:, j] / (np.linalg.norm(fd) * np.linalg.norm(jac[:, j]) + 1e-300)
        assert cos > 0.9999, (mech.constant_names[j], cos)


def test_the_child_document_validates_against_the_standard():
    from tcat_data import validate_model_spec

    check = validate_model_spec(_child(VACANCY, OXYGEN))
    assert check.ok, check.render()
    assert not check.warnings, check.render()      # the reference terms are counted out


def test_every_other_slot_reader_refuses_a_quasi_steady_mechanism_by_name():
    mech = mech_mod.from_document(_child(VACANCY))
    for build in (it.compile_rhs, it.compile_rational_rhs):
        with pytest.raises(ValueError, match="quasi-steady"):
            build(mech)
    with pytest.raises(ValueError, match="quasi-steady"):
        mech_mod.require_kinetic_steps(mech, "a test")


@pytest.mark.parametrize("entry, message", [
    ({"species": "N*", "reference": {"step": 1, "direction": "forward"}}, "neither"),
    ({"species": "O*", "reference": {"step": 3, "direction": "reverse"}}, "first power"),
    ({"species": "*", "reference": {"step": 4, "direction": "forward"}}, "first power"),
    ({"species": "*", "reference": {"step": 9, "direction": "forward"}}, "does not exist"),
    ({"species": "O*", "reference": {"step": 4, "direction": "reverse"}}, "no reverse"),
])
def test_an_unusable_quasi_steady_declaration_is_refused_with_its_reason(entry, message):
    doc = _merged()
    doc["mechanism"]["quasi_steady"] = [entry]
    with pytest.raises(ValueError, match=message):
        mech_mod.from_document(doc)


def test_a_reference_that_carries_another_vanished_species_is_refused():
    """S3 forward carries both theta_* and theta_O2*: as a reference for O2* its
    constant could not be 1 in the vacancy's units too."""
    doc = _merged()
    doc["mechanism"]["quasi_steady"] = [
        dict(VACANCY), {"species": "O2*", "reference": {"step": 3, "direction": "forward"}}]
    with pytest.raises(ValueError, match="also carries"):
        mech_mod.from_document(doc)


def test_o_star_alone_is_solved_on_a_nearly_saturated_surface():
    """The vacancy is a remainder here and every O* producer carries it. With
    k1 at the 8.5 cap the free vacancy is ~1e-6; before ln theta_v was carried
    as an unknown the step left the manifold (certificate 6.5e62 on the 186 C
    refit point, 2026-09-29). Now it is the limit of the parent there too."""
    saturated = dict(PARENT_LOG10, k1=8.5, k2=7.2, k3=5.7, k_3=12.7, k4=6.8)
    child = _child(OXYGEN)
    constants = dict(saturated)
    constants["k_3'"] = constants.pop("k_3") - 2 * constants.pop("k4")
    child_prod, traj, worst = _production(child, constants)
    assert worst <= it.NEWTON_ADMISSIBLE
    assert (1.0 - traj[1:].sum(axis=1)).min() < 1e-5            # the regime that failed
    parent_prod, _t, parent_worst = _production(_merged(), dict(saturated, k4=saturated["k4"] + 4,
                                                                k_3=saturated["k_3"] + 8))
    assert parent_worst <= it.NEWTON_ADMISSIBLE
    assert np.max(np.abs(parent_prod[1:] - child_prod[1:])) / np.max(np.abs(child_prod)) < 1e-3
