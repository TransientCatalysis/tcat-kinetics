"""Several site types: per-type coverages, rates per total site, pair-weighted.

THE MODEL (`mechanism._parse_multisite`). Each adsorbate's coverage is a
fraction of its own site type and each type has its own vacancy. A rate is per
TOTAL site: a step on one site of type a carries the site fraction f_a; a step
on the ordered pair (a, b) carries the pair fraction c_ab from
`mechanism.site_pairs` (symmetric, summing to one over ordered pairs). Both
directions carry the same weight. A coverage on type a moves as 1/f_a times its
stoichiometric sum.

THE DIAGNOSTIC that makes it the right model, and the first block of tests:
give two site types identical energetics, allow every species on both, list
every ordered placement of every two-site step, and the result must be the
single-site model, whatever the split. That holds when the two types are
equivalent on the lattice -- the same coordination, i.e. sum_b c_ab = f_a --
which random mixing and the checkerboard and stripe lattices below all are.
Plain mass action on coverages per TOTAL site with only the same-type
placements gives c_ss + c_hh of every two-site rate (half at an even random
split), which is the trap this replaces.

THE BRIDGE, the second block: with random-mixing pair fractions (c_ab = f_a
f_b) the model is exactly plain mass action on coverages per total site,
x = f phi -- the convention of the identifiability campaign's hand-coded RWGS
right-hand side, re-coded here independently from its stoichiometry, at its
frozen rate constants. That is what a port of that model onto this library has
to reproduce.

The two-site example specification lives in the data standard
(`model-spec-rwgs-two-site.json`, schema 0.10.0, `mechanism.site_pairs`).
"""

from __future__ import annotations

import copy
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _examples import SPECS  # noqa: E402

from tcat_kinetics import integrate as it  # noqa: E402
from tcat_kinetics import mechanism as mk  # noqa: E402

TWO_SITE_EXAMPLE = "model-spec-rwgs-two-site.json"

# ------------------------------------------------------------- the network

#: The seven-step RWGS network as single-site templates: (gas in, gas out,
#: per-slot reactant, per-slot product). A slot is one site; "*" is vacant.
TEMPLATES = [
    ("CO2", None, ["*"], ["CO2"]),
    ("H2", None, ["*", "*"], ["H", "H"]),
    ("CO", None, ["*"], ["CO"]),
    ("H2O", None, ["*"], ["H2O"]),
    (None, None, ["CO2", "*"], ["CO", "O"]),
    (None, None, ["H2O", "*"], ["OH", "H"]),
    (None, None, ["OH", "*"], ["O", "H"]),
]
SPECIES = ["CO2", "H", "CO", "O", "OH", "H2O"]
GAS = ["CO2", "H2", "CO", "H2O"]
COMPOSITION = {"CO2": {"C": 1, "O": 2}, "H": {"H": 1}, "CO": {"C": 1, "O": 1},
               "O": {"O": 1}, "OH": {"O": 1, "H": 1}, "H2O": {"H": 2, "O": 1}}


def _token(species, site):
    """A slot's token: the free site, or the adsorbate named species + site."""
    return site if species == "*" else f"{species}{site}"


def _equation(gas_in, gas_out, left, right, placement):
    lhs = ([gas_in] if gas_in else []) + [_token(s, t) for s, t in zip(left, placement)]
    rhs = ([gas_out] if gas_out else []) + [_token(s, t) for s, t in zip(right, placement)]
    return " + ".join(lhs) + " -> " + " + ".join(rhs)


def _doc(spec_id, sites, steps, site_pairs=None):
    body = {
        "sites": [{"name": name, "density": f} for name, f in sites],
        "gas": [{"name": g} for g in GAS],
        "adsorbates": [{"name": f"{x}{name}", "site": name, "composition": COMPOSITION[x]}
                       for name, _ in sites for x in SPECIES],
        "steps": [{"equation": eq, "reversible": True} for eq in steps],
        "activity_basis": "mole_fraction",
    }
    if site_pairs is not None:
        body["site_pairs"] = site_pairs
    return {"schema_version": "0.10.0", "spec_id": spec_id, "family": "microkinetic",
            "parameter_transform": "log10", "mechanism": body}


def single_site():
    """The one-site reference: every species on '*', one step per template."""
    steps = [_equation(gi, go, l, r, ["*"] * len(l)) for gi, go, l, r in TEMPLATES]
    return mk.from_document(_doc("rwgs-single", [("*", 1.0)], steps)), list(range(7))


def extended(f_s, pairs, placements="all"):
    """Two identical types '*s', '*h': every species on both, and every ORDERED
    placement of each step (or only the same-type ones, the trap). Returns the
    mechanism and the parent template of each step."""
    sites = ["*s", "*h"]
    steps, parent = [], []
    for j, (gi, go, left, right) in enumerate(TEMPLATES):
        if placements == "all":
            options = itertools.product(sites, repeat=len(left))
        else:
            options = [(t,) * len(left) for t in sites]
        for placement in options:
            steps.append(_equation(gi, go, left, right, placement))
            parent.append(j)
    doc = _doc("rwgs-identical-types", [("*s", f_s), ("*h", 1.0 - f_s)], steps,
               [{"sites": list(p), "fraction": c} for p, c in pairs.items()])
    return mk.from_document(doc), parent


def random_mixing(f_s):
    f_h = 1.0 - f_s
    return {("*s", "*s"): f_s * f_s, ("*s", "*h"): f_s * f_h, ("*h", "*h"): f_h * f_h}


#: Equal-coordination pair tables: sum_b c_ab = f_a, so the two types are
#: equivalent on the lattice and the diagnostic is exact. Checkerboard on a
#: square lattice at 1/2; stripes of 3 s-rows and 7 h-rows on a square lattice
#: (per column and period: 40 ordered contacts, 10 s-s, 2 + 2 s-h, 26 h-h).
WEIGHTS = {
    "random-0.5/0.5": (0.5, random_mixing(0.5)),
    "checkerboard-0.5/0.5": (0.5, {("*s", "*s"): 0.0, ("*s", "*h"): 0.5, ("*h", "*h"): 0.0}),
    "random-0.3/0.7": (0.3, random_mixing(0.3)),
    "stripes-0.3/0.7": (0.3, {("*s", "*s"): 0.25, ("*s", "*h"): 0.05, ("*h", "*h"): 0.65}),
    "segregated-0.3/0.7": (0.3, {("*s", "*s"): 0.3, ("*h", "*h"): 0.7}),
}

#: Arbitrary positive constants (forward, reverse) per template, log10.
LOG10_K = np.array([1.2, 0.3, 1.5, -0.4, 0.8, 0.6, 1.1, 0.2,
                    0.9, -0.5, 1.4, 0.7, 0.5, 0.1])


def _constants(parent):
    k = 10.0 ** LOG10_K
    return jnp.asarray(np.concatenate([[k[2 * p], k[2 * p + 1]] for p in parent]))


def _by_parent(rates, parent):
    out = np.zeros(7)
    np.add.at(out, np.asarray(parent), np.asarray(rates))
    return out


def _gas_trace(n=400):
    """A switching feed: CO2 steps between two levels, so the transient is real."""
    t = np.arange(n)
    y = np.empty((n, 4))
    y[:, 0] = np.where((t // 100) % 2 == 0, 0.30, 0.10)
    y[:, 1] = 0.30
    y[:, 2] = 0.02
    y[:, 3] = 0.02
    return jnp.asarray(y)


@pytest.fixture(scope="module")
def reference():
    mech, parent = single_site()
    return mech, parent, _constants(parent)


# ------------------------------------------------- 1. the PI's diagnostic


@pytest.mark.parametrize("case", list(WEIGHTS))
def test_identical_site_types_give_the_single_site_rates_and_derivatives(reference, case):
    """At any shared coverage the summed placement rates and every per-type
    derivative are the single-site ones, to rounding."""
    ref, ref_parent, k_ref = reference
    f_s, pairs = WEIGHTS[case]
    mech, parent = extended(f_s, pairs)
    k = _constants(parent)
    _, rates_ref = it.compile_rhs(ref)
    dref, _ = it.compile_rhs(ref)
    dext, rates_ext = it.compile_rhs(mech)
    rng = np.random.default_rng(7)
    y = jnp.asarray([0.3, 0.3, 0.02, 0.02])
    for _ in range(5):
        phi = rng.dirichlet(np.ones(7))[:6]
        theta = jnp.asarray(np.concatenate([phi, phi]))
        r_single = np.asarray(rates_ref(jnp.asarray(phi), y, k_ref))
        r_ext = _by_parent(rates_ext(theta, y, k), parent)
        np.testing.assert_allclose(r_ext, r_single, rtol=1e-12, atol=1e-14)
        d_single = np.asarray(dref(jnp.asarray(phi), y, k_ref))
        d_ext = np.asarray(dext(theta, y, k))
        np.testing.assert_allclose(d_ext[:6], d_single, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(d_ext[6:], d_single, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("solver", ["backward-euler-damped-20x20", it.SDIRK2_SOLVER,
                                    it.KVAERNO3_SOLVER])
@pytest.mark.parametrize("case", list(WEIGHTS))
def test_identical_site_types_give_the_single_site_transient(reference, case, solver):
    """A switching transient from a clean surface: each type's trajectory is the
    single-site one, and so is the per-total-site CO production."""
    if solver == it.KVAERNO3_SOLVER:
        pytest.importorskip("diffrax")
    ref, _, k_ref = reference
    f_s, pairs = WEIGHTS[case]
    mech, parent = extended(f_s, pairs)
    k = _constants(parent)
    y = _gas_trace()
    dt = 0.05
    integ_ref, prod_ref = it.compile_integrator(ref, solver)
    integ, prod = it.compile_integrator(mech, solver)
    traj_ref, worst_ref = integ_ref(k_ref, y, dt, it.clean_surface(ref))
    traj, worst = integ(k, y, dt, it.clean_surface(mech))
    assert float(worst_ref) < 1e-9 and float(worst) < 1e-9
    traj_ref, traj = np.asarray(traj_ref), np.asarray(traj)
    assert traj_ref[-1].sum() > 0.1        # the surface really filled
    # The fixed-step solvers take identical steps on both systems: rounding only.
    # Kvaerno3's PID controller sizes its steps from an error norm over a state
    # twice as long, so the two runs take different steps; measured ~1e-7 apart,
    # inside its rtol of 1e-3. Its identity is the fixed-step one plus that.
    tol = 1e-12 if solver != it.KVAERNO3_SOLVER else 1e-6
    np.testing.assert_allclose(traj[:, :6], traj_ref, rtol=0, atol=tol)
    np.testing.assert_allclose(traj[:, 6:], traj_ref, rtol=0, atol=tol)
    co_ref = np.asarray(prod_ref(k_ref, y, dt, it.clean_surface(ref), "CO"))
    co = np.asarray(prod(k, y, dt, it.clean_surface(mech), "CO"))
    np.testing.assert_allclose(co, co_ref, rtol=0, atol=tol * max(1.0, np.abs(co_ref).max()))


@pytest.mark.parametrize("case", list(WEIGHTS))
def test_identical_site_types_give_the_single_site_steady_state(reference, case):
    """Backward Euler at a long step relaxes to the steady state; both models
    reach the same one, and it is a steady state (dtheta/dt ~ 0)."""
    ref, _, k_ref = reference
    f_s, pairs = WEIGHTS[case]
    mech, parent = extended(f_s, pairs)
    k = _constants(parent)
    y = jnp.tile(jnp.asarray([[0.3, 0.3, 0.02, 0.02]]), (60, 1))
    solver = "backward-euler-damped-20x20"
    integ_ref, _ = it.compile_integrator(ref, solver)
    integ, _ = it.compile_integrator(mech, solver)
    ss_ref = np.asarray(integ_ref(k_ref, y, 50.0, it.clean_surface(ref))[0][-1])
    ss = np.asarray(integ(k, y, 50.0, it.clean_surface(mech))[0][-1])
    dext, _ = it.compile_rhs(mech)
    assert np.max(np.abs(np.asarray(dext(jnp.asarray(ss), y[0], k)))) < 1e-10
    np.testing.assert_allclose(ss[:6], ss_ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(ss[6:], ss_ref, rtol=0, atol=1e-12)


def test_listing_only_same_type_placements_is_the_trap_the_diagnostic_catches(reference):
    """The diagnostic is not vacuous: with only (s, s) and (h, h) placements every
    two-site rate is c_ss + c_hh of the single-site one -- exactly one half at an
    even random split, 0.58 at 0.3/0.7."""
    ref, _, k_ref = reference
    _, rates_ref = it.compile_rhs(ref)
    y = jnp.asarray([0.3, 0.3, 0.02, 0.02])
    phi = np.array([0.05, 0.2, 0.3, 0.05, 0.02, 0.03])
    two_site = [1, 4, 5, 6]
    for f_s, expected in ((0.5, 0.5), (0.3, 0.58)):
        mech, parent = extended(f_s, random_mixing(f_s), placements="same")
        _, rates = it.compile_rhs(mech)
        r = _by_parent(rates(jnp.asarray(np.concatenate([phi, phi])), y, _constants(parent)), parent)
        r0 = np.asarray(rates_ref(jnp.asarray(phi), y, k_ref))
        np.testing.assert_allclose(r[two_site] / r0[two_site], expected, rtol=1e-12)
        np.testing.assert_allclose(r[[0, 2, 3]], r0[[0, 2, 3]], rtol=1e-12)


def test_unequal_coordination_is_not_the_single_site_model(reference):
    """The identity needs the two types to be equivalent on the lattice. With the
    step/hollow count (step sites 4-coordinated, hollows 3) a step site sees
    sum_b c_sb / f_s = 1.25 of the mean pair rate, so identical energetics do
    NOT give the single-site model -- correctly: the types differ in geometry."""
    ref, _, k_ref = reference
    pairs = {("*s", "*s"): 0.125, ("*s", "*h"): 0.125, ("*h", "*h"): 0.625}
    mech, parent = extended(0.2, pairs)
    dext, _ = it.compile_rhs(mech)
    dref, _ = it.compile_rhs(ref)
    y = jnp.asarray([0.3, 0.3, 0.02, 0.02])
    phi = jnp.asarray([0.05, 0.2, 0.3, 0.05, 0.02, 0.03])
    d = np.asarray(dext(jnp.concatenate([phi, phi]), y, _constants(parent)))
    d0 = np.asarray(dref(phi, y, k_ref))
    assert np.max(np.abs(d[:6] - d0)) > 1e-3 * np.max(np.abs(d0))


# ------------------------------------- 2. the bridge to the campaign's RWGS

#: The campaign's frozen RWGS constants (Rh(211), reconciled thermochemistry):
#: ln k_f = ln A - Ea / kT, ln k_r = ln k_f + (dE - T dS) / kT, in bar and s.
KB_EV = 8.617333262e-5
LN_A = 30.380051017241115
EA = [0.0, 0.0, 0.0, 0.0, 0.9518044893100158, 0.729870152471823, 1.109767348461184]
DE = [-0.30895985254028346, -1.1250119471064757, -1.4345645280060126, -0.4355328885033032,
      -0.3573626059178493, -0.48806354658154305, 0.1398265575262485]
DS = [-0.002215888480074623, -0.0013546147069492666, -0.002049023164222418,
      -0.001956780846763746, 0.0, 0.0, 0.0]

#: The campaign's stoichiometry, re-coded by hand: species are fractions of
#: TOTAL sites (x = f phi), '*_s' and '*_h' the vacancies, gas in bar.
HAND_STEPS = [
    ({"CO2_g": 1, "*_s": 1}, {"CO2*_s": 1}),
    ({"H2_g": 1, "*_h": 2}, {"H*_h": 2}),
    ({"CO_g": 1, "*_s": 1}, {"CO*_s": 1}),
    ({"H2O_g": 1, "*_s": 1}, {"H2O*_s": 1}),
    ({"CO2*_s": 1, "*_s": 1}, {"CO*_s": 1, "O*_s": 1}),
    ({"H2O*_s": 1, "*_h": 1}, {"OH*_s": 1, "H*_h": 1}),
    ({"OH*_s": 1, "*_h": 1}, {"O*_s": 1, "H*_h": 1}),
]


def _campaign_constants(T):
    lf = np.array([LN_A - e / (KB_EV * T) for e in EA])
    lr = lf + (np.array(DE) - T * np.array(DS)) / (KB_EV * T)
    return np.exp(lf), np.exp(lr)


def _hand_rhs(x, p, kf, kr, f):
    """Per-total-site plain mass action: rates and d x / dt of each surface species."""
    conc = dict(x)
    conc["*_s"] = f["s"] - sum(v for s, v in x.items() if s.endswith("_s"))
    conc["*_h"] = f["h"] - sum(v for s, v in x.items() if s.endswith("_h"))
    conc.update(p)
    rates = []
    for j, (react, prod) in enumerate(HAND_STEPS):
        fwd = kf[j] * np.prod([conc[s] ** n for s, n in react.items()])
        rev = kr[j] * np.prod([conc[s] ** n for s, n in prod.items()])
        rates.append(fwd - rev)
    dx = {s: 0.0 for s in x}
    for r, (react, prod) in zip(rates, HAND_STEPS):
        for s, n in react.items():
            if s in dx:
                dx[s] -= n * r
        for s, n in prod.items():
            if s in dx:
                dx[s] += n * r
    return np.array(rates), dx


def _example_doc():
    path = SPECS / TWO_SITE_EXAMPLE
    if not path.exists():
        raise AssertionError(
            f"{path} is missing: it comes with schema 0.10.0 of the data standard "
            "(`mechanism.site_pairs`); check out its branch of the same name")
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_two_site_example_validates_under_the_data_standard():
    """The dependency is explicit: the example declares 0.10.0 and carries
    `mechanism.site_pairs`, which only that schema version admits."""
    from tcat_data import validate_model_spec

    report = validate_model_spec(_example_doc())
    assert report.ok, report.render()


def test_the_example_reads_as_the_step_hollow_mechanism_it_declares():
    mech = mk.from_document(_example_doc())
    assert mech.multisite["sites"] == ("*s", "*h")
    np.testing.assert_allclose(mech.multisite["fractions"], [0.2, 0.8])
    weights = [s["site_weight"] for s in mech.steps]
    np.testing.assert_allclose(weights, [0.2, 0.625, 0.2, 0.2, 0.125, 0.125, 0.125])
    assert [s["site_placement"] for s in mech.steps][5] == ("*s", "*h")


@pytest.mark.parametrize("f_s", [0.5, 0.2])
@pytest.mark.parametrize("T", [700.0, 800.0])
def test_random_mixing_reproduces_the_campaigns_per_total_site_mass_action(f_s, T):
    """With c_ab = f_a f_b the library's rates are the hand-coded campaign rates,
    and its per-type derivatives times f are the campaign's d x / dt, at the
    campaign's frozen constants (ln A = 30.4, so the rates span many decades)."""
    doc = _example_doc()
    f = {"s": f_s, "h": 1.0 - f_s}
    doc["mechanism"]["sites"] = [{"name": "*s", "density": f["s"]},
                                 {"name": "*h", "density": f["h"]}]
    doc["mechanism"]["site_pairs"] = [
        {"sites": ["*s", "*s"], "fraction": f["s"] * f["s"]},
        {"sites": ["*s", "*h"], "fraction": f["s"] * f["h"]},
        {"sites": ["*h", "*h"], "fraction": f["h"] * f["h"]}]
    mech = mk.from_document(doc)
    kf, kr = _campaign_constants(T)
    k = jnp.asarray(np.ravel(np.column_stack([kf, kr])))
    p_bar = {"CO2_g": 4.6, "H2_g": 4.6, "CO_g": 0.4, "H2O_g": 0.4}
    y = jnp.asarray([p_bar[f"{g}_g"] for g in mech.gas])
    dtheta, rates = it.compile_rhs(mech)
    hand_name = {a: a.replace("*s", "*_s").replace("*h", "*_h") for a in mech.adsorbates}
    site_of = {a: ("s" if a.endswith("*s") else "h") for a in mech.adsorbates}
    rng = np.random.default_rng(11)
    points = [rng.dirichlet(np.ones(6))[:5] for _ in range(4)]
    points.append(np.array([0.02, 0.01, 0.005, 0.85, 0.005]))      # CO*-rich, as the campaign starts
    for point in points:
        phi = {"CO2*s": point[0], "CO*s": point[3], "O*s": point[1], "OH*s": point[2],
               "H2O*s": point[4], "H*h": 0.6 * (1 - point.sum()) + 0.3}
        theta = jnp.asarray([phi[a] for a in mech.adsorbates])
        x = {hand_name[a]: f[site_of[a]] * phi[a] for a in mech.adsorbates}
        r_hand, dx_hand = _hand_rhs(x, p_bar, kf, kr, f)
        r_ours = np.asarray(rates(theta, y, k))
        scale = np.abs(r_hand).max()
        np.testing.assert_allclose(r_ours, r_hand, rtol=1e-12, atol=1e-13 * scale)
        d_ours = np.asarray(dtheta(theta, y, k))
        for a, d in zip(mech.adsorbates, d_ours):
            assert abs(f[site_of[a]] * d - dx_hand[hand_name[a]]) <= 1e-12 * scale, a


# ------------------------------------------------------- 3. refusals


def _two_site_doc():
    return copy.deepcopy(_example_doc())


def test_a_two_site_step_without_site_pairs_is_refused_by_name():
    doc = _two_site_doc()
    del doc["mechanism"]["site_pairs"]
    with pytest.raises(ValueError, match="no mechanism.site_pairs"):
        mk.from_document(doc)


def test_one_site_steps_on_several_types_need_no_site_pairs():
    doc = _two_site_doc()
    del doc["mechanism"]["site_pairs"]
    doc["mechanism"]["steps"] = [s for s in doc["mechanism"]["steps"]
                                 if s["equation"].count("*") <= 2 and "2 *h" not in s["equation"]]
    mech = mk.from_document(doc)
    assert {s["site_weight"] for s in mech.steps} == {0.2}


@pytest.mark.parametrize("pairs,match", [
    ([{"sites": ["*s", "*s"], "fraction": 0.1}, {"sites": ["*s", "*h"], "fraction": 0.1},
      {"sites": ["*h", "*s"], "fraction": 0.1333}, {"sites": ["*h", "*h"], "fraction": 0.6667}],
     "symmetric"),
    ([{"sites": ["*s", "*s"], "fraction": 0.04}, {"sites": ["*s", "*h"], "fraction": 0.32},
      {"sites": ["*h", "*h"], "fraction": 0.64}], "sum to 1.32"),
    ([{"sites": ["*s", "*t"], "fraction": 0.5}, {"sites": ["*s", "*s"], "fraction": 0.5}],
     "not a declared site"),
    ([{"sites": ["*s", "*s"], "fraction": 0.5}, {"sites": ["*s", "*s"], "fraction": 0.5}],
     "twice"),
    ([{"sites": ["*s", "*s"], "fraction": 1.5}, {"sites": ["*h", "*h"], "fraction": -0.5}],
     r"outside \[0, 1\]"),
])
def test_a_pair_table_that_describes_no_lattice_is_refused(pairs, match):
    doc = _two_site_doc()
    doc["mechanism"]["site_pairs"] = pairs
    with pytest.raises(ValueError, match=match):
        mk.from_document(doc)


def test_a_three_site_step_is_refused_by_name():
    doc = _two_site_doc()
    doc["mechanism"]["steps"].append(
        {"equation": "CO2*s + *s + *h -> CO*s + O*s + *h", "reversible": False})
    with pytest.raises(ValueError, match="occupies 3 sites"):
        mk.from_document(doc)


def test_a_bare_star_beside_two_site_types_is_refused():
    doc = _two_site_doc()
    doc["mechanism"]["steps"][0]["equation"] = "CO2 + * -> CO2*s"
    with pytest.raises(ValueError, match="bare"):
        mk.from_document(doc)


def test_an_adsorbate_on_an_undeclared_site_is_refused():
    doc = _two_site_doc()
    doc["mechanism"]["adsorbates"][0]["site"] = "*t"
    with pytest.raises(ValueError, match="not a declared site"):
        mk.from_document(doc)


def test_a_step_that_moves_a_site_between_types_is_refused():
    doc = _two_site_doc()
    doc["mechanism"]["steps"][0]["equation"] = "CO2 + *h -> CO2*s"
    with pytest.raises(ValueError, match="each site type must be conserved"):
        mk.from_document(doc)


@pytest.mark.parametrize("change,match", [
    (lambda d: d["mechanism"]["steps"][0].update(constraint={"kind": "equilibrated"}),
     "quasi-equilibrated"),
    (lambda d: d["mechanism"]["steps"][0].update(constraint={
        "kind": "thermodynamic_closure", "equilibrated": True}), "quasi-equilibrated"),
    (lambda d: d["mechanism"]["steps"][4].update(rate_law={"site_exponent": -1}), "rate_law"),
    (lambda d: d["mechanism"]["steps"][4].update(rate_law={"denominator": {
        "terms": [{"constant": "Q5", "factors": {"CO*s": 1}}]}}), "rate_law"),
    (lambda d: d["mechanism"].update(quasi_steady=[
        {"species": "O*s", "reference": {"step": 7, "direction": "reverse"}}]), "quasi-steady"),
])
def test_step_kinds_this_body_does_not_carry_on_several_sites_are_refused(change, match):
    doc = _two_site_doc()
    change(doc)
    with pytest.raises(ValueError, match=match):
        mk.from_document(doc)


def _example_mech():
    return mk.from_document(_example_doc())


@pytest.mark.parametrize("call,where", [
    (lambda m: __import__("tcat_kinetics.axial", fromlist=["x"]).compile_axial_integrator(
        m, None, None, {}), "axial bed"),
    (lambda m: __import__("tcat_kinetics.adaptive", fromlist=["x"]).mol_rhs(
        m, None, None, {}), "error-controlled bed"),
    (lambda m: __import__("tcat_kinetics.thermo_model", fromlist=["x"]).build(m, [], {}),
     "joint thermodynamic model"),
    (lambda m: mk.build(m, np.ones(m.n_slots), 700.0), "discopt model"),
    (lambda m: it.verify_against_discopt(m, np.ones(m.n_slots), 700.0), "discopt cross-check"),
])
def test_paths_that_read_one_vacancy_refuse_several_site_types(call, where):
    with pytest.raises(ValueError, match=f"{where}.*does not implement several site types"):
        call(_example_mech())


def test_the_algebraic_rate_bodies_refuse_several_site_types():
    """Unreachable from a specification (the parser refuses the step kinds that
    lead to them), and refused anyway, by name, if reached."""
    import dataclasses

    mech = _example_mech()
    lumped = dataclasses.replace(mech, steps=tuple(
        dict(s, rate_sites=-1) if i == 0 else s for i, s in enumerate(mech.steps)))
    quasi = dataclasses.replace(
        mech, quasi_steady=({"species": "O*s", "index": 3, "reference": (7, "forward")},))
    for fn, m in ((it.compile_rational_rhs, lumped), (it.compile_dae_rhs, mech),
                  (it.compile_quasi_steady_rhs, quasi)):
        with pytest.raises(ValueError, match="does not implement several site types"):
            fn(m)


def test_the_structural_discopt_check_accepts_several_site_types():
    """Element and site balance do not depend on the rate convention, so the
    discopt validator still runs on a multi-site mechanism (typed vacancies)."""
    pytest.importorskip("discopt")
    mech = _example_mech()
    report = mk.validate_with_discopt(mech, np.ones(mech.n_slots), 700.0)
    assert report["ok"], report


def test_a_one_site_mechanism_may_carry_the_trivial_pair_table():
    doc = json.loads((SPECS / "model-spec-co-ox-irreversible.json").read_text())
    plain = mk.from_document(doc)
    doc["mechanism"]["site_pairs"] = [{"sites": ["*", "*"], "fraction": 1.0}]
    with_pairs = mk.from_document(doc)
    assert with_pairs.multisite is None and plain.steps == with_pairs.steps
    doc["mechanism"]["site_pairs"] = [{"sites": ["*", "*"], "fraction": 0.5}]
    with pytest.raises(ValueError, match="sum to 0.5"):
        mk.from_document(doc)


# --------------------------------------------- closure is unchanged


def test_thermodynamic_closure_on_two_site_types_derives_the_one_site_reverse():
    """Both directions carry the same weight, so an equilibrium constant is a
    ratio of constants as on one site, and the closure (a relation among the
    constants and the gas tables, each type's bare site its own cancelling
    reference) derives the same reverse constant as the one-site mechanism."""
    from tcat_kinetics import thermo

    single = json.loads((SPECS / "model-spec-co-ox-reversible.json").read_text())
    two = copy.deepcopy(single)
    body = two["mechanism"]
    body["sites"] = [{"name": "*a", "density": 0.4}, {"name": "*b", "density": 0.6}]
    on = {"CO*": "*a", "CO2*": "*a", "O2*": "*b", "O*": "*b"}
    for a in body["adsorbates"]:
        a["site"] = on[a["name"]]
        a["name"] = a["name"] + on[a["name"]][1]
    equations = ["CO + *a -> CO*a", "O2 + *b -> O2*b", "O2*b + *b -> 2 O*b",
                 "CO*a + O*b -> CO2*a + *b", "CO2*a -> CO2 + *a"]
    for step, eq in zip(body["steps"], equations):
        step["equation"] = eq
    body["site_pairs"] = [{"sites": ["*a", "*a"], "fraction": 0.16},
                          {"sites": ["*a", "*b"], "fraction": 0.24},
                          {"sites": ["*b", "*b"], "fraction": 0.36}]
    m1, m2 = mk.from_document(single), mk.from_document(two)
    assert m1.constant_names == m2.constant_names and m1.derived_names == m2.derived_names
    x = np.linspace(-1.0, 2.0, m1.n_constants)
    for T in (450.0, 500.0):
        e1 = np.asarray(thermo.closure_map(m1, T).extend_log10(jnp.asarray(x)))
        e2 = np.asarray(thermo.closure_map(m2, T).extend_log10(jnp.asarray(x)))
        np.testing.assert_array_equal(e1, e2)


# ------------------------------------- 4. vacancies supplied by the caller


def _random_mixing_example(f_s=0.5):
    doc = _example_doc()
    doc["mechanism"]["sites"] = [{"name": "*s", "density": f_s},
                                 {"name": "*h", "density": 1.0 - f_s}]
    doc["mechanism"]["site_pairs"] = [
        {"sites": [a, b], "fraction": c} for (a, b), c in random_mixing(f_s).items()]
    return mk.from_document(doc)


def test_supplying_the_remainder_vacancies_is_compile_rhs_bit_for_bit():
    mech = _random_mixing_example()
    _, rates = it.compile_rhs(mech)
    rates_at, directional_at = it.compile_multisite_rates(mech)
    kf, kr = _campaign_constants(750.0)
    k = jnp.asarray(np.ravel(np.column_stack([kf, kr])))
    y = jnp.asarray([0.45, 0.45, 0.05, 0.05])
    s_idx = [i for i, a in enumerate(mech.adsorbates) if a.endswith("*s")]
    h_idx = [i for i, a in enumerate(mech.adsorbates) if a.endswith("*h")]
    rng = np.random.default_rng(5)
    for _ in range(5):
        theta = np.zeros(len(mech.adsorbates))
        theta[s_idx] = rng.dirichlet(np.ones(len(s_idx) + 1))[:-1]
        theta[h_idx] = rng.dirichlet(np.ones(len(h_idx) + 1))[:-1]
        theta = jnp.asarray(theta)
        order = [s_idx, h_idx] if mech.multisite["sites"] == ("*s", "*h") else [h_idx, s_idx]
        vac = [1.0 - jnp.sum(theta[jnp.asarray(g)]) for g in order]
        assert np.array_equal(np.asarray(rates_at(theta, vac, y, k)), np.asarray(rates(theta, y, k)))
        fwd, rev = directional_at(theta, vac, y, k)
        assert np.array_equal(np.asarray(fwd - rev), np.asarray(rates(theta, y, k)))


def test_a_supplied_vacancy_keeps_every_digit_near_a_full_site_type():
    """At a step-site vacancy of 1e-12 the remainder 1 - sum(theta) keeps about
    four significant digits; supplied, the forward and reverse rates are exact
    to rounding (checked against 50-digit arithmetic)."""
    mpmath = pytest.importorskip("mpmath")
    mpmath.mp.dps = 50
    mech = _random_mixing_example()
    _, directional_at = it.compile_multisite_rates(mech)
    kf, kr = _campaign_constants(750.0)
    k = np.ravel(np.column_stack([kf, kr]))
    y = np.array([0.45, 0.45, 0.05, 0.05])
    sites = list(mech.multisite["sites"])
    v_s = 1e-12
    share = {"CO2*s": 0.01, "CO*s": 0.95, "O*s": 0.02, "OH*s": 0.015, "H2O*s": 0.005}
    theta = np.array([share[a] if a.endswith("*s") else 0.4 for a in mech.adsorbates])
    scale = (1.0 - v_s) / sum(share.values())
    theta = np.array([t * scale if a.endswith("*s") else t for a, t in zip(mech.adsorbates, theta)])
    vac = [v_s if s == "*s" else 0.6 for s in sites]
    fwd, rev = (np.asarray(v) for v in directional_at(jnp.asarray(theta), vac, jnp.asarray(y), jnp.asarray(k)))
    gas_index = {g: i for i, g in enumerate(mech.gas)}
    for j, step in enumerate(mech.steps):
        for side, kk, part, vacs, gas, got in (
                ("f", k[step["forward_index"]], step["reactants"], step["vacancies_left"], step["gas_reactant"], fwd[j]),
                ("r", None if step["reverse_index"] is None else k[step["reverse_index"]],
                 step["products"], step["vacancies_right"], step["gas_product"], rev[j])):
            if kk is None:
                assert got == 0.0
                continue
            exact = mpmath.mpf(step["site_weight"]) * mpmath.mpf(kk)
            for idx, n in part.items():
                exact *= mpmath.mpf(theta[idx]) ** n
            for where, n in vacs.items():
                exact *= mpmath.mpf(vac[where]) ** n
            if gas is not None:
                exact *= mpmath.mpf(y[gas_index[gas]])
            assert abs(mpmath.mpf(got) - exact) <= 1e-14 * abs(exact), (step["name"], side)


def test_compile_multisite_rates_refuses_a_one_site_mechanism():
    mech, _ = single_site()
    with pytest.raises(ValueError, match="one site type"):
        it.compile_multisite_rates(mech)
