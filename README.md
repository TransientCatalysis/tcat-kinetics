# tcat-kinetics

The kinetics library behind the tcat tools: mechanisms, integrators (gradientless, axially dispersed bed, error-controlled), transport, inlet reconstruction, thermochemistry. Mints nothing.

A **library** (`ARCHITECTURE.md` in the tool standard: tools mint, libraries compute, campaigns combine). It mints no artifact; every tool that imports it lists it in `Tool.libraries`, so its normalised source digest folds into that tool's identity and a change here re-hashes exactly the tools that use it.

## Install

```bash
pip install "git+https://github.com/TransientCatalysis/tcat-data-standard.git@main"
pip install "git+https://github.com/TransientCatalysis/tcat-tool-standard.git@main"   # private: token
pip install -e ".[fit,dev]"
```

## Where it came from

Extracted on 2026-09-09 from the project's first campaign repository, a CO-oxidation
study that is private because it analyses unpublished data. The axially dispersed bed
model and its transport and inlet closures are a port of Penn State's MATLAB reactor
model, and the mechanism treatment follows J. Kitchin's reference fit.

## What the parser refuses

A mechanism is a `model-spec` document. The schema admits more than the rate bodies compute,
so `mechanism.from_document` refuses by name, naming the step: a `constraint.kind` other than
`thermodynamic_closure` or `equilibrated` (a `fixed` reverse constant is not implemented), two
gas species on one side of a step, and a gas stoichiometric coefficient other than 1. Each used
to integrate a different model under the specification's id with no error. Every rate body
also refuses a constant vector whose length is not the mechanism's slot count, at trace time:
JAX clamps an out-of-range index instead of raising.

## Integrators

| integrator | where | certificate |
|---|---|---|
| `integrate.compile_integrator` | the gradientless reactor: SDIRK2 (default), backward Euler by name, and the experimental Kvaerno3 | worst Newton residual, admissible at or below `NEWTON_ADMISSIBLE` (1e-6) |
| `axial.compile_axial_integrator` | the axially dispersed bed (`backward-euler-damped`, or `surface_step="backward-euler-gated-20x20"`): Strang split, first order in `dt` | worst Newton residual; `integrate.feasibility` reports per-step negativity, which the residual cannot see; `bed_start="carrier"` starts from the declared carrier stream (`build_operators(carrier_mol_frac=...)`) over its equilibrium surface -- the Boltzmann coverages of `boltzmann.equilibrium_guess`, polished by a projected hold -- instead of an empty bed, and folds the start's residual and any distance outside the simplex into the certificate (`feed`, 0.4.0, is withdrawn) |
| `adaptive.compile_kvaerno5_integrator` | the same bed under Kvaerno5 with error control (`kvaerno5-diffrax`, the `adaptive` extra): the bed solver for numbers to quote | 0 or +inf; rejected steps apart (`outlet.rejected_steps`) |

`compile_integrator` is cached per (mechanism document, solver). A bed specification that
names no outlet closure gets the conservative `convective` one (`axial.DEFAULT_OUTLET`); the
reference's `psu` closure has to be asked for. The superficial velocity defaults to
`psu-variable` (`axial.DEFAULT_VELOCITY`), which reproduces the reference model's velocity
treatment: opening the pulsed injector raises the total molar flow, so the velocity rises
with it and each species is also convected by the resulting expansion gradient. That is a
physical model, not a numerical artifact of the reference, and it matters most for oxygen,
whose inlet the pulse dilutes. `velocity: frozen` holds the velocity at its feed value: the
alternative, cheaper, and useful for measuring how much a fit depends on the expansion
term. The bed is tested on an INVENTED problem that
ships with the repository (`tests/make_axial_golden.py`): its default solver bit for bit, and
its first-order convergence toward Kvaerno5. diffrax is optional, and an error-controlled
solver without it is a named refusal with the install line.

## The site-count scale

`tcat_kinetics.scale` (numpy only, so a data spoke can import it without jax):
`physical_log10_scale` (sites per total molar flow), `record_log10_scale` (read from a dataset
record, naming any field it lacks) and `scale_box` (the fitted scale's box, centred on the
physical value when there is one).

## Tests

```bash
python -m pytest -q        # refuses to start without the data standard's examples
```

The tests read `tcat-data-standard/examples/` from a sibling checkout, or from
`TCAT_STANDARD_EXAMPLES`; without them the session refuses rather than skips. Regenerate
`tests/fixtures/golden_gradientless.npz` and `golden_axial_synthetic.npz` (their scripts are
beside them) in any commit touching `src/`, and say whether the arrays moved.

## Quasi-equilibrated steps

A step whose `constraint.kind` is `equilibrated` has no rate constants: k_i and k_-i have gone
to infinity at a fixed ratio, and that ratio, `K{i}`, is the one free parameter it keeps
(packed in step order). Its net rate is an unknown of an algebraic constraint, not a rate law,
so the gradientless integrator solves such a mechanism as an **index-1 DAE** inside the same
backward-Euler step (`integrate.compile_dae_rhs`, `_make_dae_step`), under the same solver
name; for a mechanism without such steps nothing changed, bit for bit
(`tests/test_gradientless_golden.py`). The bed, the error-controlled solver, the simultaneous
transcription and thermodynamic closure **refuse** an equilibrated step by name
(`mechanism.require_kinetic_steps`) rather than run it forward-only, which is what the parser
silently did before 2026-09-28. The cross-check is the large-rate limit of the parent
mechanism (`tests/test_equilibrated.py`), since discopt cannot integrate the child. Each
step's Newton solve starts from the previous solution, not from an explicit step through
the kinetic steps: where the algebraic system has more than one root, that is what keeps
the child on its parent's branch.

## Several site types

A mechanism that declares more than one entry in `mechanism.sites` is read as several site
types (`mechanism._parse_multisite`; schema 0.10.0 of the data standard for
`mechanism.site_pairs`). Each adsorbate's coverage is a fraction of its OWN site type, and
each type has its own vacancy, written in equations as the site's name (`*s`, `*h`; a bare
`*` is refused there). Rates are per TOTAL site: a step on one site of type a is weighted by
the site fraction f_a (`sites[].density`, normalised); a step on the ordered pair (a, b) by
the pair fraction c_ab from `site_pairs` (the fraction of all ordered neighbour pairs that are
(a, b): symmetric, summing to 1). Both directions carry the same weight, so equilibrium
constants and thermodynamic closure keep their one-site meaning, and a coverage on type a
moves as 1/f_a times its stoichiometric sum. An equation is one ordered placement: a mirror
placement is a separate step. Random mixing (c_ab = f_a f_b) is plain mass action on
coverages per total site. Two identical, equally coordinated types with every placement
listed give the single-site model at any split (`tests/test_multisite.py`).

Implemented on `compile_rhs` and the gradientless integrators (backward Euler, SDIRK2,
Kvaerno3). Refused by name: a step on more than two sites, a two-site step without
`site_pairs`, a step that moves a site between types, quasi-steady species, equilibrated
steps, a `rate_law`, the axial and Kvaerno5 beds, the joint thermodynamic model, and the
discopt model and cross-check (`validate_with_discopt`, which checks structure only, runs).
A mechanism with one site type is unchanged, bit for bit.

`integrate.compile_multisite_rates(mech)` returns the net and directional rates with the
vacancies passed in rather than computed as 1 - sum(theta), for callers that solve for
coverages themselves and need the vacancy to full relative precision when it is small.

## Contract

`tcat-tool-standard/CONTRACT.md` is normative. Versioning: the `version` in `pyproject.toml` and
`src/tcat_kinetics/__init__.py` is the **contract** version -- bump it only when the invocable
surface changes; a code change re-hashes on its own through the digest. Re-run
`tcat-spoke fingerprint` in any commit touching `src/`.

MIT. Copyright (c) 2026 A. J. Medford and the TransientCatalysis collaboration.
