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

## Contract

`tcat-tool-standard/CONTRACT.md` is normative. Versioning: the `version` in `pyproject.toml` and
`src/tcat_kinetics/__init__.py` is the **contract** version -- bump it only when the invocable
surface changes; a code change re-hashes on its own through the digest. Re-run
`tcat-spoke fingerprint` in any commit touching `src/`.

MIT. Copyright (c) 2026 A. J. Medford and the TransientCatalysis collaboration.
