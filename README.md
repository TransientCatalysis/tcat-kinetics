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

Extracted from [`tcat-campaign-coox`](https://github.com/TransientCatalysis/tcat-campaign-coox) on
2026-09-09 with its history (`git filter-repo`, so `git log --follow` reaches the commits that
wrote each module under `tcat_coox/`). The CO-oxidation campaign that exercises it stays there,
as the first **campaign** repository; the measurements that shaped this code are in that
repository's history and in the project's `LESSONS.md`.

## Contract

`tcat-tool-standard/CONTRACT.md` is normative. Versioning: the `version` in `pyproject.toml` and
`src/tcat_kinetics/__init__.py` is the **contract** version -- bump it only when the invocable
surface changes; a code change re-hashes on its own through the digest. Re-run
`tcat-spoke fingerprint` in any commit touching `src/`.

MIT. Copyright (c) 2026 A. J. Medford and the TransientCatalysis collaboration.
