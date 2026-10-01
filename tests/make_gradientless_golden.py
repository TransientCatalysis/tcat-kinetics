"""Record the gradientless integrator's output, so a change to it can PROVE it changed nothing.

The differential-reactor integrator is about to grow a second code path (an
index-1 DAE for mechanisms carrying `equilibrated` steps). That path must not
exist for a mechanism without such steps -- not "agree to tolerance", not exist.
This golden is the instrument: it records the trajectory and the CO2 production
of the eight-constant irreversible CO-oxidation example on the stiff switching
feed the step tests use, under BOTH named Newton budgets, and the test that reads
it fails when the recorded `tcat_kinetics` digest is not the running one, with
the instruction to regenerate IN THE SAME COMMIT. Unchanged arrays then prove
the change identity-preserving; changed arrays say the solver name now denotes
a different computation (fragile 2), which is a version decision, never a side
effect.

Same shape as `tcat-campaign-coox/scripts/make_axial_golden.py`, for the same
reason; kept in the library because the gradientless path IS the library's.

Run:
    python tests/make_gradientless_golden.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

OUT = HERE / "fixtures" / "golden_gradientless.npz"
DT = 0.05
#: Every 50th row of the 2001-row trajectory: enough numbers to localise a
#: discrepancy without committing the whole array. The SHA-256 covers the rest.
SAMPLE_STRIDE = 50


def golden_entry(solver: str) -> dict:
    import jax.numpy as jnp

    from tcat_kinetics import integrate as it
    from test_integrate_step import SATURATED_LOG10_K, _mech, _switching_gas

    mech = _mech()
    integrate, production = it.compile_integrator(mech, solver=solver)
    k = 10.0 ** jnp.asarray(SATURATED_LOG10_K[: mech.n_constants])
    y = _switching_gas()
    theta0 = jnp.zeros(len(mech.adsorbates))
    traj, worst = integrate(k, y, DT, theta0)
    traj = np.asarray(traj, dtype=np.float64)
    co2 = np.asarray(production(k, y, DT, theta0, "CO2"), dtype=np.float64)
    digest = hashlib.sha256()
    digest.update(traj.tobytes())
    digest.update(co2.tobytes())
    return {
        "sha256": digest.hexdigest(),
        "certificate": float(worst),
        "n_grid": int(traj.shape[0]),
        "trajectory_sample": traj[::SAMPLE_STRIDE],
        "co2_sample": co2[::SAMPLE_STRIDE],
    }


def main() -> None:
    import platform as _platform

    from tcat_data.spoke import normalised_source_digest
    from tcat_tool.sdk.identity import package_dir

    from tcat_kinetics import integrate as it

    payload = {
        "dt": DT,
        "sample_stride": SAMPLE_STRIDE,
        "kinetics_digest": normalised_source_digest(package_dir("tcat_kinetics"))[0],
        "platform": f"{_platform.system()}-{_platform.machine()}",
        "solvers": sorted(it.NEWTON_BUDGETS),
    }
    arrays = {}
    for solver in sorted(it.NEWTON_BUDGETS):
        entry = golden_entry(solver)
        payload[solver] = {"sha256": entry["sha256"], "certificate": entry["certificate"],
                           "n_grid": entry["n_grid"]}
        arrays[f"{solver}_trajectory"] = entry["trajectory_sample"]
        arrays[f"{solver}_co2"] = entry["co2_sample"]
        print(f"{solver}: sha256 {entry['sha256'][:12]}  certificate {entry['certificate']:.3e}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, meta=json.dumps(payload), **arrays)
    print(f"wrote {OUT}  (tcat_kinetics {payload['kinetics_digest'][:8]}, {payload['platform']})")


if __name__ == "__main__":
    main()
