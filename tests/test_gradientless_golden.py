"""The gradientless integrator produces the recorded output, bit for bit.

Exists so that a change to `integrate.py` can PROVE it changed nothing for a
mechanism without `equilibrated` steps. The DAE path added for such steps must
be a path that does not exist otherwise -- and "does not exist" is a claim these
arrays can test, where "agrees to tolerance" would let a rearranged reduction or
a hoisted jit move the trajectory in the last bits and call it the same solver.

The recorded `tcat_kinetics` digest dates the golden. When it is not the running
one, regenerate in the same commit (`tests/make_gradientless_golden.py`): unchanged
arrays prove the change identity-preserving; moved arrays mean the solver name
now denotes a different computation, which fragile 2 says is a version decision.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

GOLDEN = HERE / "fixtures" / "golden_gradientless.npz"
SPECS = HERE.parents[1] / "tcat-data-standard" / "examples"

pytestmark = pytest.mark.skipif(
    not (GOLDEN.exists() and (SPECS / "model-spec-co-ox-irreversible.json").exists()),
    reason="golden not built or spec examples not generated; run tests/make_gradientless_golden.py",
)


@pytest.fixture(scope="module")
def golden():
    with np.load(GOLDEN) as z:
        meta = json.loads(str(z["meta"]))
        arrays = {k: z[k] for k in z.files if k != "meta"}
    return meta, arrays


def _on_recording_platform(meta) -> bool:
    import platform
    return meta.get("platform") == f"{platform.system()}-{platform.machine()}"


def test_the_golden_was_recorded_by_the_running_kinetics_source(golden):
    from tcat_data.spoke import normalised_source_digest
    from tcat_tool.sdk.identity import package_dir

    meta, _ = golden
    running = normalised_source_digest(package_dir("tcat_kinetics"))[0]
    assert meta["kinetics_digest"] == running, (
        f"golden recorded at tcat_kinetics digest {meta['kinetics_digest'][:8]}, running "
        f"{running[:8]}: regenerate tests/fixtures/golden_gradientless.npz in the same "
        "commit as the kinetics change (tests/make_gradientless_golden.py). If the arrays "
        "do not move, the change is proven identity-preserving; if they do, say so.")


def test_every_named_newton_budget_is_in_the_golden(golden):
    """A solver name that is not recorded cannot be proven unchanged."""
    from tcat_kinetics import integrate as it

    meta, _ = golden
    assert sorted(it.NEWTON_BUDGETS) == meta["solvers"]


@pytest.mark.parametrize("solver", ["backward-euler-damped-6x6", "backward-euler-damped-20x20"])
def test_the_gradientless_integrator_reproduces_the_golden_bit_for_bit(golden, solver):
    import jax.numpy as jnp

    from tcat_kinetics import integrate as it
    from test_integrate_step import SATURATED_LOG10_K, _mech, _switching_gas

    meta, arrays = golden
    mech = _mech()
    integrate, production = it.compile_integrator(mech, solver=solver)
    k = 10.0 ** jnp.asarray(SATURATED_LOG10_K[: mech.n_constants])
    y = _switching_gas()
    theta0 = jnp.zeros(len(mech.adsorbates))
    traj, worst = integrate(k, y, meta["dt"], theta0)
    traj = np.asarray(traj, dtype=np.float64)
    co2 = np.asarray(production(k, y, meta["dt"], theta0, "CO2"), dtype=np.float64)
    assert traj.shape[0] == meta[solver]["n_grid"]

    stride = meta["sample_stride"]
    if _on_recording_platform(meta):
        np.testing.assert_array_equal(traj[::stride], arrays[f"{solver}_trajectory"],
                                      err_msg=f"{solver}: trajectory sample")
        np.testing.assert_array_equal(co2[::stride], arrays[f"{solver}_co2"],
                                      err_msg=f"{solver}: CO2 production sample")
        digest = hashlib.sha256()
        digest.update(traj.tobytes())
        digest.update(co2.tobytes())
        assert digest.hexdigest() == meta[solver]["sha256"], f"{solver}: full trajectory differs"
        assert float(worst) == meta[solver]["certificate"]
    else:
        # Another CPU architecture: XLA differs in the last bits (the axial
        # golden measured ~1e-15 relative across Mac/Linux). A change in what
        # the solver COMPUTES moves these by orders of magnitude more.
        np.testing.assert_allclose(traj[::stride], arrays[f"{solver}_trajectory"],
                                   rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(co2[::stride], arrays[f"{solver}_co2"],
                                   rtol=1e-12, atol=1e-15)
        assert float(worst) < 1e-9
