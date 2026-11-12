"""Record the axially dispersed bed's outlet on an INVENTED problem, so the bed is tested
without anyone's measured data.

Everything here is made up and labelled so: a lab-scale bed in round numbers, round
flows, a square-wave CO pulse train at the inlet, and rate constants chosen only so
the trajectory converges on a coarse grid. None of it is a real rig's geometry, flow
or fitted constant. The test that reads the golden (`test_axial_golden.py`) fails when
the recorded `tcat_kinetics` digest is not the running one, with the instruction to
regenerate IN THE SAME COMMIT: unchanged arrays then prove a change to the library
left the bed's computation alone; changed arrays say the bed solver's name now denotes
a different computation, which is a decision, never a side effect.

Run:
    python tests/make_axial_golden.py
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

OUT = HERE / "fixtures" / "golden_axial_synthetic.npz"

#: INVENTED. Round numbers for a small lab bed; no real rig's values.
BED = dict(length_m=0.01, diameter_m=0.004, void_fraction=0.85,
           particle_diameter_m=1.0e-4, catalyst_mass_kg=2.0e-6,
           site_density_mol_per_kg=5.0e-3)
TEMPERATURE_K = 460.0
PRESSURE_PA = 1.0e5
#: INVENTED flows, m3/s: 100 sccm of carrier and 7.5 sccm through the pulsed injector.
SCCM = 1.0e-6 / 60.0
CARRIER_M3_S = 100.0 * SCCM
INJECTOR_M3_S = 7.5 * SCCM
INJECTOR_CO = 0.4
CARRIER_O2 = 0.2
#: INVENTED log10 constants (per-site basis), chosen so every implicit solve converges
#: on this coarse grid (6 nodes, 8 ms steps, Courant below one).
LOG10_K = np.array([4.00, 1.00, 2.00, -1.00, 2.00, 3.00, 1.90, 3.00])
N_NODES = 6
DT = 0.008
DURATION_S = 20.0
PULSE_PERIOD_S = 5.0
#: Every SAMPLE_STRIDE-th outlet row is committed; the SHA-256 covers the rest.
SAMPLE_STRIDE = 50
SPEC_NAME = "model-spec-co-ox-axial-irreversible.json"


def problem():
    """(mech, bed, grid, operators, k, inlet, theta0, c0, reactor) for the invented bed."""
    import jax.numpy as jnp

    from _examples import SPECS
    from tcat_kinetics import axial as ax
    from tcat_kinetics import mechanism as mech_mod

    mech = mech_mod.from_document(json.loads((SPECS / SPEC_NAME).read_text("utf-8")))
    reactor = dict(mech_mod.spec_reactor(mech))
    bed = ax.Bed(**BED)
    grid = ax.AxialGrid(n_nodes=N_NODES, convection=reactor["convection"],
                        outlet=reactor["outlet"])
    total = CARRIER_M3_S + INJECTOR_M3_S
    share = INJECTOR_M3_S / total
    feed = {"CO": INJECTOR_CO * share, "O2": CARRIER_O2 * (1.0 - share), "CO2": 0.0}
    operators = ax.build_operators(
        mech, bed, grid, temperature_K=TEMPERATURE_K, pressure_Pa=PRESSURE_PA,
        feed_mol_frac=feed, total_flow_m3_s=total, dt=DT, carrier="He",
        injector_fraction=INJECTOR_CO, injector_species="CO")
    times = np.arange(0.0, DURATION_S + DT / 2, DT)
    on = (times % PULSE_PERIOD_S) >= PULSE_PERIOD_S / 2
    c_total = operators["concentration_total"]
    fractions = {"CO": np.where(on, INJECTOR_CO * share, 0.0),
                 "O2": np.where(on, CARRIER_O2 * (1.0 - share), CARRIER_O2),
                 "CO2": np.zeros_like(times)}
    inlet = jnp.asarray(np.stack([fractions[g] for g in mech.gas], axis=1) * c_total)
    k = jnp.asarray(10.0 ** LOG10_K)
    theta0, c0 = ax.clean_bed(mech, grid)
    return mech, bed, grid, operators, k, inlet, theta0, c0, reactor


def outlet_and_certificate(solver: str = "backward-euler-damped"):
    """The outlet mole fractions (n_step, n_gas) and the certificate under `solver`."""
    from tcat_kinetics import adaptive
    from tcat_kinetics import axial as ax

    mech, bed, grid, operators, k, inlet, theta0, c0, reactor = problem()
    if solver == "backward-euler-damped":
        integrate, outlet = ax.compile_axial_integrator(
            mech, bed, grid, operators, velocity=reactor["velocity"],
            rate_basis=reactor["rate_basis"])
    elif solver == "kvaerno5-diffrax":
        integrate, outlet = adaptive.compile_kvaerno5_integrator(
            mech, bed, grid, operators, rtol=1e-6, velocity=reactor["velocity"],
            rate_basis=reactor["rate_basis"])
    else:
        raise ValueError(solver)
    conc, certificate = outlet.with_certificate(k, inlet, theta0, c0)
    return (np.asarray(conc, dtype=np.float64) / operators["concentration_total"],
            float(certificate))


def main() -> None:
    from tcat_data.spoke import normalised_source_digest
    from tcat_tool.sdk.identity import package_dir

    outlet, certificate = outlet_and_certificate()
    digest = hashlib.sha256(outlet.tobytes()).hexdigest()
    meta = {
        "kinetics_digest": normalised_source_digest(package_dir("tcat_kinetics"))[0],
        "platform": f"{platform.system()}-{platform.machine()}",
        "solver": "backward-euler-damped",
        "sha256": digest,
        "certificate": certificate,
        "n_grid": int(outlet.shape[0]),
        "sample_stride": SAMPLE_STRIDE,
        "note": "INVENTED bed, flows, inlet and constants; see make_axial_golden.py",
    }
    OUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUT, meta=json.dumps(meta), outlet=outlet[::SAMPLE_STRIDE])
    print(f"wrote {OUT.relative_to(HERE.parent)}: certificate {certificate:.2e}, "
          f"{outlet.shape[0]} rows, sha256 {digest[:12]}")


if __name__ == "__main__":
    main()
