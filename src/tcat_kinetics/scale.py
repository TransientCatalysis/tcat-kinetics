"""The site-count scale of a gradientless fit: sites per total molar flow.

The observable of a gradientless (differential-reactor) fit is a per-site rate times
this factor, so it is what a fitted scale should come out near, and what a held one is
held at. numpy only, on purpose: a data spoke that simulates records computes it
without importing jax or the integrators.
"""

from __future__ import annotations

import math

import numpy as np

#: log10 bounds on the site-count scale factor, sites per total molar flow.
#:
#: The observable is ``S * k_p * theta_P`` (the product-forming step), so S and k_p
#: are degenerate: only their product is determined by the data. Left free over many decades the
#: optimiser walks that degeneracy into a region where the ODE stops being
#: integrable, and every subsequent run fails at its initial point. S is not
#: really unknown, though -- it is catalyst mass times site density over molar
#: flow, and only the site density is uncertain. So it is bounded by physics.
#:
#: The computed value for a given bed comes from `physical_log10_scale`.
#: These bounds allow a hundredfold error in the site density either way, which
#: is far more than any plausible chemisorption uncertainty, and still keeps the
#: fit out of the degenerate region.
LOG10_SCALE_BOUNDS = (-6.0, -1.5)


#: Molar volume at the sccm reference state (0 C, 1 atm), cm3/mol.
SCCM_MOLAR_VOLUME_CM3 = 22414.0


def physical_log10_scale(catalyst_mass_g, site_density_umol_per_g, total_flow_sccm):
    """log10 of sites per total molar flow, from quantities a dataset record states.

    The observable of a gradientless fit is a per-site rate times this factor, so it
    is what a fitted scale should come out near.
    """
    n_sites = catalyst_mass_g * site_density_umol_per_g * 1e-6
    n_dot = total_flow_sccm / SCCM_MOLAR_VOLUME_CM3 / 60.0
    if n_sites <= 0 or n_dot <= 0:
        raise ValueError("catalyst mass, site density, and flow must all be positive")
    return float(np.log10(n_sites / n_dot))


def scale_box(physical: float | None = None) -> tuple[float, float]:
    """The fitted scale's box: `LOG10_SCALE_BOUNDS` where no physical value is known;
    otherwise the same WIDTH centred on the physical value.

    A fixed box is one rig's: an ordinary lab bed (tens of milligrams of catalyst,
    ~100 umol/g, tens of sccm) has a physical scale above the box's upper edge, so a
    fit there pins the scale at the edge and a rate constant absorbs the difference.
    Centring keeps the allowance either way the same and moves it to where the
    record says the answer is.
    """
    if physical is None:
        return LOG10_SCALE_BOUNDS
    half = 0.5 * (LOG10_SCALE_BOUNDS[1] - LOG10_SCALE_BOUNDS[0])
    return (float(physical) - half, float(physical) + half)


def campaign_physical_scale(runs) -> float | None:
    """One physical scale for runs that share one fitted scale: their mean, or None
    unless every run's record states one."""
    values = [getattr(r, "physical_log10_scale", None) for r in runs]
    if not values or any(v is None for v in values):
        return None
    return math.fsum(values) / len(values)


#: Where a dataset record states each quantity the physical scale is computed from.
PHYSICAL_SCALE_FIELDS = {
    "catalyst_mass_g": "protocol.base_conditions.catalyst_mass_g",
    "site_density_umol_per_g": "protocol.base_conditions.bed.site_density_umol_per_g",
    "total_flow_sccm": "protocol.base_conditions.total_flow_sccm",
}


def record_log10_scale(document: dict) -> tuple[float | None, list[str]]:
    """``(physical log10 scale, [])`` from a dataset record, or ``(None, missing fields)``.

    The flow through the bed is the carrier (`total_flow_sccm`, see
    `axial_conditions` for the naming) plus the pulsed injector when the record
    states one. Site density is read from the bed block, the only place the
    protocol schema gives it a field.
    """
    base = (document.get("protocol") or {}).get("base_conditions") or {}
    values = {
        "catalyst_mass_g": base.get("catalyst_mass_g"),
        "site_density_umol_per_g": (base.get("bed") or {}).get("site_density_umol_per_g"),
        "total_flow_sccm": base.get("total_flow_sccm"),
    }
    missing = [PHYSICAL_SCALE_FIELDS[k] for k, v in values.items() if v is None]
    if missing:
        return None, missing
    flow = float(values["total_flow_sccm"]) + float(base.get("injector_sccm") or 0.0)
    return physical_log10_scale(float(values["catalyst_mass_g"]),
                                float(values["site_density_umol_per_g"]), flow), []


def fitted_scale_box(scale_policy: dict | None) -> tuple[float, float]:
    """The scale box a recorded fit actually used on one run, from its `scale_policy`.

    A tool that rebuilds a fit's problem (a profile walk, a design's prior box) must
    use the box the fitter enforced, not a second copy of the default: since the
    `scale` parameter landed the fitter centres the box on the record's physical
    value, so `LOG10_SCALE_BOUNDS` is the fitter's box only for a record that states
    none. Read in order: the recorded `bounds`; else a box centred on the recorded
    `physical_log10_scale` (what the fitter does with one); else the default box --
    which is also what a report minted before `scale_policy` carried bounds used.
    """
    policy = scale_policy or {}
    bounds = policy.get("bounds")
    if bounds is not None:
        lower, upper = (float(b) for b in bounds)
        if not lower < upper:
            raise ValueError(f"scale_policy.bounds {bounds!r} is not an interval")
        return lower, upper
    return scale_box(policy.get("physical_log10_scale"))
