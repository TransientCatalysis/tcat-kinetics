"""Reconstructing the reactor inlet from the co-fed inert tracer.

**The valve schedule was never logged.** Section 1.4 of the September agenda asks PSU
to start logging it; until they do, the only record of what entered the bed is the
argon channel, and a reactor model that integrates from an inlet has to have one.

Argon is co-fed with CO in the pulsed stream at a fixed 10:1 ratio (50% CO / 5% Ar in
helium) and does not react, so its outlet trace is the switching function convolved
with the bed's own transport -- and nothing else. That makes it a direct measurement
of the input, up to that convolution.

**PSU invert the convolution by a pure time shift**, `t -> t - tau`, with tau the
empty-bed residence time. That is exact for plug flow and approximate here (the bed
disperses as well as delays), and it is what their published constants were fitted
against, so it is what `method="tracer-shift"` does. A genuine deconvolution through
the dispersion operator is the obvious refinement and is deliberately not the default:
changing the inlet changes what "reproduce PSU's fit" means, so it has to be a
separate, named, hashed choice rather than an improvement applied on the way past.

The tracer buys a second thing that is easy to miss. Opening the injector raises the
*total* flow, so it dilutes the carrier: the oxygen inlet is not constant during a
pulse. Argon fixes the total flow too, because helium is conserved.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

#: The implemented reconstruction methods. `tracer-shift` is PSU's. Anything else
#: must be refused rather than approximated, because the inlet is an input to every
#: fitted constant downstream.
METHODS = ("tracer-shift",)


def tracer_shift(tracer_time_s, tracer_fraction, target_time_s, *,
                 residence_time_s: float):
    """Inlet mole fraction of the tracer on `target_time_s`.

    Shift the measured outlet back by one empty-bed residence time and interpolate
    onto the integration grid. PCHIP rather than a spline because the tracer trace is
    a switched square wave smeared by transport: a cubic spline overshoots at every
    edge, and an overshoot here becomes a negative concentration in the bed.
    """
    t = np.asarray(tracer_time_s, dtype=float)
    y = np.asarray(tracer_fraction, dtype=float)
    if t.shape != y.shape:
        raise ValueError(
            f"tracer_time_s {t.shape} and tracer_fraction {y.shape} differ in shape"
        )
    if t.size < 2:
        raise ValueError("tracer reconstruction needs at least two samples")
    shifted = t - residence_time_s
    # HOLD the edge values outside the measured window instead of extrapolating.
    # The conditioning period predates the first sample by a minute, and a cubic
    # extrapolated across a minute is an invention; the first measured value is
    # the only defensible statement about it. The reference does the same thing
    # by prepending t=0 carrying the first sample.
    target = np.clip(np.asarray(target_time_s, dtype=float),
                     shifted[0], shifted[-1])
    return PchipInterpolator(shifted, y, extrapolate=False)(target)


def reconstruct(tracer_time_s, tracer_fraction, target_time_s, *,
                residence_time_s: float,
                injector_fractions: dict,
                carrier_fractions: dict,
                tracer: str = "Ar",
                carrier_flow: float,
                method: str = "tracer-shift") -> dict:
    """Inlet mole fractions of every fed species, on `target_time_s`.

    `injector_fractions` is the composition of the pulsed stream (e.g.
    ``{"CO": 0.5, "Ar": 0.05}``), `carrier_fractions` that of the steady stream
    (``{"O2": 0.2}``). `carrier_flow` is the carrier's volumetric flow in any unit --
    only its ratio to the reconstructed injector flow is used.

    Returns ``{species: array}`` plus ``"total_flow"``, the reconstructed volumetric
    flow on the same grid. Species fed by neither stream are absent, not zero: a
    caller that wants CO2 held at zero should say so, because "absent from the feed"
    and "fed at zero" become different statements the moment a mechanism has a
    CO2-containing feed.
    """
    if method not in METHODS:
        raise ValueError(
            f"inlet reconstruction method {method!r} is not implemented; this spoke "
            f"implements {list(METHODS)}"
        )
    if tracer not in injector_fractions:
        raise KeyError(
            f"tracer {tracer!r} is not in injector_fractions "
            f"{sorted(injector_fractions)}; the tracer must be co-fed with the "
            "pulsed stream or it measures nothing about the switching"
        )
    f_tracer = float(injector_fractions[tracer])
    if f_tracer <= 0.0:
        raise ValueError(f"injector fraction of the tracer {tracer!r} must be > 0")

    y_tracer = tracer_shift(tracer_time_s, tracer_fraction, target_time_s,
                            residence_time_s=residence_time_s)
    # A tracer fraction at or above its injector fraction would mean the injector
    # stream reached the detector undiluted, so the flow ratio below would divide by
    # zero or go negative. Clip rather than fail: the measured trace has noise, and a
    # single sample grazing the ceiling is not a reason to refuse the whole run.
    y_tracer = np.clip(y_tracer, 0.0, f_tracer * (1.0 - 1e-9))

    # Helium is conserved, so the injector's share of the total flow follows from the
    # tracer dilution alone: y_tracer = f_tracer * Q_inj / (Q_inj + Q_carrier).
    injector_flow = carrier_flow * y_tracer / (f_tracer - y_tracer)
    total_flow = carrier_flow + injector_flow

    out = {}
    for name, fraction in injector_fractions.items():
        out[name] = float(fraction) * injector_flow / total_flow
    for name, fraction in carrier_fractions.items():
        if name in out:
            raise ValueError(
                f"{name!r} is fed by both the injector and the carrier; this "
                "reconstruction assumes each species comes from one stream"
            )
        out[name] = float(fraction) * carrier_flow / total_flow
    out["total_flow"] = total_flow
    return out
