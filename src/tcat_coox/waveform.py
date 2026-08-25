"""Synthesize the driving signal a candidate PRBS experiment would produce.

Design has no measurement: `tcat-fit` reads the driving gas fractions out of a
dataset, but a candidate experiment exists only as protocol parameters, so the
design tool must GENERATE the (n_grid, n_gas) array the forward model consumes.
This is the piece that existed nowhere in the project -- every workbook arrived
with the waveform already executed.

Only the `lfsr` waveform form is synthesized. That is a design decision, not a
gap: a design tool PROPOSES an experiment, so it knows the generator state by
construction and must emit a reproducible spec -- which is what the `lfsr` form
is for. The `recorded` and `reconstructed` forms describe what already happened
and cannot be proposed.

The square wave is smoothed by a first-order mixing lag before it reaches the
catalyst. The reference notebook found that driving the model with an idealized
square wave capped its fit against measured data at R^2 ~ 0.5, because the real
inlet is smeared by upstream mixing; a design computed against an unsmeared wave
would overestimate the high-frequency information the reactor can actually
deliver. The default lag (1.4 s) is the gas-mixing time constant the reference
notebook extracted from this reactor's measured CO response -- a PROTOTYPE value
recorded in every design report, to be replaced by a Rioux-lab measurement.
"""

from __future__ import annotations

import numpy as np

#: First-order inlet mixing time constant, seconds. PROTOTYPE -- see module
#: docstring. Recorded in design provenance so a future measured value produces
#: distinguishable artifacts.
DEFAULT_MIXING_TAU_S = 1.4


def lfsr_bits(register_length: int, taps: list[int], seed: int, n_bits: int) -> np.ndarray:
    """Maximal-length LFSR bit sequence.

    Same algorithm as the data standard's example generator, re-implemented here
    rather than imported because the standard's copy lives in an examples script,
    not its package -- and the two are tested against each other, so a divergence
    fails loudly instead of silently designing a different waveform than the
    spec describes.
    """
    state = [(seed >> i) & 1 for i in range(register_length)]
    if not any(state):
        raise ValueError("LFSR seed must be non-zero")
    out = np.empty(n_bits, dtype=float)
    for i in range(n_bits):
        out[i] = state[-1]
        feedback = 0
        for tap in taps:
            feedback ^= state[tap - 1]
        state = [feedback] + state[:-1]
    return out


def default_taps(register_length: int) -> list[int]:
    """A maximal-length tap set per register length.

    One canonical choice per length, so a candidate is fully determined by
    (register_length, seed) and the grid does not explode over equivalent tap
    polynomials. These are standard maximal-length polynomials.
    """
    table = {
        3: [3, 2], 4: [4, 3], 5: [5, 3], 6: [6, 5],
        7: [7, 6], 8: [8, 6, 5, 4], 9: [9, 5], 10: [10, 7],
    }
    if register_length not in table:
        raise ValueError(f"no canonical taps recorded for register length {register_length}")
    return table[register_length]


def synthesize(mech, parameters: dict, base_conditions: dict, dt: float) -> np.ndarray:
    """The (n_grid, n_gas) driving array for one candidate, in mechanism gas order.

    The modulated species follows the smoothed PRBS between `low_mol_frac` and
    `high_mol_frac`; every other gas the mechanism names is held at its
    `base_conditions.feed_mol_frac` value (absent means zero, which is correct
    for a product). Gradientless-reactor convention, matching the fit: the
    catalyst sees this composition directly.
    """
    wave = parameters["waveform"]
    if wave.get("form") != "lfsr":
        raise ValueError(
            f"can only synthesize the lfsr form; got {wave.get('form')!r}. A design "
            "tool proposes experiments, and only a generator spec is proposable."
        )

    bits = lfsr_bits(wave["register_length"], wave["taps"], wave["seed"], wave["n_bits"])
    bit_period = float(wave["bit_period_s"])
    n_grid = int(round(wave["n_bits"] * bit_period / dt))

    index = np.minimum((np.arange(n_grid) * dt / bit_period).astype(int),
                       wave["n_bits"] - 1)
    low = float(parameters["low_mol_frac"])
    high = float(parameters["high_mol_frac"])
    square = low + (high - low) * bits[index]

    tau = float(parameters.get("mixing_tau_s", DEFAULT_MIXING_TAU_S))
    modulated = _first_order_lag(square, dt, tau) if tau > 0 else square

    feed = base_conditions.get("feed_mol_frac", {})
    species = parameters.get("species", "CO")
    columns = []
    for gas in mech.gas:
        if gas == species:
            columns.append(modulated)
        else:
            columns.append(np.full(n_grid, float(feed.get(gas, 0.0))))
    return np.stack(columns, axis=1)


def _first_order_lag(signal: np.ndarray, dt: float, tau: float) -> np.ndarray:
    """Exponential smoothing: dy/dt = (u - y)/tau, exact per-step update."""
    alpha = 1.0 - np.exp(-dt / tau)
    out = np.empty_like(signal)
    level = signal[0]
    for i, u in enumerate(signal):
        level += alpha * (u - level)
        out[i] = level
    return out
