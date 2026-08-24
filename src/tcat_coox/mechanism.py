"""The five-step Langmuir-Hinshelwood CO oxidation mechanism.

This is the `co-ox-5step` capability in the hub's models registry. That registry
entry is currently BLOCKED on exactly the question this module has to answer, so
the answer is written down here rather than left implicit:

    PSU's MATLAB fits ten constants and derives the reverse surface-reaction
    constant from the other nine plus an overall equilibrium constant from
    Shomate polynomials. Kitchin's discopt model makes steps 4 and 5
    irreversible and fits eight. Those are different models.

**This spoke implements the eight-constant irreversible-4-and-5 variant**, to
match the fit that has actually been run against real data. Anything else fitted
under the same capability name would collide with these artifacts in the store,
so if the project settles on the ten-constant closure instead, this needs a NEW
capability name -- not an edit here.

The mechanism is declared as a discopt-mkm spec rather than built with the
operator DSL because a spec is data: it round-trips, it is validated with real
error messages, and it can be written into a provenance record. discopt-mkm's own
guidance says to pass a spec and never hand-write the DSL.
"""

from __future__ import annotations

# Gas activities are MOLE FRACTIONS and rates are per active site, so k1/k2 carry
# (mole fraction)^-1 s^-1 and the rest s^-1. R is declared in J/mol/K, which fixes
# the energy unit of anything discopt reports back.
R_J_PER_MOL_K = 8.314

#: Free rate constants, in the order the fitter packs them. k_-4 and k_-5 are
#: absent because steps 4 and 5 are irreversible in this variant.
CONSTANT_NAMES = ("k1", "k_1", "k2", "k_2", "k3", "k_3", "k4", "k5")

#: What each constant multiplies, for error messages and reports.
CONSTANT_MEANINGS = {
    "k1": "CO adsorption",
    "k_1": "CO desorption",
    "k2": "O2 adsorption",
    "k_2": "O2 desorption",
    "k3": "O2 dissociation",
    "k_3": "O recombination",
    "k4": "surface reaction CO* + O* -> CO2* + *",
    "k5": "CO2 desorption",
}

#: Coverage state vector order. The vacancy is not a state: it is
#: 1 - sum(coverages), which keeps the site balance exact by construction rather
#: than as something the integrator has to conserve.
STATE_NAMES = ("theta_CO", "theta_O2", "theta_O", "theta_CO2")


def spec(constants, temperature_K, *, co_mol_frac=0.0, o2_mol_frac=0.0):
    """Build the discopt-mkm model spec for one temperature.

    `constants` is a sequence in CONSTANT_NAMES order. The gas mole fractions
    set the reactor's feed; for a transient solve they are placeholders, since
    the driving signal comes from the measured trace instead.
    """
    if len(constants) != len(CONSTANT_NAMES):
        raise ValueError(
            f"expected {len(CONSTANT_NAMES)} constants {CONSTANT_NAMES}, "
            f"got {len(constants)}"
        )
    k1, km1, k2, km2, k3, km3, k4, k5 = (float(c) for c in constants)

    return {
        "name": "co_ox_5step",
        "T": float(temperature_K),
        "R": R_J_PER_MOL_K,
        "sites": [{"name": "*", "density": 1.0}],
        "gas": [{"name": "CO"}, {"name": "O2"}, {"name": "CO2"}],
        "adsorbates": [
            {"name": "CO*", "site": "*"},
            {"name": "O2*", "site": "*"},
            {"name": "O*", "site": "*"},
            {"name": "CO2*", "site": "*", "composition": {"C": 1, "O": 2}},
        ],
        "reactions": [
            {"equation": "CO + * <=> CO*", "kf": k1, "Keq": k1 / km1,
             "name": "S1 CO adsorption"},
            {"equation": "O2 + * <=> O2*", "kf": k2, "Keq": k2 / km2,
             "name": "S2 O2 adsorption"},
            {"equation": "O2* + * <=> 2 O*", "kf": k3, "Keq": k3 / km3,
             "name": "S3 O2 dissociation"},
            {"equation": "CO* + O* -> CO2* + *", "kf": k4,
             "name": "S4 surface reaction"},
            {"equation": "CO2* -> CO2 + *", "kf": k5,
             "name": "S5 CO2 desorption"},
        ],
        "reactor": {
            "type": "differential",
            "pressures": {
                "CO": float(co_mol_frac),
                "O2": float(o2_mol_frac),
                "CO2": 0.0,
            },
        },
    }


def build(constants, temperature_K, **kwargs):
    """Instantiate the discopt-mkm model.

    Returns the ``(model, reactor)`` pair `from_spec` produces -- the reactor is
    a separate object because the same mechanism can be posed in a differential
    reactor, a CSTR, or a batch reactor without being redeclared.
    """
    import discopt.mkm as mk

    return mk.from_spec(spec(constants, temperature_K, **kwargs))


def validate_spec(constants, temperature_K, **kwargs):
    """Run discopt-mkm's own validator: parse, element balance, site balance.

    Called before any solve. discopt-mkm's guidance is to call `validate` first,
    and it is cheap insurance against a mechanism that integrates happily while
    quietly not conserving carbon.
    """
    import discopt.mkm as mk

    return mk.agent.validate(spec(constants, temperature_K, **kwargs))
