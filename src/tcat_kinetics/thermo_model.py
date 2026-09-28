"""The thermodynamically-consistent JOINT parameterisation of a mechanism: Arrhenius or TST forwards, every reverse from detailed balance on fitted adsorption thermochemistry. A MODEL, so it lives with the mechanism compiler; both the fitter and the designer consume it.

Split out of tcat_coox/campaign.py on 2026-09-08; that module's docstring is kept below for the record.

---

Multi-temperature fitting with thermodynamics as the parameterisation.

The per-temperature scheme fits each run's rate constants independently, and
two measured failures follow from that (2026-08-25, this campaign): the fitted
constants hop between ridge basins across temperature, so an Arrhenius
regression through them is unusable -- and the equilibrium constants they imply
translate into adsorption thermochemistry with POSITIVE entropies, which is
impossible. Neither is a property of the data; both are properties of giving
the optimiser 41 loosely coupled parameters where the physics has ~19.

This module fits the whole campaign JOINTLY under the physical structure:

  - forward constants follow Arrhenius:  log10 k_f(T) = log10A - Ea/(RT ln10)
  - every reverse constant follows detailed balance from fitted adsorption
    thermochemistry:  dG_ads,a(T) = dH_a - T dS_a  per adsorbate, relative to
    a declared GAS PARENT (CO* from CO, O* from 1/2 O2, ...), with dS bounded
    NON-POSITIVE because adsorption always loses entropy.

With per-adsorbate parents the gas tables cancel out of every pure adsorption
step and enter only where a step interconverts species with different parents
-- for CO oxidation, exactly once, as the overall reaction dG(T). So the fitted
quantities are directly the adsorption enthalpies and entropies, anchored to
gas thermochemistry, and temperature dependence is a fitted property with an
interval rather than a regression through basin-hopping point estimates.

Design lives here too, because under this parameterisation TEMPERATURE is a
design variable: dH and dS are resolved by the slope of dG against T, so where
in T the next run goes matters more than its waveform -- a question the
per-temperature scheme could not even pose, since it had no model of a rate
constant at an unvisited temperature.

STATUS: prototype, in-process. Fits here do not mint store artifacts; promoting
this parameterisation into a `tcat-fit` model-spec variant (free_parameters in
(log10A, Ea, dH, dS) with physical bounds) is a specification change on the
September meeting agenda, deliberately cheap because mechanisms are data.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np

from . import integrate as _int
from . import thermo, waveform
from .data import LOG10_SCALE_BOUNDS


LN10 = float(np.log(10.0))

LOG10_PR = float(np.log10(thermo.AMBIENT_PRESSURE_PA / thermo.STANDARD_PRESSURE_PA))

#: Default physical bounds. Entropy of adsorption is NON-POSITIVE by physics,
#: not by preference: a molecule leaving the gas phase loses translational
#: entropy, always. A fit that runs into dS = 0 is reporting a problem.
DEFAULT_BOUNDS = {
    "log10A": (-2.0, 12.0),
    "Ea_kJ": (0.0, 250.0),
    "dH_kJ": (-300.0, 50.0),
    "dS_J": (-250.0, 0.0),
}

#: The two joint (multi-temperature, detailed-balance) parameterisations a
#: model-spec's `thermodynamics` block may declare. Anything that reads a fit
#: report to decide "is this a joint posterior?" tests membership here rather
#: than equality with one name: the report writers used to stamp the DEFAULT
#: name whatever the spec said, which labelled every TST fit as Arrhenius in
#: its own artifact (found 2026-09-07 auditing notebook 3).
JOINT_PARAMETERISATIONS = ("arrhenius-detailed-balance", "tst-detailed-balance")

#: Bounds for the TST parameterisation's activation parameters.
#:
#: These are the point of that parameterisation and they should be argued about
#: rather than inherited. The reparameterisation on its own does NOT decorrelate
#: the (intercept, slope) pair -- dS# and dH# are still the intercept and slope
#: of log k against 1/T, so over this campaign's 34 K span that block stays
#: nearly singular and the barriers stay weakly determined. What it buys is that
#: the prior becomes STATABLE: a box on dS# is a physical claim, where a box on
#: log10A was 14 decades of nothing.
#:
#: `dH_act_kJ`: a barrier is non-negative, and 250 clears anything relevant here.
#:
#: `dS_act_J_adsorption`: capped at ZERO because a transition state formed from a
#: free gas molecule cannot be more disordered than the gas -- the constraint the
#: Arrhenius form could not express, and the one the 2026-08-31 pulse fit
#: violated by parking log10A_k2 on its numerical ceiling at an implied
#: dS# = +72 J/mol/K. The floor is roughly a diatomic's whole translational plus
#: rotational entropy: losing more than that is not an adsorption step.
#:
#: `dS_act_J_surface`: a surface transition state differs modestly from its
#: reactant state. The upper edge stays at zero so the prefactor cannot exceed
#: kT/h, which keeps this parameterisation strictly inside the ceiling the
#: project's bounds work already argued for; a LOOSE transition state (mobile
#: desorption) genuinely justifies a positive dS#, and a specification that
#: wants one declares it per parameter rather than getting it by default.
ACTIVATION_BOUNDS = {
    "dH_act_kJ": (0.0, 250.0),
    "dS_act_J_adsorption": (-200.0, 0.0),
    "dS_act_J_surface": (-120.0, 0.0),
}



def _validate_parents(mech, gas_parents):
    """Every adsorbate needs a parent whose elements balance its composition.

    The parent choice is chemistry, not bookkeeping -- it defines what dH_ads
    MEANS -- so a wrong one must fail loudly, by element, not shift a fitted
    number by a formation enthalpy silently.
    """
    gas_comp = {g["name"]: g.get("composition") for g in
                mech.document["mechanism"]["gas"]}
    known_gas = set(gas_comp)
    # Specifications may omit gas compositions (the schema allows it); a gas
    # NAME is still known from its formula, so fall back to parsing simple
    # formulas rather than skipping the element check entirely -- skipping it
    # once turned this function into a no-op that passed a CO2 parent for O*.
    _FORMULA = {"CO": {"C": 1, "O": 1}, "O2": {"O": 2}, "CO2": {"C": 1, "O": 2},
                "H2": {"H": 2}, "H2O": {"H": 2, "O": 1}, "N2": {"N": 2}}
    for ads in mech.document["mechanism"]["adsorbates"]:
        name = ads["name"]
        if name not in gas_parents:
            raise ValueError(f"no gas parent declared for adsorbate {name!r}")
        need = dict(ads.get("composition") or {})
        checkable = bool(need)
        for gas, stoich in gas_parents[name].items():
            if gas not in known_gas:
                raise ValueError(
                    f"gas parent {gas!r} of {name!r} is not a gas species of "
                    f"this mechanism ({sorted(known_gas)})"
                )
            comp = gas_comp.get(gas) or _FORMULA.get(gas)
            if comp is None:
                checkable = False
                continue
            for element, count in comp.items():
                need[element] = need.get(element, 0) - stoich * count
        if not checkable:
            continue
        wrong = {e: c for e, c in need.items() if abs(c) > 1e-9}
        if wrong:
            raise ValueError(
                f"gas parent of {name!r} does not balance its composition; "
                f"leftover elements {wrong}. dH_ads relative to that parent "
                "would be meaningless."
            )


@dataclass(frozen=True)
class JointThermoModel:
    """One mechanism, one campaign, one physically structured parameter vector.

    theta = [log10A per step | Ea (kJ/mol) per step | dH_ads (kJ/mol) per
    adsorbate | dS_ads (J/mol/K) per adsorbate | log10_scale].
    """

    mech: object
    runs: tuple
    gas_parents: dict
    names: tuple[str, ...]
    lower: np.ndarray
    upper: np.ndarray
    ads_stoich: np.ndarray          # (n_steps, n_ads) net adsorbate stoichiometry
    gas_terms: np.ndarray           # (n_runs, n_steps) parent-frame gas dG at T_r
    delta_nu: np.ndarray            # (n_steps,) gas mole change per step
    fwd_slot: np.ndarray
    rev_slot: np.ndarray
    #: Which coordinates the forward constants are fitted in. The default
    #: fits (log10A, Ea) per step. `tst-detailed-balance` instead ANCHORS the
    #: prefactor at its transition-state value and fits (dH#, dS#) -- see
    #: `prefactor_log10` and the module note on why that is a different
    #: hypothesis rather than a different solver setting.
    parameterisation: str = "arrhenius-detailed-balance"
    #: (n_runs, n_steps) log10 of the anchored prefactor, for the TST
    #: parameterisation only. Per run because both anchors are
    #: temperature-dependent -- kT/h as T, the collision limit as T^-1/2 --
    #: which is exactly the content an Arrhenius prefactor cannot carry.
    prefactor_log10: np.ndarray = None
    #: Per step: the gas species whose impingement sets the anchor, or None for
    #: a surface step anchored at kT/h. Recorded because the classification
    #: (does the FORWARD side consume a gas molecule?) is a modelling statement
    #: -- desorption is a surface step, re-adsorption is not.
    anchor_species: tuple = ()
    #: The conditions the anchors were computed at, carried so `anchors_at` can
    #: reproduce them at a new temperature. Without these a spec that declared
    #: its own site area would get the module default back at design time, and
    #: the designed prefactor would not be the fitted one.
    anchor_pressure_Pa: float = None
    anchor_site_area_m2: float = None

    @property
    def n_steps(self):
        return len(self.mech.steps)

    @property
    def n_ads(self):
        return len(self.mech.adsorbates)

    @property
    def n_params(self):
        return 2 * self.n_steps + 2 * self.n_ads + 1

    def slices(self):
        s, a = self.n_steps, self.n_ads
        return (slice(0, s), slice(s, 2 * s),
                slice(2 * s, 2 * s + a), slice(2 * s + a, 2 * s + 2 * a),
                2 * s + 2 * a)

    def anchors_at(self, temperature_K, *, pressure_Pa=None, site_area_m2=None):
        """Per-step log10 prefactor anchors at ANY temperature.

        Recomputed rather than interpolated: both anchors are exact functions of
        temperature, so there is nothing to approximate, and a design question
        at an unvisited temperature needs the right one.
        """
        if self.parameterisation != "tst-detailed-balance":
            raise ValueError(
                f"{self.parameterisation!r} fits prefactors rather than "
                f"anchoring them; there are no anchors to report")
        pressure = (self.anchor_pressure_Pa if pressure_Pa is None
                    else pressure_Pa)
        area = (self.anchor_site_area_m2 if site_area_m2 is None
                else site_area_m2)
        return np.array([
            thermo.eyring_prefactor_log10(temperature_K) if species is None
            else thermo.collision_prefactor_log10(
                species, temperature_K, pressure_Pa=pressure, site_area_m2=area)
            for species in self.anchor_species])

    def log10_constants(self, theta, temperature_K, gas_term,
                        prefactor_log10=None):
        """The full slot vector at one temperature. JAX-traceable in theta.

        Under `tst-detailed-balance` the first block is the activation ENTROPY
        rather than a prefactor, and `prefactor_log10` supplies the anchor for
        this temperature (defaulting to the row matching `temperature_K`). The
        reverse constants are unchanged in either parameterisation: detailed
        balance against the fitted adsorbate thermochemistry.
        """
        import jax.numpy as jnp

        ia, ie, ih, is_, _ = self.slices()
        rt_ln10 = self.mech.gas_constant * temperature_K * LN10
        if self.parameterisation == "tst-detailed-balance":
            if prefactor_log10 is None:
                # COMPUTED at this temperature, never borrowed from the nearest
                # run. Under this parameterisation temperature is a design
                # variable -- the whole point of the joint model is asking about
                # an UNVISITED temperature -- and both anchors move with it
                # (kT/h as T, impingement as T^-1/2). Reusing a stored row
                # would quietly design against the wrong prefactor.
                prefactor_log10 = self.anchors_at(temperature_K)
            # dS# enters as exp(dS#/R), i.e. dS#/(R ln10) in decades; dH# is
            # the barrier. dS# = 0 is textbook transition-state theory.
            log10_kf = (jnp.asarray(prefactor_log10)
                        + theta[ia] / (self.mech.gas_constant * LN10)
                        - theta[ie] * 1000.0 / rt_ln10)
        else:
            log10_kf = theta[ia] - theta[ie] * 1000.0 / rt_ln10
        dg_step = (jnp.asarray(self.ads_stoich)
                   @ (theta[ih] * 1000.0 - temperature_K * theta[is_])
                   + jnp.asarray(gas_term))
        log10_K = -dg_step / rt_ln10 - jnp.asarray(self.delta_nu) * LOG10_PR
        out = jnp.zeros(self.mech.n_slots)
        out = out.at[jnp.asarray(self.fwd_slot)].set(log10_kf)
        out = out.at[jnp.asarray(self.rev_slot)].set(log10_kf - log10_K)
        return out


def spec_thermodynamics(mech) -> dict | None:
    """The specification's thermodynamics block, or None for per-temperature.

    The parameterisation is a property of the HYPOTHESIS, so it rides in the
    model-spec: a spec carrying `parameterisation: arrhenius-detailed-balance`
    asks for the joint fit; a spec without the block keeps today's
    per-temperature meaning. Refuses a mismatched gas-data source rather than
    computing from different tables under the spec's id.
    """
    block = mech.document.get("thermodynamics")
    if not block:
        return None
    if block.get("gas_data_source") != thermo.SOURCE_TAG:
        raise ValueError(
            f"{mech.spec_id} names gas_data_source "
            f"{block.get('gas_data_source')!r} but this implementation computes "
            f"from {thermo.SOURCE_TAG!r}; refusing to put a different "
            "computation under the specification's id."
        )
    return block


def build_from_spec(mech, runs) -> JointThermoModel:
    """A JointThermoModel whose parents, pressure and BOUNDS come from the spec.

    Declared free_parameters override the defaults by name (log10A_k1, Ea_k1,
    dH_CO*, dS_CO*, ...), because bounds are part of what a hypothesis asserts
    -- two implementations of one specification must search the same box or
    their fits are not comparable. Names the spec does not declare keep the
    physical defaults.
    """
    block = spec_thermodynamics(mech)
    if block is None:
        raise ValueError(f"{mech.spec_id} has no thermodynamics block; it asks "
                         "for the per-temperature treatment")
    pressure = float(block.get("pressure_Pa", thermo.AMBIENT_PRESSURE_PA))
    if abs(pressure - thermo.AMBIENT_PRESSURE_PA) > 1e-3 * thermo.AMBIENT_PRESSURE_PA:
        # Threading a non-ambient pressure through is a small change; doing it
        # silently wrong is not. Refuse until it is implemented.
        raise ValueError(
            f"{mech.spec_id} declares pressure_Pa={pressure}; this "
            f"implementation supports ambient ({thermo.AMBIENT_PRESSURE_PA}) only"
        )
    parameterisation = block["parameterisation"]
    model = build(mech, runs, block["gas_parents"],
                  parameterisation=parameterisation,
                  pressure_Pa=pressure,
                  site_area_m2=float(block.get("site_area_m2",
                                               thermo.SITE_AREA_M2)))
    declared = {p["name"]: p.get("bounds")
                for p in mech.document.get("free_parameters", [])}
    lower, upper = model.lower.copy(), model.upper.copy()
    for j, name in enumerate(model.names):
        bounds = declared.get(name)
        if bounds:
            lower[j], upper[j] = float(bounds[0]), float(bounds[1])
    return JointThermoModel(
        mech=model.mech, runs=model.runs, gas_parents=model.gas_parents,
        names=model.names, lower=lower, upper=upper,
        ads_stoich=model.ads_stoich, gas_terms=model.gas_terms,
        delta_nu=model.delta_nu, fwd_slot=model.fwd_slot,
        rev_slot=model.rev_slot,
        parameterisation=model.parameterisation,
        prefactor_log10=model.prefactor_log10,
        anchor_species=model.anchor_species,
        anchor_pressure_Pa=model.anchor_pressure_Pa,
        anchor_site_area_m2=model.anchor_site_area_m2,
    )


def build(mech, runs, gas_parents, *,
          parameterisation="arrhenius-detailed-balance",
          pressure_Pa=thermo.AMBIENT_PRESSURE_PA,
          site_area_m2=thermo.SITE_AREA_M2) -> JointThermoModel:
    """Assemble the joint model for one mechanism over one campaign.

    Requires every step reversible with a fitted or derived slot -- detailed
    balance needs somewhere to put each reverse constant, which is why this is
    built on the fully-reversible specification rather than the irreversible
    one.
    """
    _validate_parents(mech, gas_parents)
    # An equilibrated step COULD live here naturally -- log10 K_e(T) is already
    # what `log10_constants` computes from the fitted (dH_ads, dS_ads), so the
    # step would drop its (log10A, Ea) pair and write log10 K into its K slot.
    # What blocks it is bookkeeping: `fwd_slot` / `rev_slot` are integer arrays
    # used with `.at[].set`, and a sentinel for "no slot" would wrap to the last
    # slot silently (fragile 45). Named follow-up; refuse until then.
    from .mechanism import require_kinetic_steps

    require_kinetic_steps(mech, "the joint thermodynamic model (thermo_model.build)")
    for step in mech.steps:
        if step["reverse_index"] is None:
            raise ValueError(
                f"step {step['name']!r} is irreversible; detailed balance has "
                "no slot for its reverse constant. Use the fully-reversible "
                "specification -- reversibility here is a constraint, not a "
                "freedom, so it costs no parameters."
            )

    n_ads = len(mech.adsorbates)
    parent_matrix = np.zeros((n_ads, len(mech.gas)))
    gas_index = {g: i for i, g in enumerate(mech.gas)}
    for a, ads in enumerate(mech.adsorbates):
        for gas, stoich in gas_parents[ads].items():
            parent_matrix[a, gas_index[gas]] = stoich

    ads_rows, delta_nu, effective_gas = [], [], []
    for step in mech.steps:
        row = thermo._adsorbate_row(step, n_ads)
        gas_stoich, dnu = thermo._step_gas_terms(step)
        nu_gas = np.zeros(len(mech.gas))
        for gas, nu in gas_stoich.items():
            nu_gas[gas_index[gas]] = nu
        ads_rows.append(row)
        delta_nu.append(dnu)
        # Parent frame: each adsorbate carries its parent's G(T), so the gas
        # term of a step is its own gas stoichiometry PLUS what its adsorbates
        # bring in. For pure adsorption steps this cancels to zero; for CO
        # oxidation it survives exactly once, as the overall reaction dG(T).
        effective_gas.append(nu_gas + row @ parent_matrix)

    effective_gas = np.vstack(effective_gas)
    gas_terms = np.zeros((len(runs), len(mech.steps)))
    for r, run in enumerate(runs):
        g = np.array([thermo.gas_gibbs(name, run.temperature_K)
                      for name in mech.gas])
        gas_terms[r] = effective_gas @ g

    n_steps = len(mech.steps)
    forwards = [mech.constant_names[s["forward_index"]] for s in mech.steps]

    # Which anchor each forward step gets, under the TST parameterisation. The
    # test is whether the FORWARD side consumes a gas molecule: adsorption is
    # collision-limited, everything else -- including DESORPTION, whose product
    # is a gas -- is a surface process at kT/h. Reading it off `gas_reactant` is
    # the same rule the mole-fraction/partial-pressure conversion already uses.
    anchor_species = tuple(step["gas_reactant"] for step in mech.steps)

    if parameterisation == "tst-detailed-balance":
        names = ([f"dSact_{n}" for n in forwards]
                 + [f"dHact_{n}" for n in forwards]
                 + [f"dH_{a}" for a in mech.adsorbates]
                 + [f"dS_{a}" for a in mech.adsorbates]
                 + ["log10_scale"])
        ds_lower = np.array([
            ACTIVATION_BOUNDS["dS_act_J_adsorption" if s is not None
                              else "dS_act_J_surface"][0]
            for s in anchor_species])
        ds_upper = np.array([
            ACTIVATION_BOUNDS["dS_act_J_adsorption" if s is not None
                              else "dS_act_J_surface"][1]
            for s in anchor_species])
        lower = np.concatenate([
            ds_lower, np.full(n_steps, ACTIVATION_BOUNDS["dH_act_kJ"][0]),
            np.full(n_ads, DEFAULT_BOUNDS["dH_kJ"][0]),
            np.full(n_ads, DEFAULT_BOUNDS["dS_J"][0]),
            [LOG10_SCALE_BOUNDS[0]]])
        upper = np.concatenate([
            ds_upper, np.full(n_steps, ACTIVATION_BOUNDS["dH_act_kJ"][1]),
            np.full(n_ads, DEFAULT_BOUNDS["dH_kJ"][1]),
            np.full(n_ads, DEFAULT_BOUNDS["dS_J"][1]),
            [LOG10_SCALE_BOUNDS[1]]])
        prefactor = np.zeros((len(runs), n_steps))
        for r, run in enumerate(runs):
            for s, species in enumerate(anchor_species):
                prefactor[r, s] = (
                    thermo.eyring_prefactor_log10(run.temperature_K)
                    if species is None else
                    thermo.collision_prefactor_log10(
                        species, run.temperature_K, pressure_Pa=pressure_Pa,
                        site_area_m2=site_area_m2))
    else:
        names = ([f"log10A_{n}" for n in forwards]
                 + [f"Ea_{n}" for n in forwards]
                 + [f"dH_{a}" for a in mech.adsorbates]
                 + [f"dS_{a}" for a in mech.adsorbates]
                 + ["log10_scale"])
        lower = np.concatenate([
            np.full(n_steps, DEFAULT_BOUNDS["log10A"][0]),
            np.full(n_steps, DEFAULT_BOUNDS["Ea_kJ"][0]),
            np.full(n_ads, DEFAULT_BOUNDS["dH_kJ"][0]),
            np.full(n_ads, DEFAULT_BOUNDS["dS_J"][0]),
            [LOG10_SCALE_BOUNDS[0]]])
        upper = np.concatenate([
            np.full(n_steps, DEFAULT_BOUNDS["log10A"][1]),
            np.full(n_steps, DEFAULT_BOUNDS["Ea_kJ"][1]),
            np.full(n_ads, DEFAULT_BOUNDS["dH_kJ"][1]),
            np.full(n_ads, DEFAULT_BOUNDS["dS_J"][1]),
            [LOG10_SCALE_BOUNDS[1]]])
        prefactor = None
        anchor_species = ()

    return JointThermoModel(
        mech=mech, runs=tuple(runs), gas_parents=dict(gas_parents),
        names=tuple(names), lower=lower, upper=upper,
        ads_stoich=np.vstack(ads_rows), gas_terms=gas_terms,
        delta_nu=np.asarray(delta_nu),
        fwd_slot=np.asarray([s["forward_index"] for s in mech.steps]),
        rev_slot=np.asarray([s["reverse_index"] for s in mech.steps]),
        parameterisation=parameterisation,
        prefactor_log10=prefactor,
        anchor_species=anchor_species,
        anchor_pressure_Pa=float(pressure_Pa),
        anchor_site_area_m2=float(site_area_m2),
    )


def at_observed(run, rate):
    """Read a grid-borne prediction at the run's measurement stamps.

    The fitted channel keeps its own stamps (see `fit.Run.observed_t`); the
    integrator produces a value per step. Everything that forms a residual has
    to cross that boundary in one place rather than each doing its own thing.
    Identity for a synthetic run whose observation already sits on the grid.
    """
    if run.scored_on_grid:
        return rate
    import jax.numpy as _jnp
    if isinstance(rate, np.ndarray):
        return np.interp(run.observed_t, run.grid_t, rate)
    return _jnp.interp(_jnp.asarray(run.observed_t),
                       _jnp.asarray(run.grid_t), rate)


def _effective_gas(model):
    gas_index = {g: i for i, g in enumerate(model.mech.gas)}
    parent_matrix = np.zeros((model.n_ads, len(model.mech.gas)))
    for a, ads in enumerate(model.mech.adsorbates):
        for gas, stoich in model.gas_parents[ads].items():
            parent_matrix[a, gas_index[gas]] = stoich
    rows = []
    for s, step in enumerate(model.mech.steps):
        gas_stoich, _ = thermo._step_gas_terms(step)
        nu = np.zeros(len(model.mech.gas))
        for gas, coefficient in gas_stoich.items():
            nu[gas_index[gas]] = coefficient
        rows.append(nu + model.ads_stoich[s] @ parent_matrix)
    return np.vstack(rows)


