"""The thermodynamically-consistent JOINT parameterisation of a mechanism: Arrhenius or TST forwards, every reverse from detailed balance on fitted adsorption thermochemistry. A MODEL, so it lives with the mechanism compiler; both the fitter and the designer consume it.

Split out of a campaign module on 2026-09-08; that module's docstring is kept below for the record.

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

A specification selects this parameterisation through its `thermodynamics` block;
`tcat-fit` then fits it across temperature and mints the result like any other fit,
and `tcat-design` and `tcat-reduce` build the same model from the same specification.
This module is the model; it mints nothing.
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass

import numpy as np

from . import integrate as _int
from . import thermo
from .scale import LOG10_SCALE_BOUNDS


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
#: its own artifact (found 2026-09-07 in an audit).
JOINT_PARAMETERISATIONS = ("arrhenius-detailed-balance", "tst-detailed-balance")

#: Bounds for the TST parameterisation's activation parameters.
#:
#: These are the point of that parameterisation and they should be argued about
#: rather than inherited. The reparameterisation on its own does NOT decorrelate
#: the (intercept, slope) pair -- dS# and dH# are still the intercept and slope
#: of log k against 1/T, so over a campaign's narrow temperature span that block stays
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
#: Bounds for a Briggs-Haldane denominator constant's (dH_Q, dS_Q): Q is a ratio
#: of two rate constants, so its enthalpy is a barrier DIFFERENCE (either sign)
#: and its entropy an activation-entropy difference. Wide, and stated.
Q_BOUNDS = {"dH_kJ": (-250.0, 250.0), "dS_J": (-250.0, 250.0)}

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
    #: Positions (into `mech.steps`) of the KINETIC steps -- the ones with a
    #: (prefactor, barrier) pair. An equilibrated step has none: its K slot is
    #: filled from the fitted thermochemistry alone, which is the joint model's
    #: natural, thermodynamically consistent form of "this step is fast".
    kinetic_positions: tuple = ()
    #: Positions of the equilibrated steps and their K slots, same order.
    eq_positions: tuple = ()
    eq_slot: np.ndarray = None
    #: Briggs-Haldane denominator constants, each a ratio of rate constants and
    #: therefore itself Arrhenius-shaped: log10 Q(T) = dS_Q/(R ln10) - dH_Q/(RT ln10).
    #: One (dH_Q, dS_Q) pair per constant, after the adsorbate block.
    q_slot: np.ndarray = None
    q_names: tuple = ()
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
    #: For a mechanism with quasi-steady species (`mechanism.quasi_steady`):
    #: the PARENT-STRUCTURE mechanism (same steps, every elementary constant a
    #: slot) and the matrix taking its log10 slot vector to the child's (each
    #: child constant is k / k_ref^p). `mech` is the child: it is what the
    #: integrator compiles. See `_build_quasi_steady`.
    structure: object = None
    qss_transform: np.ndarray = None
    #: The child's parameters are ENERGY-LANDSCAPE coordinates (one pair per
    #: transition state, one per remaining adsorbate), not barriers: `inner` is
    #: the structure's barrier-coordinate model, `to_inner` the linear map from
    #: this model's parameters to inner's, `psi_matrix` the map from inner's
    #: parameters to the full landscape (Psi), `psi_select` which Psi
    #: coordinates this model keeps, and `removed` the Psi directions the limits
    #: took away (for the oblique warm start). `reference_adsorbate` is the most
    #: abundant surface intermediate every surface energy is read against once
    #: the free site has vanished.
    inner: object = None
    to_inner: np.ndarray = None
    psi_matrix: np.ndarray = None
    psi_select: np.ndarray = None
    removed: np.ndarray = None
    reference_adsorbate: str = None
    #: The marching solver every consumer integrates THIS model with (None =
    #: `integrate.DEFAULT_SOLVER`). On the model because the fitter, the
    #: reduction's evidence and scoring, and the designer must integrate one
    #: model the same way, or they compare two computations.
    solver: str = None
    #: Linear inequality constraints on the parameters, ``constraint_A @ theta >=
    #: constraint_b`` (None: none). Today one row per kinetic step when the spec asks
    #: for non-negative REVERSE barriers: the forward barrier minus the step's reaction
    #: enthalpy, at the most restrictive run temperature. On a reduced model a row is
    #: kept -- mapped into the child's coordinates -- exactly where the limit's removed
    #: directions leave it unchanged, the rule bounds follow (2026-09-30).
    constraint_A: np.ndarray = None
    constraint_b: np.ndarray = None
    constraint_names: tuple = ()

    def integrator(self):
        """`integrate.compile_integrator` for this model's mechanism and solver."""
        return _int.compile_integrator(self.mech, self.solver or _int.DEFAULT_SOLVER)

    def to_structure(self, theta):
        """This model's parameters in the STRUCTURE's barrier coordinates."""
        theta = np.asarray(theta, dtype=float)
        return theta if self.inner is None else self.to_inner @ theta

    def from_structure(self, theta_structure):
        """This model's parameters at the structure point ``theta_structure`` --
        the EMBEDDING point, exact: the structure point is decomposed along this
        model's coordinates plus the directions its limits removed (an oblique
        projection; the child does not change along those), not by least squares,
        which would move it off the limit's equivalence class."""
        theta_structure = np.asarray(theta_structure, dtype=float)
        if self.inner is None:
            return theta_structure
        psi = self.psi_matrix @ theta_structure
        basis = np.hstack([self.psi_select, self.removed])
        coords = np.linalg.solve(basis, psi)
        return coords[:self.psi_select.shape[1]]

    @property
    def n_steps(self):
        """KINETIC steps: the count the parameter blocks are sized by."""
        return len(self.kinetic_positions) if self.kinetic_positions else len(self.mech.steps)

    @property
    def n_ads(self):
        return len(self.mech.adsorbates)

    @property
    def n_q(self):
        return len(self.q_names)

    @property
    def n_params(self):
        if self.inner is not None:
            return len(self.names)
        return 2 * self.n_steps + 2 * self.n_ads + 2 * self.n_q + 1

    def slices(self):
        if self.inner is not None:
            # landscape coordinates have no barrier blocks; only the scale slot
            # (last) is shared with every other model
            empty = slice(0, 0)
            return empty, empty, empty, empty, len(self.names) - 1
        s, a, q = self.n_steps, self.n_ads, self.n_q
        return (slice(0, s), slice(s, 2 * s),
                slice(2 * s, 2 * s + a), slice(2 * s + a, 2 * s + 2 * a),
                2 * s + 2 * a + 2 * q)

    def q_slices(self):
        s, a, q = self.n_steps, self.n_ads, self.n_q
        base = 2 * s + 2 * a
        return slice(base, base + q), slice(base + q, base + 2 * q)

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

        if self.inner is not None:
            theta_inner = jnp.asarray(self.to_inner) @ jnp.asarray(theta)
            out = self.inner.log10_constants(theta_inner, temperature_K, gas_term, prefactor_log10)
            return jnp.asarray(self.qss_transform) @ out
        ia, ie, ih, is_, _ = self.slices()
        smech = self.structure if self.structure is not None else self.mech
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
        out = jnp.zeros(smech.n_slots)
        kinetic = jnp.asarray(self.kinetic_positions or tuple(range(len(smech.steps))))
        out = out.at[jnp.asarray(self.fwd_slot)].set(log10_kf)
        has_reverse = jnp.asarray([smech.steps[i]["reverse_index"] is not None
                                   for i in (self.kinetic_positions or range(len(smech.steps)))])
        # a lumped (irreversible-by-construction) step has no reverse slot; its
        # rev_slot aliases its forward slot and the write is masked to a no-op
        out = out.at[jnp.asarray(self.rev_slot)].set(
            jnp.where(has_reverse, log10_kf - log10_K[kinetic], log10_kf))
        if self.eq_positions:
            # An equilibrated step: its K straight from the thermochemistry.
            out = out.at[jnp.asarray(self.eq_slot)].set(log10_K[jnp.asarray(self.eq_positions)])
        if self.q_names:
            iqh, iqs = self.q_slices()
            log10_q = theta[iqs] / (self.mech.gas_constant * LN10) - theta[iqh] * 1000.0 / rt_ln10
            out = out.at[jnp.asarray(self.q_slot)].set(log10_q)
        if self.qss_transform is not None:
            # the child's constants: k / k_ref^p per scaled term, the
            # reference terms dropped -- linear in log10, exact
            out = jnp.asarray(self.qss_transform) @ out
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


def build_from_spec(mech, runs, *, solver=None) -> JointThermoModel:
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
                                               thermo.SITE_AREA_M2)),
                  reverse_barriers=block.get("reverse_barriers", "unconstrained"))
    declared = {p["name"]: p.get("bounds")
                for p in mech.document.get("free_parameters", [])}
    lower, upper = model.lower.copy(), model.upper.copy()
    for j, name in enumerate(model.names):
        bounds = declared.get(name)
        if bounds:
            lower[j], upper[j] = float(bounds[0]), float(bounds[1])
    # The scale's box follows the per-temperature rule (`data.scale_box`): centred
    # on the records' physical value where every record states one, unless the
    # specification declares its own.
    from .data import campaign_physical_scale, scale_box

    if "log10_scale" in model.names and not declared.get("log10_scale"):
        j = list(model.names).index("log10_scale")
        lower[j], upper[j] = scale_box(campaign_physical_scale(runs))
    return dataclasses.replace(model, lower=lower, upper=upper, solver=solver)


def build(mech, runs, gas_parents, *,
          parameterisation="arrhenius-detailed-balance",
          pressure_Pa=thermo.AMBIENT_PRESSURE_PA,
          site_area_m2=thermo.SITE_AREA_M2,
          reverse_barriers="unconstrained") -> JointThermoModel:
    """Assemble the joint model for one mechanism over one campaign.

    Requires every step reversible with a fitted or derived slot -- detailed
    balance needs somewhere to put each reverse constant, which is why this is
    built on the fully-reversible specification rather than the irreversible
    one.
    """
    from .mechanism import require_single_site

    # The adsorbate and transition-state energies are referenced to ONE bare
    # site, and a TST prefactor per site area to one site density; neither has
    # been stated for several site types.
    require_single_site(mech, "the joint thermodynamic model (thermo_model.build)")
    if mech.quasi_steady:
        return _build_quasi_steady(mech, runs, gas_parents, parameterisation=parameterisation,
                                   pressure_Pa=pressure_Pa, site_area_m2=site_area_m2,
                                   reverse_barriers=reverse_barriers)
    _validate_parents(mech, gas_parents)
    # Equilibrated steps live here naturally: log10 K_e(T) is what
    # `log10_constants` computes from the fitted (dH_ads, dS_ads), so the step
    # drops its (prefactor, barrier) pair and writes log10 K into its K slot
    # (2026-09-28; the slot bookkeeping is index LISTS, never a sentinel that
    # `.at[].set` would wrap). A kinetic step must still be
    # reversible with a slot -- detailed balance needs somewhere to put its
    # reverse -- unless it is a lumped step, whose reverse is inside its
    # denominator.
    for step in mech.steps:
        if step["equilibrium_index"] is not None:
            continue
        if step["reverse_index"] is None and step["denominator"] is None \
                and step["rate_sites"] == step["sites_left"]:
            raise ValueError(
                f"step {step['name']!r} is irreversible; detailed balance has "
                "no slot for its reverse constant. Use the fully-reversible "
                "specification -- reversibility here is a constraint, not a "
                "freedom, so it costs no parameters."
            )
    kinetic_positions = tuple(i for i, s in enumerate(mech.steps) if s["equilibrium_index"] is None)
    eq_positions = tuple(i for i, s in enumerate(mech.steps) if s["equilibrium_index"] is not None)
    q_terms = [(s["step_number"], term) for s in mech.steps if s["denominator"]
               for term in s["denominator"]["terms"] if term.get("derived") is None]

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

    kinetic_steps = [mech.steps[i] for i in kinetic_positions]
    n_steps = len(kinetic_steps)
    forwards = [mech.constant_names[s["forward_index"]] for s in kinetic_steps]
    q_names = tuple(term["name"] for _i, term in q_terms)
    n_q = len(q_names)

    # Which anchor each forward step gets, under the TST parameterisation. The
    # test is whether the FORWARD side consumes a gas molecule: adsorption is
    # collision-limited, everything else -- including DESORPTION, whose product
    # is a gas -- is a surface process at kT/h. Reading it off `gas_reactant` is
    # the same rule the mole-fraction/partial-pressure conversion already uses.
    anchor_species = tuple(step["gas_reactant"] for step in kinetic_steps)

    if parameterisation == "tst-detailed-balance":
        names = ([f"dSact_{n}" for n in forwards]
                 + [f"dHact_{n}" for n in forwards]
                 + [f"dH_{a}" for a in mech.adsorbates]
                 + [f"dS_{a}" for a in mech.adsorbates]
                 + [f"dH_{q}" for q in q_names] + [f"dS_{q}" for q in q_names]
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
            np.full(n_q, Q_BOUNDS["dH_kJ"][0]), np.full(n_q, Q_BOUNDS["dS_J"][0]),
            [LOG10_SCALE_BOUNDS[0]]])
        upper = np.concatenate([
            ds_upper, np.full(n_steps, ACTIVATION_BOUNDS["dH_act_kJ"][1]),
            np.full(n_ads, DEFAULT_BOUNDS["dH_kJ"][1]),
            np.full(n_ads, DEFAULT_BOUNDS["dS_J"][1]),
            np.full(n_q, Q_BOUNDS["dH_kJ"][1]), np.full(n_q, Q_BOUNDS["dS_J"][1]),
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
                 + [f"dH_{q}" for q in q_names] + [f"dS_{q}" for q in q_names]
                 + ["log10_scale"])
        lower = np.concatenate([
            np.full(n_steps, DEFAULT_BOUNDS["log10A"][0]),
            np.full(n_steps, DEFAULT_BOUNDS["Ea_kJ"][0]),
            np.full(n_ads, DEFAULT_BOUNDS["dH_kJ"][0]),
            np.full(n_ads, DEFAULT_BOUNDS["dS_J"][0]),
            np.full(n_q, Q_BOUNDS["dH_kJ"][0]), np.full(n_q, Q_BOUNDS["dS_J"][0]),
            [LOG10_SCALE_BOUNDS[0]]])
        upper = np.concatenate([
            np.full(n_steps, DEFAULT_BOUNDS["log10A"][1]),
            np.full(n_steps, DEFAULT_BOUNDS["Ea_kJ"][1]),
            np.full(n_ads, DEFAULT_BOUNDS["dH_kJ"][1]),
            np.full(n_ads, DEFAULT_BOUNDS["dS_J"][1]),
            np.full(n_q, Q_BOUNDS["dH_kJ"][1]), np.full(n_q, Q_BOUNDS["dS_J"][1]),
            [LOG10_SCALE_BOUNDS[1]]])
        prefactor = None
        anchor_species = ()

    constraint_A, constraint_b, constraint_names = None, None, ()
    if reverse_barriers not in ("unconstrained", "non-negative"):
        raise ValueError(f"reverse_barriers must be 'unconstrained' or 'non-negative', got {reverse_barriers!r}")
    if reverse_barriers == "non-negative" and runs:
        # reverse barrier = forward barrier - reaction enthalpy, where the reaction
        # enthalpy is the adsorbate stoichiometry times the fitted dH plus the gas
        # term the adsorbates' parents bring in (H = G + T S, per run temperature)
        n_par = len(names)
        rows, rhs, labels = [], [], []
        for s_pos, pos in enumerate(kinetic_positions):
            step = mech.steps[pos]
            if step["denominator"] is not None or step["rate_sites"] != step["sites_left"]:
                continue                      # a lumped rate law is not an elementary barrier
            row = np.zeros(n_par)
            row[n_steps + s_pos] = 1.0        # the forward barrier (dH# or Ea)
            row[2 * n_steps:2 * n_steps + n_ads] -= ads_rows[pos]
            gas_h = [float(effective_gas[pos] @ np.array(
                [(thermo.gas_gibbs(g, run.temperature_K)
                  + run.temperature_K * thermo.entropy(g, run.temperature_K)) / 1000.0 for g in mech.gas]))
                for run in runs]
            rows.append(row); rhs.append(max(gas_h)); labels.append(f"reverse barrier ({step['name']})")
        if rows:
            constraint_A, constraint_b, constraint_names = np.vstack(rows), np.asarray(rhs), tuple(labels)

    return JointThermoModel(
        constraint_A=constraint_A, constraint_b=constraint_b, constraint_names=constraint_names,
        mech=mech, runs=tuple(runs), gas_parents=dict(gas_parents),
        names=tuple(names), lower=lower, upper=upper,
        ads_stoich=np.vstack(ads_rows), gas_terms=gas_terms,
        delta_nu=np.asarray(delta_nu),
        fwd_slot=np.asarray([s["forward_index"] for s in kinetic_steps], dtype=int),
        rev_slot=np.asarray([s["reverse_index"] if s["reverse_index"] is not None
                             else s["forward_index"] for s in kinetic_steps], dtype=int),
        kinetic_positions=kinetic_positions,
        eq_positions=eq_positions,
        eq_slot=np.asarray([mech.steps[i]["equilibrium_index"] for i in eq_positions], dtype=int),
        q_slot=np.asarray([term["slot"] for _i, term in q_terms], dtype=int),
        q_names=q_names,
        parameterisation=parameterisation,
        prefactor_log10=prefactor,
        anchor_species=anchor_species,
        anchor_pressure_Pa=float(pressure_Pa),
        anchor_site_area_m2=float(site_area_m2),
    )


def _build_quasi_steady(mech, runs, gas_parents, **kwargs) -> JointThermoModel:
    """The joint model of a mechanism with quasi-steady species, in ENERGY-LANDSCAPE
    coordinates.

    THE LIMIT, KINETICALLY AND THERMODYNAMICALLY. `vanish(X)` takes X's coverage to
    zero because its depletion outruns its generation. In a thermodynamically
    consistent model that is not a statement about X's barriers alone: lowering a
    transition state speeds its step both ways, so X's regeneration through the
    same step speeds up with its depletion and the coverage does not move.
    Depletion >> generation means X sits high relative to the transition states
    around it. The reduced model never needs X's energy, exactly as a
    Briggs-Haldane law never needs its intermediate's: what survives are the
    transition states and the species that remain.

    THE COORDINATES. So the child is written on the landscape, Psi: per step its
    transition state's (enthalpy, prefactor-or-entropy) measured from its
    reactants' gas parents -- H_TS = Ea + sum of the reactant adsorbates' dH -- and
    per adsorbate its (dH, dS) from its gas parent and a bare site. In Psi each
    limit is ONE COORDINATE: vanish(X) for an adsorbate is X's own pair, which the
    child does not contain; the saturated surface (X = `*`) takes the bare site's
    energy away, and every surface energy is then read relative to the most
    abundant surface intermediate R (`quasi_steady[].reference_adsorbate`): R's
    pair is the coordinate the limit removes. No infinity, nothing held: the
    child's parameters are TS energies and remaining adsorbate energies, and every
    barrier measured from a state that still exists, every desorption barrier and
    every reaction energy of a lumped step (vanished species cancelling) is a
    linear function of them (`tcat_reduce.readout`).

    The structure's barrier-coordinate model does the integration bookkeeping;
    this one maps onto it linearly (`to_inner`) and onto the child's constants
    exactly (`qss_transform`).
    """
    from . import mechanism as _mech

    raw_entries = copy.deepcopy(mech.document["mechanism"]["quasi_steady"])
    structure_doc = _mech.strip_quasi_steady(mech.document)

    structure = _mech.from_document(structure_doc)
    inner = build(structure, runs, gas_parents, **kwargs)
    frame = landscape_frame(inner, raw_entries)

    def slot_of(step, direction):
        return step["forward_index"] if direction == "forward" else step["reverse_index"]

    transform = np.zeros((mech.n_slots, structure.n_slots))
    ref_slots = []
    for q in mech.quasi_steady:
        number, direction = q["reference"]
        ref_slots.append((q["index"], slot_of(structure.steps[number - 1], direction)))
    for child_step, struct_step in zip(mech.steps, structure.steps):
        for direction in ("forward", "reverse"):
            j = slot_of(child_step, direction)
            if j is None:
                continue
            transform[j, slot_of(struct_step, direction)] += 1.0
            for index, ref in ref_slots:
                transform[j, ref] -= _mech.species_power(struct_step, direction, index)
    constraint_A, constraint_b, constraint_names = None, None, ()
    if inner.constraint_A is not None:
        removed_inner = np.linalg.solve(frame["psi_matrix"], frame["removed"]) \
            if frame["removed"].shape[1] else np.zeros((len(inner.names), 0))
        keep = [i for i, row in enumerate(inner.constraint_A)
                if not removed_inner.shape[1] or np.max(np.abs(row @ removed_inner)) < 1e-10]
        if keep:
            constraint_A = inner.constraint_A[keep] @ frame["to_inner"]
            constraint_b = inner.constraint_b[keep]
            constraint_names = tuple(inner.constraint_names[i] for i in keep)
    return dataclasses.replace(
        inner, mech=mech, structure=structure, qss_transform=transform,
        constraint_A=constraint_A, constraint_b=constraint_b, constraint_names=constraint_names,
        names=frame["names"], lower=frame["lower"], upper=frame["upper"],
        inner=inner, to_inner=frame["to_inner"], psi_matrix=frame["psi_matrix"],
        psi_select=frame["psi_select"], removed=frame["removed"],
        reference_adsorbate=frame["reference_adsorbate"])


def landscape_frame(inner, entries) -> dict:
    """The landscape coordinates of a structure model under a set of limits.

    ``entries`` are `mechanism.quasi_steady` declarations. Returns names, bounds,
    `psi_matrix` (inner parameters -> Psi), `psi_select` (the child's
    coordinates as columns of Psi) and `removed` (one column per removed
    direction, in Psi), and `to_inner` (child -> inner parameters)."""
    ia, ie, ih, is_, iscale = inner.slices()
    n = len(inner.names)
    structure = inner.mech
    kinetic = inner.kinetic_positions or tuple(range(len(structure.steps)))
    tst = inner.parameterisation == "tst-detailed-balance"
    ln10_r = LN10 * structure.gas_constant
    ads = list(structure.adsorbates)
    psi_matrix = np.eye(n)
    psi_names = list(inner.names)
    sites = []
    for s_pos, pos in enumerate(kinetic):
        step = structure.steps[pos]
        number = step["step_number"]
        for a, nu in step["reactants"].items():
            psi_matrix[ie.start + s_pos, ih.start + a] += nu
            psi_matrix[ia.start + s_pos, is_.start + a] += nu if tst else nu / ln10_r
        psi_names[ie.start + s_pos] = f"H_TS{number}"
        psi_names[ia.start + s_pos] = f"S_TS{number}" if tst else f"logA_TS{number}"
        sites.append(sum(step["reactants"].values()) + step["sites_left"])

    vanished = [e["species"] for e in entries]
    reference = None
    for e in entries:
        if e["species"] == "*":
            reference = e.get("reference_adsorbate")
            if reference not in ads or reference in vanished:
                raise ValueError(
                    "the saturated-surface limit in a joint model reads every surface energy "
                    "against the most abundant surface intermediate; its quasi_steady entry needs "
                    f"`reference_adsorbate` naming a remaining adsorbate (got {reference!r})")
    dropped = set()
    removed = []
    for e in entries:
        x = e["species"]
        if x == "*":
            continue
        a = ads.index(x)
        dropped |= {ih.start + a, is_.start + a}
        for block in (ih, is_):
            v = np.zeros(n); v[block.start + a] = 1.0; removed.append(v)
    if reference is not None:
        r = ads.index(reference)
        dropped |= {ih.start + r, is_.start + r}
        # the bare site's energy up by one unit: every surface state down by its
        # number of sites (a transition state occupies its reactant side's)
        vh, vs = np.zeros(n), np.zeros(n)
        for s_pos in range(len(kinetic)):
            vh[ie.start + s_pos] = -sites[s_pos]
            vs[ia.start + s_pos] = -sites[s_pos] * (1.0 if tst else 1.0 / ln10_r)
        for a in range(len(ads)):
            vh[ih.start + a] = -1.0
            vs[is_.start + a] = -1.0
        removed += [vh, vs]
    keep = [j for j in range(n) if j not in dropped]
    names = []
    for j in keep:
        name = psi_names[j]
        if reference is not None and (ih.start <= j < ih.stop or is_.start <= j < is_.stop):
            a = ads[(j - ih.start) if j < ih.stop else (j - is_.start)]
            kind = "dH" if j < ih.stop else "dS"
            name = f"{kind}_{a}-{reference}"
        names.append(name)
    select = np.zeros((n, len(keep)))
    for col, j in enumerate(keep):
        select[j, col] = 1.0
    removed = np.column_stack(removed) if removed else np.zeros((n, 0))
    # THE CHILD'S COORDINATES ARE FUNCTIONALS OF PSI THAT THE LIMITS LEAVE FIXED:
    # the rows of the dual basis of [select, removed]. A step whose own
    # activation parameters (the inner coordinates ia/ie: dS#/dH#, or log10A/Ea)
    # are ALSO fixed by every removed direction -- no reactant vanished and, on
    # a saturated surface, no free site consumed -- keeps them as its child
    # coordinates instead of its transition-state pair. The rule (PI,
    # 2026-09-30): bounds on the original parameters survive onto the reduced
    # ones. A child coordinate that IS an original parameter then carries that
    # parameter's bound exactly, where its transition-state pair would carry only
    # the interval hull of a sum of bounded terms -- a box LOOSER than the set the
    # parent admits. Measured before this: a child reached a positive activation
    # entropy and a negative activation enthalpy, both quantities the limit never
    # moves, both outside the transition-state bounds (dS# <= 0, dH# >= 0).
    dual = np.linalg.inv(np.hstack([select, removed]))[:len(keep)]
    inner_rows = np.linalg.inv(psi_matrix)
    for s_pos in range(len(kinetic)):
        for block in (ie, ia):
            j = block.start + s_pos
            if j not in keep:
                continue
            row = inner_rows[j]
            if removed.shape[1] and np.max(np.abs(row @ removed)) > 1e-12:
                continue                     # moved by a limit: its transition state it is
            col = keep.index(j)
            dual[col] = row
            names[col] = inner.names[j]
    # the basis the functionals are dual to, with the removed directions unchanged
    frame_map = np.vstack([dual, np.linalg.pinv(removed)]) if removed.shape[1] else dual
    select = np.linalg.inv(frame_map)[:, :len(keep)]
    to_inner = np.linalg.solve(psi_matrix, select)
    # The box of each coordinate is the IMAGE of the parent's box under the
    # (linear) map to it, as the per-temperature rewrites bound a scaled
    # constant: every point the parent's box admits has its coordinates inside.
    # For a coordinate that is an original parameter that image IS its bound;
    # only a coordinate mixing in a vanished species' energy gets an interval
    # hull. A fixed default box was tried first and was wrong by 21 decades:
    # read against the most abundant intermediate, S4's transition-state
    # prefactor sat near 10^37, and clipping it made the child inadmissible
    # (2026-09-29).
    to_child = dual @ psi_matrix
    lo_in, hi_in = np.asarray(inner.lower, dtype=float), np.asarray(inner.upper, dtype=float)
    lower = (np.where(to_child > 0, to_child * lo_in, to_child * hi_in)).sum(axis=1)
    upper = (np.where(to_child > 0, to_child * hi_in, to_child * lo_in)).sum(axis=1)
    return {"names": tuple(names), "lower": np.asarray(lower), "upper": np.asarray(upper),
            "psi_matrix": psi_matrix, "psi_select": select, "removed": removed,
            "to_inner": to_inner, "reference_adsorbate": reference, "psi_names": psi_names}


def landscape_names(document: dict) -> tuple[tuple[str, ...], dict[str, tuple[float, float]]]:
    """A joint quasi-steady specification's parameter names and default boxes,
    without data: what `tcat-reduce` writes into the child's `free_parameters`."""
    from . import mechanism as _mech

    entries = copy.deepcopy(document["mechanism"].get("quasi_steady", []))
    doc = _mech.strip_quasi_steady(document)
    structure = _mech.from_document(doc)
    block = doc["thermodynamics"]
    inner = build(structure, (), block["gas_parents"], parameterisation=block["parameterisation"])
    frame = landscape_frame(inner, entries)
    return frame["names"], {n: (float(lo), float(hi))
                            for n, lo, hi in zip(frame["names"], frame["lower"], frame["upper"])}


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


