"""The parser refuses, by name, the schema-valid mechanisms the rate bodies cannot compute.

Every rate body reads one gas species per side of a step, to the first power, and
implements two constraint kinds. Before these refusals the parser kept only the last
gas species on a side, dropped a gas coefficient, and ran a `fixed` step forward-only:
three ways to integrate a different model under the specification's id with no error.
"""

from __future__ import annotations

import copy
import json

import pytest

from _examples import SPECS
from tcat_kinetics import mechanism


def _document(name="model-spec-co-ox-reversible-full.json"):
    return json.loads((SPECS / name).read_text("utf-8"))


def _with_step(document, index, **changes):
    doc = copy.deepcopy(document)
    doc["mechanism"]["steps"][index].update(changes)
    return doc


def test_a_fixed_constraint_is_refused_by_name():
    doc = _with_step(_document(), 0, constraint={"kind": "fixed", "value": 1.0})
    with pytest.raises(ValueError, match=r"step 1 .*constraint\.kind 'fixed' is not implemented"):
        mechanism.from_document(doc)


def test_two_gas_species_on_one_side_are_refused_by_name():
    doc = _with_step(_document(), 0, equation="CO + O2 + * -> CO*")
    with pytest.raises(ValueError, match=r"step 1 .*2 gas species on one side .*'CO', 'O2'"):
        mechanism.from_document(doc)


def test_a_gas_coefficient_other_than_one_is_refused_by_name():
    doc = _with_step(_document(), 0, equation="2 CO + * -> CO*")
    with pytest.raises(ValueError, match=r"step 1 .*gives gas species 'CO' the coefficient 2"):
        mechanism.from_document(doc)


def test_a_gas_coefficient_on_the_product_side_is_refused_too():
    doc = _with_step(_document(), 4, equation="CO2* -> 2 CO2 + *")
    with pytest.raises(ValueError, match=r"step 5 .*coefficient 2"):
        mechanism.from_document(doc)


def test_an_adsorbate_coefficient_is_still_read():
    """The refusal is about GAS coefficients: `O2* + * -> 2 O*` is ordinary."""
    mech = mechanism.from_document(_document())
    o_star = mech.adsorbates.index("O*")
    assert mech.steps[2]["products"][o_star] == 2


def test_every_example_specification_still_parses():
    """Every model-spec the data standard ships parses under the new refusals."""
    paths = sorted(SPECS.glob("model-spec-*.json"))
    assert len(paths) >= 10, f"expected the example specifications under {SPECS}"
    parsed = 0
    for path in paths:
        document = json.loads(path.read_text("utf-8"))
        if document.get("family") != "microkinetic":
            continue
        mechanism.from_document(document)
        parsed += 1
    assert parsed >= 10
