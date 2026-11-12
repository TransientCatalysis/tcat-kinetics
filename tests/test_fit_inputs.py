"""One classifier sorts a fit's inputs into specification, data and seeds.

It lived in tcat-profile while the fitter and the reduction tool each answered
the same question inline and drifted: the reduction tool read a rung's parent
seed (`reduce-report.json`, no `dataset.json`) as a dataset. These tests pin the
shared rule every one of those tools now imports from here."""

from __future__ import annotations

import json

import pytest

from tcat_kinetics.data import (ABSENT_SEED, ANCHOR, PARENT_SEED, FitInputsError,
                                classify_fit_inputs)

SPEC = "spec-toy-2026-01-01-000001"
DATA = "conc-toy-run-2026-01-01-000002"
PARENT = "red-toy-rung-2026-01-01-000003"
ANCHOR_FIT = "fit-toy-2026-01-01-000004"
ABSENT_FIT = "fit-toy-2026-01-01-000005"
ABSENT_PROFILE = "prof-toy-2026-01-01-000006"


class _DirStore:
    """exists/get over a directory per artifact, the two methods the classifier uses."""

    def __init__(self, root):
        self.root = root

    def exists(self, artifact_id):
        return (self.root / artifact_id).is_dir()

    def get(self, artifact_id):
        if not self.exists(artifact_id):
            raise KeyError(artifact_id)
        return self.root / artifact_id


@pytest.fixture
def store(tmp_path):
    files = {SPEC: {"model-spec.json": "{}"},
             DATA: {"dataset.json": json.dumps({"dataset_id": "toy"})},
             PARENT: {"reduce-report.json": "{}", "parent-seed.json": "{}"},
             ANCHOR_FIT: {"report.json": "{}"}}
    for artifact_id, payload in files.items():
        (tmp_path / artifact_id).mkdir()
        for name, text in payload.items():
            (tmp_path / artifact_id / name).write_text(text)
    return _DirStore(tmp_path)


def test_a_fits_inputs_are_sorted_into_data_and_seeds_with_their_positions(store):
    record = {"inputs": [SPEC, DATA, PARENT, ANCHOR_FIT, ABSENT_FIT, ABSENT_PROFILE]}
    sorted_inputs = classify_fit_inputs(store, record)
    assert sorted_inputs.spec == SPEC
    assert sorted_inputs.data == (DATA,)
    assert sorted_inputs.seeds == ((PARENT, PARENT_SEED, 2), (ANCHOR_FIT, ANCHOR, 3),
                                   (ABSENT_FIT, ABSENT_SEED, 4),
                                   (ABSENT_PROFILE, ABSENT_SEED, 5))


def test_absent_data_is_refused_by_name(store):
    with pytest.raises(FitInputsError, match="conc-gone-2026-01-01-000009.*data"):
        classify_fit_inputs(store, {"inputs": [SPEC, "conc-gone-2026-01-01-000009"]})


def test_a_provenance_with_only_seeds_is_refused(store):
    with pytest.raises(FitInputsError, match="no data artifact"):
        classify_fit_inputs(store, {"inputs": [SPEC, PARENT]})


def test_a_provenance_with_no_inputs_is_refused(store):
    with pytest.raises(FitInputsError, match="input 0"):
        classify_fit_inputs(store, {"inputs": []})
