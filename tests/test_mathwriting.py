import json

import numpy as np
import pytest

from deepcursive import mathwriting
from deepcursive.ink import Ink

INKML = """<?xml version="1.0" encoding="UTF-8"?>
<ink xmlns="http://www.w3.org/2003/InkML">
<annotation type="label">x^2</annotation>
<annotation type="normalizedLabel">x^{2}</annotation>
<annotation type="splitTagOriginal">train</annotation>
<annotation type="sampleId">abc</annotation>
<traceFormat><channel name="X" type="decimal"/><channel name="Y" type="decimal"/><channel name="T" type="decimal"/></traceFormat>
<trace id="0" type="pen_down" brushRef="#brush0">1.0 2.0 0.0,3.5 4.5 10.0, 5 6 20</trace>
<trace id="1" type="pen_down" brushRef="#brush0">7 8,9 10</trace>
<trace id="2" type="pen_down" brushRef="#brush0"></trace>
</ink>
"""


def test_parse_inkml_reads_strokes_and_annotations():
    ink = mathwriting.parse_inkml(INKML)
    assert ink.annotations["label"] == "x^2"
    assert ink.annotations["sampleId"] == "abc"
    assert len(ink.strokes) == 2  # the empty trace is skipped
    assert ink.strokes[0].dtype == np.float32
    np.testing.assert_allclose(ink.strokes[0], [[1.0, 2.0], [3.5, 4.5], [5, 6]])
    np.testing.assert_allclose(ink.strokes[1], [[7, 8], [9, 10]])


def test_label_prefers_normalized():
    ink = mathwriting.parse_inkml(INKML)
    assert mathwriting.label_of(ink) == "x^{2}"
    assert mathwriting.label_of(Ink(strokes=[], annotations={"label": "y"})) == "y"


def test_ink_bbox_and_point_count():
    ink = mathwriting.parse_inkml(INKML)
    assert ink.bbox() == (1.0, 2.0, 9.0, 10.0)
    assert ink.num_points() == 5
    assert Ink(strokes=[]).bbox() == (0.0, 0.0, 0.0, 0.0)


def test_list_and_iter_split(tmp_path):
    (tmp_path / "train").mkdir()
    for name in ("b", "a"):
        (tmp_path / "train" / f"{name}.inkml").write_text(INKML, encoding="utf-8")
    assert [p.stem for p in mathwriting.list_split("train", tmp_path)] == ["a", "b"]
    ids = [sample_id for sample_id, _ in mathwriting.iter_split("train", tmp_path)]
    assert ids == ["a", "b"]
    with pytest.raises(ValueError):
        mathwriting.list_split("nope", tmp_path)


def test_read_symbol_refs(tmp_path):
    rows = [
        {"sourceSampleId": "s1", "strokeIndices": [0, 2], "label": "\\alpha"},
        {"sourceSampleId": "s2", "strokeIndices": [1], "label": "x"},
    ]
    (tmp_path / "symbols.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    refs = mathwriting.read_symbol_refs(tmp_path)
    assert refs[0].label == "\\alpha"
    assert refs[0].stroke_indices == (0, 2)
    assert refs[1].source_sample_id == "s2"


def test_is_available(tmp_path):
    assert not mathwriting.is_available(tmp_path)
    (tmp_path / "train").mkdir()
    (tmp_path / "symbols").mkdir()
    assert mathwriting.is_available(tmp_path)
