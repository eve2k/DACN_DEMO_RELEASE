from unittest.mock import Mock

import pytest

from src.xai import occlusion


def test_repeated_negations_and_label_flip(monkeypatch):
    text = "không nên uống, không nên uống."
    monkeypatch.setattr(occlusion, "word_tokens", lambda _: ["không", "nên", "uống"] * 2)
    wrapper = Mock(filter_version="original")
    wrapper.predict_proba.return_value = [[.9, .1], [.1, .9]]
    rows = occlusion.occlude(text, wrapper, 1, .8, 10)["rows"]
    assert [r["start"] for r in rows] == [0, 16]
    assert [r["phrase"] for r in rows] == ["không nên uống"] * 2
    assert [r["delta_pp"] for r in rows] == pytest.approx([-70, 10])
    a, b = wrapper.predict_proba.call_args.args[0]
    assert a.strip() == ", không nên uống." and b.strip().startswith("không nên uống,")


@pytest.mark.parametrize("text, truncated", [("", False), ("thuốc", False), ("a b c", True)])
def test_no_invalid_inference(text, truncated):
    wrapper = Mock(filter_version="original")
    assert not occlusion.occlude(text, wrapper, 0, .6, 10, truncated)["rows"]
    wrapper.predict_proba.assert_not_called()


def test_two_independent_words(monkeypatch):
    monkeypatch.setattr(occlusion, "word_tokens", lambda _: ["đau", "tay"])
    assert list(occlusion.spans("đau tay")) == [(0, 3), (4, 7)]
