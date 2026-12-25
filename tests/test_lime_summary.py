import pytest

from src.xai.summary import summarize


@pytest.mark.parametrize("model,label,name", [("M2", 1, "Tin thật"), ("M6", 0, "Tin giả")])
@pytest.mark.parametrize("score", [0.5, 0.91])
def test_positive_words(model, label, name, score):
    pairs = [("âm", -1), ("thấp", .01), ("Y TẾ", .02), ("y tế", .8),
             ("bệnh nhân", .6), ("trống", 0), ("x", float("inf"))]
    sentence = summarize(model, label, [dict(word=w, weight=v) for w, v in pairs], score)
    assert sentence == (f"Theo LIME, “y tế” và “bệnh nhân” khiến mô hình {model} "
                        f"nghiêng về nhãn {name} trong đoạn văn này.")


@pytest.mark.parametrize("score", [None, -.1, .49999, float("nan"), float("inf"), -float("inf")])
def test_low_or_missing_score(score):
    sentence = summarize("M2", 1, [dict(word="thuốc", weight=.8)], score)
    assert "M2 nghiêng về nhãn Tin thật" in sentence and "LIME chưa" in sentence
    assert "thuốc" not in sentence and sentence.count(".") == 1


def test_missing_or_single_word():
    invalid = [{}, dict(word="  ", weight=1), dict(word="âm", weight=-1),
               dict(word="a. b", weight=.8), dict(word="x", weight=float("nan"))]
    for features in (None, [], invalid):
        assert "M6 nghiêng về nhãn Tin giả, nhưng LIME chưa" in summarize("M6", 0, features, .8)
    sentence = summarize("M6", 0, invalid + [dict(word="điều trị", weight=.1)], .8)
    assert "“điều trị” khiến" in sentence and sentence.count(".") == 1
