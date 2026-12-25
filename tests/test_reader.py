from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.history import HistoryStore
from src.xai import gemini, occlusion
from src.xai.evidence import evidence
from src.xai.lime_explainer import VietnameseLIME
from src.xai.reader import describe, marker


def example():
    return dict(label=1, text="Lan không thể ngủ.", r2=.8, probabilities={"real": .9},
                local_prediction=.9, features=[dict(word="không", positions=[4], weight=.2)],
                occlusion={"rows": [dict(start=4, end=13, phrase="không thể",
                                         before=.9, after=.1, delta_pp=-80)]})


def test_local_score_and_label_flip():
    r = example()
    assert evidence(r)["relation"] == "agree"
    assert "từ tin thật sang tin giả" in describe(evidence(r))
    assert "đảo nghĩa" in describe(evidence(r))
    r["local_prediction"] = .54
    assert evidence(r)["relation"] == "weak"


@pytest.mark.parametrize("before,after,label,fragment", [
    (.7, .701, 0, "dưới một điểm"), (.75, .63, 0, "vẫn chọn tin giả"),
    (.79, .9, 1, "càng nghiêng về tin thật"), (.6, .5, 0, "sang tin thật"),
    (.6, .5, 1, "vẫn chọn tin thật")])
def test_response(before, after, label, fragment):
    r = example()
    r["label"] = label
    r["occlusion"]["rows"][0].update(before=before, after=after, delta_pp=100*(after-before))
    assert fragment in describe(evidence(r))


def test_span_boundaries(monkeypatch):
    import re
    monkeypatch.setattr(occlusion, "word_tokens", lambda text: re.findall(r"\w+", text))
    text = "Có thể chữa khỏi hoàn toàn, chỉ sau 7 ngày và không cần thuốc."
    phrases = [text[a:b] for a, b in occlusion.spans(text)]
    assert phrases == ["Có thể", "chữa khỏi hoàn toàn", "chỉ sau 7 ngày", "không cần thuốc"]


def test_unique_perturbations():
    wrapper = Mock()
    wrapper.predict_proba.return_value = np.array([[.1, .9], [.2, .8]])
    result = VietnameseLIME._predict_unique(wrapper, ["a", "b", "a"])
    wrapper.predict_proba.assert_called_once_with(["a", "b"])
    np.testing.assert_equal(result[0], result[2])


def test_reader_consent(monkeypatch, tmp_path):
    assert marker("Nguyễn Văn A 0901234567") is None
    assert marker("Lan KHÔNG THỂ ngủ. 0901234567") == ("phủ định", "không thể")
    mock = Mock(return_value="Cụm này mang sắc thái phủ định.")
    monkeypatch.setattr(gemini, "language_comment", mock)
    monkeypatch.setattr(gemini, "api_key", lambda: "test")
    service = Mock()
    service.explain.side_effect = lambda *args: example()
    app = create_app(service=service, history=HistoryStore(tmp_path / "h"))
    client = TestClient(app, base_url="http://localhost", client=("127.0.0.1", 1234))
    body = dict(use_gemini=True, reader_mode=True, text="Lan không thể ngủ.")
    first = client.post("/explain", json=body).json()["explanation"]
    assert first["source"] == "local"
    mock.assert_not_called()
    body["share_marker"] = True
    second = client.post("/explain", json=body).json()["explanation"]
    assert second["text"] == first["text"] and second["comment"]
    mock.assert_called_once_with("phủ định", "không thể", "test")


@pytest.mark.parametrize("bad", ["[CUM] phủ định nên tin giả.", "Hãy dùng thuốc vì [CUM] phủ định.",
                                 "[CUM] có nghĩa phủ định 100%.", "Nội dung này thể hiện sự phủ định.",
                                 "[CUM] cho thấy khả năng xảy ra."])
def test_reject_unrelated(bad):
    assert not gemini.valid_comment(bad, "phủ định")
    assert gemini.valid_comment("[CUM] mang ý phủ định một điều.", "phủ định")



def test_reject_repeated_cue_and_private_content(monkeypatch):
    assert not gemini.valid_comment("[CUM] gây sốc để thu hút chú ý.", "thu hút chú ý", "sốc")
    monkeypatch.setattr(gemini, "api_key", lambda: "test")
    send = Mock(side_effect=ValueError("invalid comment"))
    monkeypatch.setattr(gemini, "language_comment", send)
    fallback = gemini.reader_result(example(), True, True)
    assert fallback["source"] == "local" and "không thể" in fallback["comment"]
    send.assert_called_once_with("phủ định", "không thể", "test")
    send.reset_mock()
    for r in (dict(example(), truncated=True), dict(example(), text="Lan 0901234567")):
        assert gemini.reader_result(r, True, True)["comment"] is None
    send.assert_not_called()
