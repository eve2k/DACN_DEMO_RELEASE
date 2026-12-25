import httpx
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.history import HistoryStore
from src.xai import gemini
from src.xai.evidence import evidence


@pytest.fixture
def result():
    return dict(label=1, text="Tôi không nên uống.", r2=.71,
                features=[dict(word="không", positions=[4], weight=.25)],
                occlusion={"rows": [dict(start=4, end=13, phrase="không nên",
                                         before=.92, after=.31, delta_pp=-61.)]})


@pytest.fixture(autouse=True)
def clear(monkeypatch):
    gemini.generate.cache_clear()
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: pytest.fail("unexpected API call"))


@pytest.mark.parametrize("delta,weight,state", [
    (-61, .1, "agree"), (6, -.2, "agree"), (6, .2, "conflict"),
    (-61, -.1, "conflict"), (.001, .1, "negligible")])
def test_directions(result, delta, weight, state):
    result["features"][0]["weight"] = weight
    result["occlusion"]["rows"][0]["delta_pp"] = delta
    assert evidence(result)["relation"] == state


def test_ambiguous_occurrences_and_mixed(result):
    result["features"][0]["positions"].append(20)
    assert evidence(result)["relation"] == "unmatched"
    result["features"][0]["positions"].pop()
    result["features"].append(dict(word="nên", weight=-.2, positions=[10]))
    assert evidence(result)["relation"] == "mixed"


@pytest.mark.parametrize("r2", [None, .1, float("nan")])
def test_unreliable(result, r2):
    result.update(r2=r2, label=0)
    out = gemini.explain_result(result)
    assert "tin giả" in out["text"] and "61,00" in out["text"]
    assert "chưa mô phỏng tốt" in out["note"]


def test_no_call(result, monkeypatch):
    monkeypatch.setattr(gemini, "api_key", lambda: "")
    assert gemini.explain_result(result, True)["status"] == "missing_key"
    assert gemini.explain_result(result, True, False)["status"] == "local_only"
    result["truncated"] = True
    assert gemini.explain_result(result, True)["status"] == "insufficient"
    result.update(truncated=False, occlusion={"rows": []})
    assert evidence(result)["relation"] == "unavailable"


def test_dotenv(tmp_path, monkeypatch):
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "DACN-plan-demo"
    root.mkdir()
    main = tmp_path / "DACN"
    main.mkdir()
    (main / ".env").write_text('GEMINI_API_KEY="fake123"\n', encoding="utf-8-sig")
    assert gemini.api_key(root) == ""
    (root / ".env").write_text('GEMINI_API_KEY="fake123"')
    assert gemini.api_key(root) == "fake123"
    (root / ".env").write_text("GOOGLE_API_KEY=override")
    assert gemini.api_key(root) == "override"


VALID = "Khi bỏ [CUM] khỏi câu, xác suất PhoBERT gán cho nhãn [NHAN] giảm [MUC] điểm phần trăm."


@pytest.mark.parametrize("answer,status", [
    (VALID, "ok"), (VALID.replace("giảm", "tăng"), "unavailable"),
    (VALID + " Hãy uống thuốc.", "unavailable"), ("tin thật", "unavailable"),
    (429, "quota"), (403, "configuration"), (503, "unavailable"), (None, "unavailable")])
def test_provider(monkeypatch, result, answer, status):
    monkeypatch.setenv("GEMINI_API_KEY", "private-key")
    calls = []

    def post(url, **kw):
        calls.append(url)
        assert kw["headers"]["x-goog-api-key"] == "private-key"
        assert all(x not in str(kw["json"]) + url for x in ("không nên", "uống", "private-key"))
        if answer is None:
            raise httpx.ReadTimeout("private-key")
        data = {"candidates": [{"content": {"parts": [{"text": answer}]}, "finishReason": "STOP"}]}
        return httpx.Response(answer if isinstance(answer, int) else 200,
                              request=httpx.Request("POST", url), json=data)

    monkeypatch.setattr(httpx, "post", post)
    out = gemini.explain_result(result, True)
    assert out["status"] == status and "private-key" not in str(out)
    assert "không nên" in out["text"] and "giảm 61,00" in out["text"]
    if status == "ok":
        assert out["source"] == "gemini"
        assert gemini.explain_result(result, True) == out and len(calls) == 1
