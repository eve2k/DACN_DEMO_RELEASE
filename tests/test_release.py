from fastapi.testclient import TestClient
from src.api.app import create_app
from src.api.history import HistoryStore


def test_release(tmp_path):
    app = create_app(history=HistoryStore(tmp_path / "history.db"))
    with TestClient(app) as client:
        assert client.get("/").headers["content-type"].startswith("text/html")
        health = client.get("/health").json()
        assert health["status"] == "ok" and list(health["models"]) == ["M5"]
        assert "/compare" not in client.get("/openapi.json").json()["paths"]
        assert client.post("/predict", json={"model": "M2"}).status_code == 422
        cases = {r["id"]: r for r in client.get("/challenge").json()["cases"]}
        for key in ("PD-02-F", "PD-02-R"):
            row = cases[key]
            result = client.post("/predict", json={"text": row["text"]}).json()
            assert result["label"] == int(row["label"])
        report = client.post("/explain", json={"text": row["text"], "num_samples": 50}).json()
        assert report["model"] == "M5" and report["filter_version"] == "expanded_104"
        assert report["occlusion"]["rows"] and report["features"]
        assert client.get(report["png_url"]).content.startswith(b"\x89PNG")
        assert "CNN đa tỉ lệ" in client.get(report["html_url"]).text
        print(client.get("/health").json())
    app.state.service.release()
