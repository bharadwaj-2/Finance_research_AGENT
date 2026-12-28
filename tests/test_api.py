from fastapi.testclient import TestClient

import api.main as main


class FakeAgent:
    def run(self, q):
        return {"query": q, "answer": "ok", "sources": []}


def fake_services():
    return FakeAgent(), lambda text, **kw: [{"label": "neutral", "score": 1.0}]


def test_endpoints(monkeypatch):
    monkeypatch.setattr(main, "load_services", fake_services)
    with TestClient(main.app) as client:
        assert client.get("/health").status_code == 200
        assert client.post("/ask", json={"text": "revenue?"}).json()["answer"] == "ok"
        assert client.post("/sentiment", json={"text": "up"}).json()["label"] == "neutral"
        assert client.post("/ask", json={"text": ""}).status_code == 422
