from fastapi.testclient import TestClient

FIELDS = {"url", "name", "adaptive_support", "description", "duration", "remote_support", "test_type"}


def test_health_and_recommend_without_llm(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)     # exercises the hybrid-retrieval fallback
    from v2.api import app

    client = TestClient(app)
    assert client.get("/health").json() == {"status": "healthy"}

    r = client.post("/recommend", json={"query": "Java developer who collaborates with business teams"})
    assert r.status_code == 200
    recs = r.json()["recommended_assessments"]
    assert 1 <= len(recs) <= 10
    assert set(recs[0]) == FIELDS
    assert isinstance(recs[0]["duration"], int) and isinstance(recs[0]["test_type"], list)
    assert any("java" in x["name"].lower() for x in recs)

    assert client.post("/recommend", json={"query": "   "}).status_code == 400
