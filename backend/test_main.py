from fastapi.testclient import TestClient
import main

client = TestClient(main.app)


def test_health_does_not_expose_secrets():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "OPENAI_API_KEY" not in body
    assert "OMNIA_SESSION_SECRET" not in body


def test_chat_rejects_missing_session():
    response = client.post("/v1/chat", json={"messages": [{"role": "user", "content": "Привет"}]})
    assert response.status_code == 401


def test_session_rejects_wrong_password(monkeypatch):
    monkeypatch.setattr(main, "LOGIN_PASSWORD", "correct")
    monkeypatch.setattr(main, "SESSION_SECRET", "test-secret-long-enough")
    response = client.post("/v1/session", json={"password": "wrong"})
    assert response.status_code == 401


def test_session_issues_token(monkeypatch):
    monkeypatch.setattr(main, "LOGIN_PASSWORD", "correct")
    monkeypatch.setattr(main, "SESSION_SECRET", "test-secret-long-enough")
    response = client.post("/v1/session", json={"password": "correct"})
    assert response.status_code == 200
    assert response.json()["token_type"] == "bearer"
    assert response.json()["access_token"]
