from fastapi.testclient import TestClient

import main


client = TestClient(main.app)


def test_health_does_not_expose_secrets():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "OPENAI_API_KEY" not in body
    assert "OMNIA_ACCESS_TOKEN" not in body


def test_chat_rejects_missing_bearer_token():
    response = client.post(
        "/v1/chat",
        json={"messages": [{"role": "user", "content": "Привет"}]},
    )
    assert response.status_code == 401
