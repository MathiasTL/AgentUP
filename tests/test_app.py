import pytest
from fastapi.testclient import TestClient

from src.app import create_app


def fake_answer_fn(question: str) -> dict:
    return {"answer": f"Respuesta a: {question}", "sources": ["faq_soporte.html"]}


def failing_answer_fn(question: str) -> dict:
    raise RuntimeError("gemini caído")


@pytest.fixture()
def client() -> TestClient:
    return TestClient(create_app(answer_fn=fake_answer_fn))


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_ask_returns_answer_and_sources(client):
    resp = client.post("/ask", json={"question": "¿Cuánto cuesta el plan Pro?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "Respuesta a: ¿Cuánto cuesta el plan Pro?"
    assert body["sources"] == ["faq_soporte.html"]


def test_ask_empty_question_returns_400(client):
    resp = client.post("/ask", json={"question": "   "})
    assert resp.status_code == 400


def test_ask_missing_question_returns_422(client):
    resp = client.post("/ask", json={})
    assert resp.status_code == 422


def test_ask_llm_failure_returns_502():
    client = TestClient(create_app(answer_fn=failing_answer_fn))
    resp = client.post("/ask", json={"question": "hola"})
    assert resp.status_code == 502
    assert "stack" not in resp.json()["detail"].lower()


def test_root_serves_chat_ui(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "NovaDesk" in resp.text
