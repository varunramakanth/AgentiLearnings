import json
from pathlib import Path

import httpx2
import pytest
from fastapi.testclient import TestClient

from app import classifier
from app.main import app

SAMPLES = Path(__file__).parent.parent / "samples"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    return TestClient(app)


@pytest.mark.parametrize(
    ("name", "mime", "expected"),
    [("invoice.png", "image/png", "invoice"), ("resume.png", "image/png", "resume"), ("letter.pdf", "application/pdf", "letter")],
)
def test_mock_pipeline_classifies_samples(client, name, mime, expected):
    res = client.post("/api/process", files={"file": (name, (SAMPLES / name).read_bytes(), mime)})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["ocr"]["page_count"] == 1
    assert body["classification"]["mode"] == "mock"
    assert body["classification"]["document_type"]["choice"] == expected


def test_rejects_unsupported_file(client):
    res = client.post("/api/process", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert res.status_code == 415


def test_jev_request_and_response_mapping(monkeypatch):
    """Exercise the real SDK path against a fake TypeSafe server."""
    seen = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx2.Response(200, json={
            "model": "jev-latest",
            "usage": {"input_tokens": 321, "output_tokens": 3},
            "answers": {
                "document_type": {"type": "choice", "choice": "invoice", "confidence": 0.93,
                                  "probabilities": {"invoice": 0.93, "receipt": 0.05, "other": 0.02}},
                "contains_pii": {"type": "noul", "noul": 0.81},
                "urgency": {"type": "score", "score": 1.8, "confidence": 0.8,
                            "legend": {"0": "a", "1": "b", "2": "c"}, "probabilities": {"0": 0.05, "1": 0.1, "2": 0.85}},
            },
        })

    real_client = classifier.TypeSafeClient
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    monkeypatch.setattr(classifier, "TypeSafeClient", lambda **kw: real_client(transport=httpx2.MockTransport(handler), **kw))

    cats = {"invoice": "a bill", "receipt": "proof of payment", "other": ""}
    result = classifier.classify_text("INVOICE Amount Due $10", "inv.png", cats)

    assert seen["path"] == "/v1/systemone"
    assert seen["body"]["state"] == {"filename": "inv.png", "ocr_text": "INVOICE Amount Due $10"}
    assert seen["body"]["questions"]["document_type"]["criteria"] == {"invoice": "a bill", "receipt": "proof of payment", "other": None}
    assert result["mode"] == "jev"
    assert result["document_type"]["choice"] == "invoice"
    assert result["contains_pii"]["probability"] == 0.81
    assert result["urgency"]["score"] == 1.8
    assert result["usage"]["input_tokens"] == 321


def test_missing_tesseract_returns_clear_error(client, monkeypatch):
    monkeypatch.setenv("TESSERACT_CMD", "/nonexistent/tesseract")
    res = client.post("/api/process", files={"file": ("invoice.png", (SAMPLES / "invoice.png").read_bytes(), "image/png")})
    assert res.status_code == 500
    assert "Tesseract" in res.json()["detail"]
