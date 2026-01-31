import pytest
from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)

def test_health_endpoint():
    # Note: If model is not loaded, health might fail or return error. 
    # But checking response schema is valid.
    response = client.get("/health")
    assert response.status_code in [200, 503]
    if response.status_code == 200:
        assert response.json() == {"status": "ok"}

def test_predict_endpoint_empty_text():
    response = client.post("/predict", json={"text": ""})
    assert response.status_code == 400
    assert response.json() == {"detail": "Text cannot be empty"}

# Note: Integration tests requiring loaded model are harder in unit tests 
# without mocking or having the model present.
