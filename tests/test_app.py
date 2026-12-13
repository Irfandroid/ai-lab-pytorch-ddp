from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_page():
    assert client.get("/").status_code == 200

def test_training_job_runs():
    response = client.post("/run", data={})
    assert response.status_code == 200
    assert "ranks" in response.text
    assert "samples / s" in response.text
