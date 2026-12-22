
# ===== 1. Prepare the environment BEFORE importing the application =====
import os

# app.py reads MODEL_URI at import time: we point it to the “model” folder
os.environ["MODEL_URI"] = "model"

from fastapi.testclient import TestClient  # fake HTTP client, no server or port
from app import app


client = TestClient(app)

# A typical client, reused by several tests
CUSTOMER = {
    "age": 35,
    "salary": 2500,
    "subscription": "Standard",
    "tenure": 1,
    "usage": 10
}


# ===== 2. The tests: each test_... function is run by pytest =====

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_at_risk_customer_leaves():
    # low usage and low tenure: the model must predict a departure
    response = client.post("/predict", json=CUSTOMER)
    assert response.status_code == 200
    assert response.json()["churn"] == 1


def test_loyal_customer_stays():
    loyal = dict(
        CUSTOMER,
        age=50,
        salary=4000,
        subscription="Premium",
        tenure=10,
        usage=80
    )
    response = client.post("/predict", json=loyal)
    assert response.status_code == 200
    assert response.json()["churn"] == 0


def test_invalid_data_rejected():
    invalid = dict(CUSTOMER, age="abc")
    response = client.post("/predict", json=invalid)
    assert response.status_code == 422  # 422: invalid data
