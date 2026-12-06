from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


VALID_CUSTOMER = {
    "CreditScore": 619,
    "Geography": "France",
    "Gender": "Female",
    "Age": 42,
    "Tenure": 2,
    "Balance": 0.0,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 101348.88
}


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200

    response_data = response.json()

    assert response_data["status"] == "ok"
    assert response_data["model_loaded"] is True


def test_model_info_endpoint():
    response = client.get("/model-info")

    assert response.status_code == 200

    response_data = response.json()

    assert response_data["model_name"] == "Gradient Boosting"
    assert response_data["feature_count"] == 10
    assert abs(
    response_data["selected_threshold"] - 0.27
) < 0.001
    assert len(response_data["feature_columns"]) == 10


def test_valid_prediction():
    response = client.post(
        "/predict",
        json=VALID_CUSTOMER
    )

    assert response.status_code == 200

    response_data = response.json()

    assert "churn_probability" in response_data
    assert "will_churn" in response_data
    assert "risk_level" in response_data
    assert "threshold" in response_data
    assert "model_name" in response_data

    assert 0 <= response_data["churn_probability"] <= 1
    assert abs(
    response_data["threshold"] - 0.27
) < 0.001
    assert response_data["model_name"] == "Gradient Boosting"
    assert response_data["will_churn"] is True
    assert response_data["risk_level"] == "high"


def test_invalid_credit_score_is_rejected():
    invalid_customer = {
        **VALID_CUSTOMER,
        "CreditScore": 1200
    }

    response = client.post(
        "/predict",
        json=invalid_customer
    )

    assert response.status_code == 422


def test_invalid_geography_is_rejected():
    invalid_customer = {
        **VALID_CUSTOMER,
        "Geography": "India"
    }

    response = client.post(
        "/predict",
        json=invalid_customer
    )

    assert response.status_code == 422


def test_missing_field_is_rejected():
    incomplete_customer = {
        **VALID_CUSTOMER
    }

    del incomplete_customer["Age"]

    response = client.post(
        "/predict",
        json=incomplete_customer
    )

    assert response.status_code == 422


def test_extra_field_is_rejected():
    customer_with_extra_field = {
        **VALID_CUSTOMER,
        "UnexpectedColumn": "not allowed"
    }

    response = client.post(
        "/predict",
        json=customer_with_extra_field
    )

    assert response.status_code == 422

def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200

    response_data = response.json()

    assert response_data["message"] == (
        "Customer Churn Prediction API"
    )
    assert response_data["docs"] == "/docs"
    assert response_data["health"] == "/health"
    assert response_data["model_info"] == "/model-info"