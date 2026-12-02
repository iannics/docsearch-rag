from datetime import timedelta

from fastapi.testclient import TestClient

from app.security import create_access_token

EMAIL = "alice@example.com"
PASSWORD = "correct-horse-battery"


def register(client: TestClient, email: str = EMAIL, password: str = PASSWORD):
    return client.post("/auth/register", json={"email": email, "password": password})


def login(client: TestClient, email: str = EMAIL, password: str = PASSWORD):
    # Form-encoded, as required by the OAuth2 password flow.
    return client.post("/auth/login", data={"username": email, "password": password})


def auth_header(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_register_returns_user_without_password(client: TestClient) -> None:
    response = register(client)

    assert response.status_code == 201
    body = response.json()
    assert body["email"] == EMAIL
    assert set(body) == {"id", "email", "created_at"}


def test_register_duplicate_email_is_conflict(client: TestClient) -> None:
    register(client)

    response = register(client, email=EMAIL.upper())  # emails are case-insensitive

    assert response.status_code == 409


def test_register_rejects_short_password(client: TestClient) -> None:
    response = register(client, password="short")

    assert response.status_code == 422


def test_login_returns_bearer_token(client: TestClient) -> None:
    register(client)

    response = login(client)

    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["access_token"]


def test_login_wrong_password_is_unauthorized(client: TestClient) -> None:
    register(client)

    response = login(client, password="wrong-password")

    assert response.status_code == 401


def test_login_unknown_email_is_unauthorized(client: TestClient) -> None:
    response = login(client, email="nobody@example.com")

    assert response.status_code == 401


def test_me_returns_current_user(client: TestClient) -> None:
    register(client)
    token = login(client).json()["access_token"]

    response = client.get("/auth/me", headers=auth_header(token))

    assert response.status_code == 200
    assert response.json()["email"] == EMAIL


def test_me_without_token_is_unauthorized(client: TestClient) -> None:
    response = client.get("/auth/me")

    assert response.status_code == 401


def test_me_with_invalid_token_is_unauthorized(client: TestClient) -> None:
    response = client.get("/auth/me", headers=auth_header("not-a-jwt"))

    assert response.status_code == 401


def test_me_with_expired_token_is_unauthorized(client: TestClient) -> None:
    user_id = register(client).json()["id"]
    token = create_access_token(str(user_id), expires_delta=timedelta(seconds=-1))

    response = client.get("/auth/me", headers=auth_header(token))

    assert response.status_code == 401
