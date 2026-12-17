from sqlalchemy import create_engine


def test_health_reports_database_and_pgvector(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"]["pgvector"]
    assert body["database"]["schema"]


def test_health_is_503_without_leaking_details_when_database_is_down(client, database, monkeypatch):
    broken = create_engine("postgresql+psycopg://u:secret@127.0.0.1:1/none")
    monkeypatch.setattr(database, "engine", broken)
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json() == {"status": "error", "database": "unavailable"}
