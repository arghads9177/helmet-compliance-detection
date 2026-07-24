def test_cors_allows_configured_dashboard_origin(client):
    response = client.get("/api/health", headers={"Origin": "http://localhost:4200"})

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:4200"
