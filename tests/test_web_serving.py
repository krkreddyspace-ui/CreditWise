"""Tests for FastAPI serving of the static showcase (/), shared tokens (/shared), and web console (/app)."""

from pathlib import Path

from fastapi.testclient import TestClient

from src.api import WEB_APP_DIST_DIR, app

client = TestClient(app)


def test_showcase_html_served_at_root_for_browsers():
    response = client.get("/", headers={"Accept": "text/html,application/xhtml+xml"})
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "CreditWise" in response.text
    assert "/shared/tokens.css" in response.text
    assert response.headers.get("x-content-type-options") == "nosniff"
    assert response.headers.get("x-frame-options") == "DENY"
    csp = response.headers.get("content-security-policy", "")
    assert "default-src 'self'" in csp
    assert "script-src 'self'" in csp
    assert "'unsafe-inline'" not in csp.split("script-src")[1].split(";")[0]


def test_showcase_static_css_and_shared_tokens_served():
    css_resp = client.get("/styles.css")
    assert css_resp.status_code == 200
    assert "text/css" in css_resp.headers["content-type"]

    tokens_resp = client.get("/shared/tokens.css")
    assert tokens_resp.status_code == 200
    assert "--color-paper" in tokens_resp.text
    assert "--color-accent" in tokens_resp.text

    fonts_js = client.get("/shared/async-fonts.js")
    assert fonts_js.status_code == 200
    assert "data-async-fonts" in fonts_js.text


def test_built_web_app_served_at_app():
    dist_index = Path(WEB_APP_DIST_DIR) / "index.html"
    response = client.get("/app")
    if dist_index.is_file():
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "/app/assets/" in response.text or "root" in response.text
        assert response.headers.get("x-content-type-options") == "nosniff"
        assert "script-src 'self'" in response.headers.get("content-security-policy", "")
    else:
        assert response.status_code == 404
