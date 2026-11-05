from src.utils import cors


def test_cors_uses_only_explicit_origins(monkeypatch):
    monkeypatch.setattr(cors.settings, "cors_allowed_origins", "https://kraken.example")

    kwargs = cors.cors_middleware_kwargs()

    assert kwargs["allow_origins"] == ["https://kraken.example"]
    assert "allow_origin_regex" not in kwargs
    assert kwargs["allow_credentials"] is True
