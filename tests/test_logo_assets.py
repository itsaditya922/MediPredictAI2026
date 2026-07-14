from common import resolve_logo_asset


def test_resolve_logo_asset_returns_existing_path():
    assert resolve_logo_asset("medipredict logo.png").exists()
    assert resolve_logo_asset("heart logo.png").exists()
    assert resolve_logo_asset("kidney logo.png").exists()
