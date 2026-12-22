"""Primary Flask application entry point for AutoNav AI."""

from __future__ import annotations

from autonav.app import create_app
from autonav.config import AppConfig

app = create_app()


if __name__ == "__main__":
    cfg = app.extensions["autonav"]["config"]
    assert isinstance(cfg, AppConfig)
    app.run(host=cfg.host, port=cfg.port, debug=cfg.debug, threaded=True)
