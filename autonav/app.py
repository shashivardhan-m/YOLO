"""Flask application factory and dependency wiring for AutoNav AI."""

from __future__ import annotations

import atexit
import logging
from datetime import timedelta
from typing import Any

import cv2
from flask import Flask, Response, flash, jsonify, redirect, request

from autonav.advisory.evaluator import SIMULATION_NOTICE
from autonav.api.errors import register_error_handlers, wants_json_response
from autonav.api.routes import autonav_bp
from autonav.config import AppConfig
from autonav.perception.depth_estimator import BaseDepthEstimator
from autonav.perception.detector import BaseObjectDetector
from autonav.perception.segmentation import BaseRoadSegmenter
from autonav.services.model_manager import ModelManager
from autonav.services.session_manager import (
    RateLimiter,
    apply_security_headers,
    get_or_create_client_session_id,
    get_or_create_csrf_token,
    safe_error_payload,
    validate_csrf_token,
)
from autonav.services.upload_manager import UploadManager
from autonav.streaming.manager import StreamSessionManager
from autonav.utils.logging_config import configure_logging

logger = logging.getLogger(__name__)

_NO_STORE_PREFIXES = (
    "/start_stream",
    "/stop_stream",
    "/pause_stream",
    "/resume_stream",
    "/video_feed",
    "/events_stream",
    "/labels_stream",
    "/navigation_stream",
    "/health",
    "/api/",
)


def create_app(
    config: AppConfig | None = None,
    *,
    detector: BaseObjectDetector | None = None,
    segmenter: BaseRoadSegmenter | None = None,
    depth_estimator: BaseDepthEstimator | None = None,
    capture_factory: Any = cv2.VideoCapture,
    jpeg_encoder: Any = cv2.imencode,
    load_model_on_startup: bool = True,
) -> Flask:
    """Create and configure the modular AutoNav AI Flask application."""
    app_config = config or AppConfig.from_env()
    configure_logging(app_config.log_level)

    flask_app = Flask(
        __name__,
        template_folder="../templates",
        static_folder="../static",
    )
    flask_app.secret_key = app_config.secret_key
    flask_app.config["TESTING"] = app_config.testing
    flask_app.config["MAX_CONTENT_LENGTH"] = app_config.max_upload_bytes
    flask_app.config["SESSION_COOKIE_NAME"] = "autonav_session"
    flask_app.config["SESSION_COOKIE_HTTPONLY"] = True
    flask_app.config["SESSION_COOKIE_SAMESITE"] = app_config.session_cookie_samesite
    flask_app.config["SESSION_COOKIE_SECURE"] = app_config.session_cookie_secure
    flask_app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(
        seconds=app_config.session_lifetime_sec
    )

    model_manager = ModelManager(
        app_config,
        detector=detector,
        segmenter=segmenter,
        depth_estimator=depth_estimator,
    )
    model_manager.initialize(load_detector=load_model_on_startup)

    upload_manager = UploadManager(app_config, capture_factory=capture_factory)
    stream_manager = StreamSessionManager(
        app_config,
        detector_provider=lambda: model_manager.detector,
        config_provider=lambda: model_manager.config,
        segmenter_provider=model_manager.get_segmenter,
        depth_provider=model_manager.get_depth_estimator,
        signal_classifier=model_manager.signal_classifier,
        capture_factory=capture_factory,
        jpeg_encoder=jpeg_encoder,
    )
    upload_manager.set_active_paths_provider(stream_manager.active_source_paths)
    if not app_config.testing:
        upload_manager.start_periodic_cleanup()

    rate_limiter = RateLimiter(max_keys=app_config.rate_limit_max_keys)

    def _shutdown() -> None:
        upload_manager.stop_periodic_cleanup()
        stream_manager.stop_all()

    if not app_config.testing:
        atexit.register(_shutdown)

    flask_app.extensions["autonav"] = {
        "config": app_config,
        "detector": model_manager.detector,
        "model_manager": model_manager,
        "upload_manager": upload_manager,
        "stream_manager": stream_manager,
        "rate_limiter": rate_limiter,
        "model_error": model_manager.model_error_code,
        "shutdown": _shutdown,
    }

    @flask_app.context_processor
    def inject_security_context() -> dict[str, Any]:
        return {
            "csrf_token": get_or_create_csrf_token(),
            "simulation_notice": SIMULATION_NOTICE,
        }

    @flask_app.before_request
    def enforce_session_and_csrf() -> Any:
        get_or_create_client_session_id()
        get_or_create_csrf_token()

        if request.method == "POST" and model_manager.config.csrf_enabled:
            if not validate_csrf_token(request):
                logger.warning(
                    "Rejected POST request due to invalid CSRF token on path=%s.",
                    request.path,
                )
                if wants_json_response():
                    return (
                        jsonify(
                            safe_error_payload(
                                "Invalid or missing CSRF token.", "CSRF_ERROR"
                            )
                        ),
                        403,
                    )
                flash(
                    "Your session expired or the security token was invalid. Please try again."
                )
                return redirect(request.url), 403
        return None

    @flask_app.after_request
    def add_security_headers(response: Response) -> Response:
        no_store = request.path.startswith(_NO_STORE_PREFIXES)
        return apply_security_headers(response, no_store=no_store)

    flask_app.register_blueprint(autonav_bp)
    register_error_handlers(flask_app, app_config)

    # Preserve existing bare endpoint names alongside blueprint endpoints
    for rule in list(flask_app.url_map.iter_rules()):
        if rule.endpoint.startswith("autonav."):
            short_name = rule.endpoint.split(".", 1)[1]
            if short_name not in flask_app.view_functions:
                methods = sorted((rule.methods or set()) - {"HEAD", "OPTIONS"})
                flask_app.add_url_rule(
                    rule.rule,
                    endpoint=short_name,
                    view_func=flask_app.view_functions[rule.endpoint],
                    methods=methods or None,
                )

    return flask_app
