"""Centralized API error definitions and Flask HTTP error handlers."""

from __future__ import annotations

import logging
from typing import Any

from flask import Flask, Response, flash, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from autonav.config import AppConfig
from autonav.services.session_manager import safe_error_payload

logger = logging.getLogger(__name__)


def wants_json_response() -> bool:
    """Return True when the client expects a JSON error payload."""
    if (
        request.is_json
        or request.path.startswith("/api/")
        or request.path in {"/start_stream", "/stop_stream", "/pause_stream", "/resume_stream", "/health"}
    ):
        return True
    best = request.accept_mimetypes.best_match(["application/json", "text/html"])
    return (
        best == "application/json"
        and request.accept_mimetypes[best] > request.accept_mimetypes["text/html"]
    )


def register_error_handlers(flask_app: Flask, app_config: AppConfig) -> None:
    """Attach safe, non-leaking HTTP error handlers to Flask app."""

    @flask_app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_exc: RequestEntityTooLarge) -> Any:
        msg = (
            f"Uploaded file exceeds maximum allowed size of "
            f"{app_config.max_upload_bytes // (1024 * 1024)} MB."
        )
        if wants_json_response():
            return jsonify(safe_error_payload(msg, "PAYLOAD_TOO_LARGE")), 413
        flash(msg)
        return render_template("upload_navigation.html"), 413

    @flask_app.errorhandler(404)
    def handle_not_found(_exc: Exception) -> Any:
        if wants_json_response():
            return jsonify(safe_error_payload("Resource not found.", "NOT_FOUND")), 404
        return Response("Resource not found.", status=404)

    @flask_app.errorhandler(500)
    def handle_internal_error(exc: Exception) -> Any:
        logger.exception("Unhandled server error: %s", exc)
        if wants_json_response():
            return (
                jsonify(
                    safe_error_payload(
                        "An unexpected internal error occurred.", "INTERNAL_ERROR"
                    )
                ),
                500,
            )
        return Response("An unexpected internal error occurred.", status=500)
