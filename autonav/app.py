"""Flask application factory and HTTP/SSE route handlers for AutoNav AI."""

from __future__ import annotations

import atexit
import logging
from datetime import timedelta
from typing import Any

import cv2
from flask import (
    Flask,
    Response,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    stream_with_context,
    url_for,
)
from werkzeug.exceptions import RequestEntityTooLarge

from autonav.advisory import SIMULATION_NOTICE
from autonav.config import AppConfig
from autonav.detector import ClassConfigurationError, ModelLoadError, ObjectDetector
from autonav.logging_config import configure_logging
from autonav.security import (
    MediaValidationError,
    PathTraversalError,
    RateLimiter,
    UploadManager,
    UploadSizeError,
    apply_security_headers,
    get_client_identifier,
    get_or_create_client_session_id,
    get_or_create_csrf_token,
    is_local_request,
    safe_error_payload,
    validate_csrf_token,
)
from autonav.streaming import StreamSessionManager

logger = logging.getLogger(__name__)

_NO_STORE_PREFIXES = (
    "/start_stream",
    "/stop_stream",
    "/video_feed",
    "/events_stream",
    "/labels_stream",
    "/navigation_stream",
    "/health",
)


def _wants_json_response() -> bool:
    if request.is_json or request.path in {"/start_stream", "/stop_stream", "/health"}:
        return True
    best = request.accept_mimetypes.best_match(["application/json", "text/html"])
    return (
        best == "application/json"
        and request.accept_mimetypes[best] > request.accept_mimetypes["text/html"]
    )


def create_app(
    config: AppConfig | None = None,
    *,
    detector: ObjectDetector | None = None,
    capture_factory: Any = cv2.VideoCapture,
    jpeg_encoder: Any = cv2.imencode,
    load_model_on_startup: bool = True,
) -> Flask:
    """Create and configure the AutoNav AI Flask application.

    Args:
        config: Optional explicit AppConfig; defaults to environment variables.
        detector: Optional pre-built ObjectDetector (useful for testing).
        capture_factory: VideoCapture factory injected into upload/stream managers.
        jpeg_encoder: JPEG encoder function injected into stream sessions.
        load_model_on_startup: Whether to load the YOLO model during app creation.

    Returns:
        Configured Flask application instance.
    """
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

    if detector is None:
        detector = ObjectDetector(
            model_path=app_config.model_path,
            allowed_classes=app_config.allowed_classes,
            confidence_threshold=app_config.confidence_threshold,
            iou_threshold=app_config.iou_threshold,
            imgsz=app_config.inference_imgsz,
            device=app_config.device,
        )

    model_error_code: str | None = None
    if load_model_on_startup and not detector.is_loaded:
        try:
            detector.load()
        except (ModelLoadError, ClassConfigurationError) as exc:
            model_error_code = type(exc).__name__
            logger.error("Model failed to load during startup: %s", exc)

    upload_manager = UploadManager(app_config, capture_factory=capture_factory)
    stream_manager = StreamSessionManager(
        app_config,
        detector,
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
        "detector": detector,
        "upload_manager": upload_manager,
        "stream_manager": stream_manager,
        "rate_limiter": rate_limiter,
        "model_error": model_error_code,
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

        if request.method == "POST" and app_config.csrf_enabled:
            if not validate_csrf_token(request):
                logger.warning(
                    "Rejected POST request due to invalid CSRF token on path=%s.",
                    request.path,
                )
                if _wants_json_response():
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

    @flask_app.route("/")
    def index() -> str:
        return render_template("index.html")

    @flask_app.route("/health")
    def health() -> tuple[Response, int]:
        loaded = detector.is_loaded
        status_code = 200 if loaded else 503
        return (
            jsonify(
                {
                    "ok": loaded,
                    "model_loaded": loaded,
                    "model_status": "loaded" if loaded else "unavailable",
                    "device": detector.device,
                    "active_sessions": stream_manager.active_session_count(),
                    "simulation_only": True,
                }
            ),
            status_code,
        )

    @flask_app.route("/navigation")
    def navigation_menu() -> str:
        return render_template("navigation_menu.html")

    @flask_app.route("/upload_navigation", methods=["GET", "POST"])
    def upload_navigation() -> Any:
        if request.method == "POST":
            client_key = get_client_identifier(request)
            allowed, retry_after = rate_limiter.check_and_record(
                client_key,
                "upload",
                app_config.rate_limit_upload_max,
                app_config.rate_limit_window_sec,
            )
            if not allowed:
                flash(
                    f"Too many upload requests. Please wait {int(retry_after) + 1}s and try again."
                )
                return render_template("upload_navigation.html"), 429

            client_id = get_or_create_client_session_id()
            file_storage = request.files.get("video_file")
            try:
                record = upload_manager.save_upload(file_storage, client_id)
            except UploadSizeError:
                flash(
                    f"Uploaded file exceeds maximum allowed size of "
                    f"{app_config.max_upload_bytes // (1024 * 1024)} MB."
                )
                return render_template("upload_navigation.html"), 413
            except (MediaValidationError, PathTraversalError) as exc:
                flash(str(exc))
                return render_template("upload_navigation.html"), 400
            except Exception as exc:
                logger.exception("Unexpected upload processing error: %s", exc)
                flash("Unable to process the uploaded video file.")
                return render_template("upload_navigation.html"), 400

            return redirect(
                url_for(
                    "live_navigation",
                    source="uploaded",
                    filename=record.stored_filename,
                )
            )

        return render_template("upload_navigation.html")

    @flask_app.route("/live_navigation")
    def live_navigation() -> str:
        return render_template(
            "live_navigation.html",
            allow_live_camera=app_config.allow_live_camera,
        )

    @flask_app.route("/start_stream", methods=["POST"])
    def start_stream() -> tuple[Response, int]:
        client_key = get_client_identifier(request)
        allowed, retry_after = rate_limiter.check_and_record(
            client_key,
            "stream_start",
            app_config.rate_limit_stream_max,
            app_config.rate_limit_window_sec,
        )
        if not allowed:
            return (
                jsonify(
                    safe_error_payload(
                        f"Rate limit exceeded. Retry in {int(retry_after) + 1}s.",
                        "RATE_LIMITED",
                    )
                ),
                429,
            )

        if not detector.is_loaded:
            return (
                jsonify(
                    safe_error_payload(
                        "Detection model is unavailable. Check server configuration.",
                        "INFERENCE_ERROR",
                    )
                ),
                503,
            )

        payload = request.get_json(silent=True)
        if isinstance(payload, dict):
            source_type = str(payload.get("source", "live"))
            filename = str(payload.get("filename", ""))
        else:
            source_type = request.form.get("source", "live")
            filename = request.form.get("filename", "")

        client_id = get_or_create_client_session_id()

        if source_type == "uploaded":
            try:
                record = upload_manager.get_authorized_upload(filename, client_id)
            except PathTraversalError:
                return (
                    jsonify(
                        safe_error_payload("Invalid video identifier.", "INVALID_PATH")
                    ),
                    400,
                )
            except FileNotFoundError:
                return (
                    jsonify(
                        safe_error_payload("Uploaded video not found.", "NOT_FOUND")
                    ),
                    404,
                )
            except PermissionError:
                return (
                    jsonify(
                        safe_error_payload(
                            "You are not authorized to access this video.", "FORBIDDEN"
                        )
                    ),
                    403,
                )
            source_arg: str | int = str(record.path)
            is_live = False
        elif source_type == "live":
            if not app_config.allow_live_camera:
                return (
                    jsonify(
                        safe_error_payload(
                            "Live camera streaming is disabled by configuration.",
                            "CAMERA_DISABLED",
                        )
                    ),
                    403,
                )
            if not app_config.allow_remote_camera and not is_local_request(request):
                return (
                    jsonify(
                        safe_error_payload(
                            "Live camera streaming is restricted to local requests.",
                            "REMOTE_CAMERA_FORBIDDEN",
                        )
                    ),
                    403,
                )
            source_arg = app_config.camera_index
            is_live = True
        else:
            return (
                jsonify(
                    safe_error_payload(
                        "Invalid stream source type.", "INVALID_SOURCE"
                    )
                ),
                400,
            )

        session_obj, err = stream_manager.start_session(
            owner_session_id=client_id,
            source=source_arg,
            is_live=is_live,
        )
        if session_obj is None:
            code = "CAMERA_UNAVAILABLE" if is_live else "VIDEO_OPEN_FAILED"
            return (
                jsonify(
                    safe_error_payload(err or "Unable to start video stream.", code)
                ),
                503,
            )

        return (
            jsonify(
                {
                    "ok": True,
                    "stream_id": session_obj.stream_id,
                    "source": source_type,
                }
            ),
            200,
        )

    @flask_app.route("/stop_stream", methods=["POST"])
    def stop_stream() -> tuple[Response, int]:
        payload = request.get_json(silent=True)
        if isinstance(payload, dict):
            stream_id = payload.get("stream_id")
        else:
            stream_id = request.form.get("stream_id")

        client_id = get_or_create_client_session_id()
        stopped = stream_manager.stop_session(
            client_id,
            stream_id=stream_id
            if isinstance(stream_id, str) and stream_id
            else None,
        )
        return jsonify({"ok": True, "stopped": stopped}), 200

    @flask_app.route("/video_feed")
    def video_feed() -> Response:
        client_id = get_or_create_client_session_id()
        stream_id = request.args.get("stream_id") or None
        sess = stream_manager.get_authorized_session(client_id, stream_id)
        if sess is None:
            return Response("Stream session not found or not started.", status=404)

        return Response(
            stream_with_context(sess.iter_mjpeg()),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    def _sse_response(channel: str) -> Response:
        client_id = get_or_create_client_session_id()
        stream_id = request.args.get("stream_id") or None
        sess = stream_manager.get_authorized_session(client_id, stream_id)
        if sess is None:
            return Response("Stream session not found.", status=404)

        return Response(
            stream_with_context(sess.iter_sse_events(channel=channel)),
            mimetype="text/event-stream",
            headers={"X-Accel-Buffering": "no"},
        )

    @flask_app.route("/events_stream")
    def events_stream() -> Response:
        return _sse_response("events")

    @flask_app.route("/labels_stream")
    def labels_stream() -> Response:
        return _sse_response("labels")

    @flask_app.route("/navigation_stream")
    def navigation_stream() -> Response:
        return _sse_response("navigation")

    @flask_app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_exc: RequestEntityTooLarge) -> Any:
        msg = (
            f"Uploaded file exceeds maximum allowed size of "
            f"{app_config.max_upload_bytes // (1024 * 1024)} MB."
        )
        if _wants_json_response():
            return jsonify(safe_error_payload(msg, "PAYLOAD_TOO_LARGE")), 413
        flash(msg)
        return render_template("upload_navigation.html"), 413

    @flask_app.errorhandler(404)
    def handle_not_found(_exc: Exception) -> Any:
        if _wants_json_response():
            return jsonify(safe_error_payload("Resource not found.", "NOT_FOUND")), 404
        return Response("Resource not found.", status=404)

    @flask_app.errorhandler(500)
    def handle_internal_error(exc: Exception) -> Any:
        logger.exception("Unhandled server error: %s", exc)
        if _wants_json_response():
            return (
                jsonify(
                    safe_error_payload(
                        "An unexpected internal error occurred.", "INTERNAL_ERROR"
                    )
                ),
                500,
            )
        return Response("An unexpected internal error occurred.", status=500)

    return flask_app
