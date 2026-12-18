"""Flask Blueprint defining web pages, streaming endpoints, and JSON APIs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from flask import (
    Blueprint,
    Response,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    stream_with_context,
    url_for,
)

from autonav.api.schemas import (
    StartStreamRequest,
    load_research_reports,
    parse_settings_payload,
)
from autonav.perception.detector import ModelLoadError
from autonav.services.session_manager import (
    get_client_identifier,
    get_or_create_client_session_id,
    is_local_request,
    safe_error_payload,
)
from autonav.utils.performance import capture_system_telemetry
from autonav.utils.validators import (
    MediaValidationError,
    PathTraversalError,
    UploadSizeError,
    resolve_contained_path,
)

logger = logging.getLogger(__name__)

autonav_bp = Blueprint("autonav", __name__)


def _ext() -> dict[str, Any]:
    return current_app.extensions["autonav"]


@autonav_bp.route("/")
def index() -> str:
    return render_template("index.html")


@autonav_bp.route("/navigation")
def navigation_menu() -> str:
    return render_template("navigation_menu.html")


@autonav_bp.route("/overview")
def overview_page() -> str:
    return render_template("overview.html")


@autonav_bp.route("/model-comparison")
def model_comparison_page() -> str:
    return render_template("model_comparison.html")


@autonav_bp.route("/research-analytics")
def research_analytics_page() -> str:
    return render_template("research_analytics.html")


@autonav_bp.route("/settings")
def settings_page() -> str:
    return render_template("settings.html")


@autonav_bp.route("/system-health")
def system_health_page() -> str:
    return render_template("system_health.html")


@autonav_bp.route("/health")
def health() -> tuple[Response, int]:
    ext = _ext()
    detector = ext["model_manager"].detector
    stream_manager = ext["stream_manager"]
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


@autonav_bp.route("/api/status")
def api_status() -> tuple[Response, int]:
    ext = _ext()
    model_mgr = ext["model_manager"]
    stream_mgr = ext["stream_manager"]
    telemetry = capture_system_telemetry()
    snapshot = model_mgr.status_snapshot()
    return (
        jsonify(
            {
                "ok": True,
                "simulation_only": True,
                "telemetry": telemetry.to_dict(),
                "perception": snapshot,
                "streams": stream_mgr.telemetry_overview(),
            }
        ),
        200,
    )


@autonav_bp.route("/api/settings", methods=["GET", "POST"])
def api_settings() -> tuple[Response, int]:
    ext = _ext()
    model_mgr = ext["model_manager"]
    if request.method == "GET":
        return jsonify({"ok": True, "settings": model_mgr.status_snapshot()}), 200

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return (
            jsonify(safe_error_payload("Expected JSON payload.", "INVALID_PAYLOAD")),
            400,
        )

    try:
        updates = parse_settings_payload(payload)
        model_mgr.update_runtime_settings(**updates)
        return (
            jsonify({"ok": True, "settings": model_mgr.status_snapshot()}),
            200,
        )
    except (ValueError, ModelLoadError) as exc:
        return jsonify(safe_error_payload(str(exc), "INVALID_SETTINGS")), 400


@autonav_bp.route("/api/reports")
def api_reports() -> tuple[Response, int]:
    return jsonify({"ok": True, "reports": load_research_reports()}), 200


@autonav_bp.route("/reports/figures/<path:filename>")
def report_figure(filename: str) -> Response:
    fig_dir = Path("reports/figures").resolve()
    try:
        resolved = resolve_contained_path(fig_dir, filename)
    except PathTraversalError:
        return Response("Invalid figure name.", status=400)
    if not resolved.exists():
        return Response("Figure not found.", status=404)
    return send_from_directory(fig_dir, resolved.name)


@autonav_bp.route("/upload_navigation", methods=["GET", "POST"])
def upload_navigation() -> Any:
    ext = _ext()
    app_config = ext["model_manager"].config
    rate_limiter = ext["rate_limiter"]
    upload_manager = ext["upload_manager"]

    if request.method == "POST":
        client_key = get_client_identifier(request)
        allowed, retry_after = rate_limiter.check_and_record(
            client_key,
            "upload",
            app_config.rate_limit_upload_max,
            app_config.rate_limit_window_sec,
        )
        if not allowed:
            msg = (
                f"Too many upload requests. Please wait {int(retry_after) + 1}s and try again."
            )
            if request.accept_mimetypes.best == "application/json":
                return jsonify(safe_error_payload(msg, "RATE_LIMITED")), 429
            flash(msg)
            return render_template("upload_navigation.html"), 429

        client_id = get_or_create_client_session_id()
        file_storage = request.files.get("video_file")
        try:
            record = upload_manager.save_upload(file_storage, client_id)
        except UploadSizeError:
            msg = (
                f"Uploaded file exceeds maximum allowed size of "
                f"{app_config.max_upload_bytes // (1024 * 1024)} MB."
            )
            if request.accept_mimetypes.best == "application/json":
                return jsonify(safe_error_payload(msg, "PAYLOAD_TOO_LARGE")), 413
            flash(msg)
            return render_template("upload_navigation.html"), 413
        except (MediaValidationError, PathTraversalError) as exc:
            if request.accept_mimetypes.best == "application/json":
                return jsonify(safe_error_payload(str(exc), "INVALID_UPLOAD")), 400
            flash(str(exc))
            return render_template("upload_navigation.html"), 400
        except Exception as exc:
            logger.exception("Unexpected upload processing error: %s", exc)
            msg = "Unable to process the uploaded video file."
            if request.accept_mimetypes.best == "application/json":
                return jsonify(safe_error_payload(msg, "INVALID_UPLOAD")), 400
            flash(msg)
            return render_template("upload_navigation.html"), 400

        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return (
                jsonify(
                    {
                        "ok": True,
                        "filename": record.stored_filename,
                        "original_filename": record.original_filename,
                        "metadata": {
                            "width": record.metadata.width,
                            "height": record.metadata.height,
                            "fps": record.metadata.fps,
                            "frame_count": record.metadata.frame_count,
                            "duration_sec": record.metadata.duration_sec,
                        },
                        "redirect_url": url_for(
                            "autonav.live_navigation",
                            source="uploaded",
                            filename=record.stored_filename,
                        ),
                    }
                ),
                200,
            )

        return redirect(
            url_for(
                "autonav.live_navigation",
                source="uploaded",
                filename=record.stored_filename,
            )
        )

    return render_template("upload_navigation.html")


@autonav_bp.route("/live_navigation")
def live_navigation() -> str:
    app_config = _ext()["model_manager"].config
    return render_template(
        "live_navigation.html",
        allow_live_camera=app_config.allow_live_camera,
    )


@autonav_bp.route("/start_stream", methods=["POST"])
def start_stream() -> tuple[Response, int]:
    ext = _ext()
    app_config = ext["model_manager"].config
    detector = ext["model_manager"].detector
    rate_limiter = ext["rate_limiter"]
    upload_manager = ext["upload_manager"]
    stream_manager = ext["stream_manager"]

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

    req_data = StartStreamRequest.from_request(request)
    client_id = get_or_create_client_session_id()

    if req_data.source == "uploaded":
        try:
            record = upload_manager.get_authorized_upload(req_data.filename, client_id)
        except PathTraversalError:
            return (
                jsonify(safe_error_payload("Invalid video identifier.", "INVALID_PATH")),
                400,
            )
        except FileNotFoundError:
            return (
                jsonify(safe_error_payload("Uploaded video not found.", "NOT_FOUND")),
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
    elif req_data.source == "live":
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
            jsonify(safe_error_payload("Invalid stream source type.", "INVALID_SOURCE")),
            400,
        )

    session_obj, err = stream_manager.start_session(
        owner_session_id=client_id,
        source=source_arg,
        is_live=is_live,
        show_segmentation_overlay=req_data.show_segmentation_overlay,
        show_depth_inset=req_data.show_depth_inset,
    )
    if session_obj is None:
        code = "CAMERA_UNAVAILABLE" if is_live else "VIDEO_OPEN_FAILED"
        return (
            jsonify(safe_error_payload(err or "Unable to start video stream.", code)),
            503,
        )

    return (
        jsonify(
            {
                "ok": True,
                "stream_id": session_obj.stream_id,
                "source": req_data.source,
            }
        ),
        200,
    )


@autonav_bp.route("/stop_stream", methods=["POST"])
def stop_stream() -> tuple[Response, int]:
    payload = request.get_json(silent=True)
    stream_id = (
        payload.get("stream_id")
        if isinstance(payload, dict)
        else request.form.get("stream_id")
    )
    client_id = get_or_create_client_session_id()
    stopped = _ext()["stream_manager"].stop_session(
        client_id,
        stream_id=stream_id if isinstance(stream_id, str) and stream_id else None,
    )
    return jsonify({"ok": True, "stopped": stopped}), 200


@autonav_bp.route("/pause_stream", methods=["POST"])
def pause_stream() -> tuple[Response, int]:
    payload = request.get_json(silent=True)
    stream_id = (
        payload.get("stream_id")
        if isinstance(payload, dict)
        else request.form.get("stream_id")
    )
    client_id = get_or_create_client_session_id()
    sess = _ext()["stream_manager"].get_authorized_session(
        client_id, stream_id if isinstance(stream_id, str) and stream_id else None
    )
    if sess is None:
        return jsonify(safe_error_payload("Stream session not found.", "NOT_FOUND")), 404
    sess.pause()
    return jsonify({"ok": True, "status": sess.status}), 200


@autonav_bp.route("/resume_stream", methods=["POST"])
def resume_stream() -> tuple[Response, int]:
    payload = request.get_json(silent=True)
    stream_id = (
        payload.get("stream_id")
        if isinstance(payload, dict)
        else request.form.get("stream_id")
    )
    client_id = get_or_create_client_session_id()
    sess = _ext()["stream_manager"].get_authorized_session(
        client_id, stream_id if isinstance(stream_id, str) and stream_id else None
    )
    if sess is None:
        return jsonify(safe_error_payload("Stream session not found.", "NOT_FOUND")), 404
    sess.resume()
    return jsonify({"ok": True, "status": sess.status}), 200


@autonav_bp.route("/api/session/<stream_id>/export")
def export_session_analysis(stream_id: str) -> Response | tuple[Response, int]:
    client_id = get_or_create_client_session_id()
    sess = _ext()["stream_manager"].get_authorized_session(client_id, stream_id)
    if sess is None:
        return jsonify(safe_error_payload("Stream session not found.", "NOT_FOUND")), 404
    return (
        jsonify(
            {
                "ok": True,
                "stream_id": sess.stream_id,
                "status": sess.status,
                "telemetry": sess.telemetry_snapshot(),
                "frames": sess.history_snapshot(),
            }
        ),
        200,
    )


@autonav_bp.route("/video_feed")
def video_feed() -> Response:
    client_id = get_or_create_client_session_id()
    stream_id = request.args.get("stream_id") or None
    sess = _ext()["stream_manager"].get_authorized_session(client_id, stream_id)
    if sess is None:
        return Response("Stream session not found or not started.", status=404)

    return Response(
        stream_with_context(sess.iter_mjpeg()),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


def _sse_response(channel: str) -> Response:
    client_id = get_or_create_client_session_id()
    stream_id = request.args.get("stream_id") or None
    sess = _ext()["stream_manager"].get_authorized_session(client_id, stream_id)
    if sess is None:
        return Response("Stream session not found.", status=404)

    return Response(
        stream_with_context(sess.iter_sse_events(channel=channel)),
        mimetype="text/event-stream",
        headers={"X-Accel-Buffering": "no"},
    )


@autonav_bp.route("/events_stream")
def events_stream() -> Response:
    return _sse_response("events")


@autonav_bp.route("/labels_stream")
def labels_stream() -> Response:
    return _sse_response("labels")


@autonav_bp.route("/navigation_stream")
def navigation_stream() -> Response:
    return _sse_response("navigation")
