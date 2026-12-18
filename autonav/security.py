"""Backward-compatibility shim re-exporting security services and validators."""

from autonav.services.session_manager import (
    RateLimiter,
    apply_security_headers,
    get_client_identifier,
    get_or_create_client_session_id,
    get_or_create_csrf_token,
    is_local_request,
    safe_error_payload,
    validate_csrf_token,
)
from autonav.services.upload_manager import (
    UploadManager,
    UploadRecord,
    VideoMetadata,
    has_valid_video_signature,
    os_safe_unlink,
    validate_video_file,
)
from autonav.utils.validators import (
    MediaValidationError,
    PathTraversalError,
    UploadSizeError,
    extract_allowed_extension,
    resolve_contained_path,
)

__all__ = [
    "MediaValidationError",
    "PathTraversalError",
    "RateLimiter",
    "UploadManager",
    "UploadRecord",
    "UploadSizeError",
    "VideoMetadata",
    "apply_security_headers",
    "extract_allowed_extension",
    "get_client_identifier",
    "get_or_create_client_session_id",
    "get_or_create_csrf_token",
    "has_valid_video_signature",
    "is_local_request",
    "os_safe_unlink",
    "resolve_contained_path",
    "safe_error_payload",
    "validate_csrf_token",
    "validate_video_file",
]
