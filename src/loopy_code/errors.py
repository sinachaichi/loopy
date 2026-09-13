"""Errors that are shown to the user as a short message, not a traceback."""

from __future__ import annotations

import httpx


class LoopyError(Exception):
    """Base class for expected failures."""


class NetworkError(LoopyError):
    """The server could not be reached or the connection broke."""


class APIError(LoopyError):
    """The server answered with an error."""

    def __init__(
        self,
        message: str,
        status: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        # Seconds the server asked us to wait, from the Retry-After header.
        self.retry_after = retry_after


class AuthError(APIError):
    pass


class RateLimitError(APIError):
    pass


class ServerError(APIError):
    pass


def error_from_response(response: httpx.Response) -> APIError:
    """Build the right APIError for a failed response that was already read."""
    status = response.status_code
    detail = _error_detail(response)
    retry_after = parse_retry_after(response.headers.get("retry-after"))
    if status in (401, 403):
        return AuthError(
            f"authentication failed ({status}): {detail}. "
            "Check the API key with `loopy config`.",
            status,
        )
    if status == 429:
        return RateLimitError(f"rate limited (429): {detail}", status, retry_after)
    if status >= 500:
        return ServerError(f"server error ({status}): {detail}", status, retry_after)
    return APIError(f"request failed ({status}): {detail}", status)


def parse_retry_after(value: str | None) -> float | None:
    """Seconds from a Retry-After header. The HTTP date form is ignored."""
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


def _error_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text.strip()[:200] or response.reason_phrase
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict) and isinstance(error.get("message"), str):
        return str(error["message"])
    if isinstance(error, str):
        return error
    return response.text.strip()[:200]
