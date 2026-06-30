"""Errors that are shown to the user as a short message, not a traceback."""

from __future__ import annotations

import httpx


class LoopyError(Exception):
    """Base class for expected failures."""


class NetworkError(LoopyError):
    """The server could not be reached or the connection broke."""


class APIError(LoopyError):
    """The server answered with an error."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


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
    if status in (401, 403):
        return AuthError(
            f"authentication failed ({status}): {detail}. "
            "Check the API key with `loopy config`.",
            status,
        )
    if status == 429:
        return RateLimitError(f"rate limited (429): {detail}", status)
    if status >= 500:
        return ServerError(f"server error ({status}): {detail}", status)
    return APIError(f"request failed ({status}): {detail}", status)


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
