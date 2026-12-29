"""HTTP transport.  The only place a socket is opened; swappable in tests."""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

USER_AGENT = "predicted-predictions-week-bot/0.1 (+python-stdlib)"


class NetworkError(Exception):
    """The request did not complete: timeout, refused, reset.  Outcome unknown."""


@dataclass
class HttpResponse:
    status: int
    headers: dict[str, str] = field(default_factory=dict)
    body: bytes = b""

    def header(self, name: str) -> str | None:
        return self.headers.get(name.lower())

    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8"))


class Transport(Protocol):
    def request(self, method: str, url: str, headers: dict[str, str], body: bytes | None,
                timeout: float) -> HttpResponse: ...


class UrllibTransport:
    """Standard-library HTTPS transport with a hard timeout."""

    def __init__(self, user_agent: str = USER_AGENT):
        self.user_agent = user_agent

    def request(self, method: str, url: str, headers: dict[str, str], body: bytes | None,
                timeout: float) -> HttpResponse:
        request = urllib.request.Request(url, data=body, method=method)
        request.add_header("User-Agent", self.user_agent)
        request.add_header("Accept", "application/json")
        for name, value in headers.items():
            request.add_header(name, value)
        if body is not None:
            request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                return HttpResponse(resp.status, _lower(resp.headers), resp.read())
        except urllib.error.HTTPError as exc:
            try:
                payload = exc.read()
            except Exception:  # pragma: no cover - body unreadable
                payload = b""
            return HttpResponse(exc.code, _lower(exc.headers), payload)
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError,
                BrokenPipeError, OSError, ValueError) as exc:
            raise NetworkError(f"{method} {url} failed: {exc.__class__.__name__}: {exc}") from exc


def _lower(headers) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        for name, value in headers.items():
            out[name.lower()] = value
    except AttributeError:  # pragma: no cover
        pass
    return out


class ReadOnlyTransport:
    """Wraps a transport and refuses anything that could change venue state."""

    def __init__(self, inner: Transport):
        self.inner = inner
        self.blocked: list[str] = []

    def request(self, method: str, url: str, headers: dict[str, str], body: bytes | None,
                timeout: float) -> HttpResponse:
        if method.upper() not in ("GET", "HEAD"):
            self.blocked.append(f"{method.upper()} {url}")
            raise NetworkError(f"dry-run: {method.upper()} {url} blocked")
        return self.inner.request(method, url, headers, body, timeout)
