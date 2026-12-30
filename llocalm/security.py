"""Keep web pages away from the local server.

LLocaLM has no login, so any site open in the browser could try to call it. Two checks stop that:
- Host: must be this machine or an IP address. DNS rebinding always uses a domain name.
- Origin: browsers send it on cross-site requests; it must be the UI itself or another local page."""

import ipaddress
from collections.abc import Iterable
from urllib.parse import urlsplit

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse

# Chat answers are untrusted: nothing in them may load remote content (e.g. an image URL that leaks the chat).
CSP = ("default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; "
       "object-src 'none'; base-uri 'none'; frame-ancestors 'none'")


def _hostname(netloc: str) -> str:
    try:
        return (urlsplit(netloc if "//" in netloc else f"//{netloc}").hostname or "").lower()
    except ValueError:
        return ""


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def allowed(host_header: str, origin: str | None, extra_hosts: Iterable[str] = ()) -> bool:
    extra = {h.lower() for h in extra_hosts}
    host = _hostname(host_header)
    if not (host == "localhost" or _is_ip(host) or host in extra):
        return False
    if origin is None:
        return True
    origin_host = _hostname(origin) if "//" in origin else ""  # "null" is never allowed
    same = origin.split("//", 1)[-1].lower() == host_header.lower()
    return bool(origin_host) and (same or _is_loopback(origin_host) or origin_host in extra)


class LocalOnly:
    """Plain ASGI middleware, so streamed answers and client disconnects are left untouched."""

    def __init__(self, app, hosts: Iterable[str] = ()):
        self.app, self.hosts = app, hosts

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        if not allowed(headers.get("host", ""), headers.get("origin"), self.hosts):
            response = JSONResponse({"detail": "Host or origin not allowed. See allowed_hosts in the README."}, 403)
            return await response(scope, receive, send)

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                out = MutableHeaders(scope=message)
                out["X-Content-Type-Options"] = "nosniff"
                if scope["path"] not in ("/docs", "/redoc"):  # FastAPI's docs load scripts from a CDN
                    out["Content-Security-Policy"] = CSP
            await send(message)

        await self.app(scope, receive, send_with_headers)
