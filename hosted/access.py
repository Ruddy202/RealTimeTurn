"""Reviewer access sessions for the browser-hosted demonstration."""

import hashlib
import hmac
import ipaddress
import os
import secrets
from time import monotonic, time

from aiohttp import web

COOKIE = "rtt_review"
SESSION_SECONDS = 1800
ATTEMPT_SECONDS = 60
SOURCE_ATTEMPTS = 5
TOTAL_ATTEMPTS = 40
TICKET_SECONDS = 8

PROMPT = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>RealTimeTurn reviewer access</title>
<style>body{font:1rem system-ui;margin:5vh auto;max-width:29rem;padding:1rem}
input,button{font:inherit;margin:.4rem 0;padding:.45rem}</style>
<main><h1>RealTimeTurn reviewer access</h1>
<form action="/api/access" method="post">
<label for="code">Reviewer access code</label><br>
<input id="code" name="code" type="password" maxlength="128" required autocomplete="off">
<button>Unlock demo</button></form></main></html>
"""


def prompt(status=200):
    page = PROMPT if status == 200 else PROMPT.replace("<form", "<p>Access code rejected.</p><form")
    return web.Response(status=status, text=page, content_type="text/html", headers={"Referrer-Policy": "same-origin"})


def access_mode():
    has_code = bool(os.environ.get("RTT_ACCESS_CODE"))
    default = "required" if has_code or os.environ.get("SPACE_ID") else "open"
    mode = os.environ.get("RTT_REVIEW_ACCESS_MODE", default)
    if mode not in ("required", "open"):
        raise ValueError("RTT_REVIEW_ACCESS_MODE must be required or open.")
    if mode == "required" and not has_code:
        raise ValueError("Set the RTT_ACCESS_CODE secret for required reviewer access.")
    return mode


class RequestLimit:
    def __init__(self, per_source, total):
        self.per_source = per_source
        self.capacity = total
        self.until = 0
        self.counts = {}
        self.total = 0

    def take(self, source, amount=1):
        now = monotonic()
        if now >= self.until:
            self.until = now + ATTEMPT_SECONDS
            self.counts.clear()
            self.total = 0
        count = self.counts.get(source, 0)
        if count + amount > self.per_source or self.total + amount > self.capacity:
            raise web.HTTPTooManyRequests(headers={"Retry-After": str(int(self.until - now) + 1)})
        self.counts[source] = count + amount
        self.total += amount


class Admission:
    def __init__(self):
        self.requests = RequestLimit(per_source=6, total=36)
        self.upgrades = RequestLimit(per_source=16, total=96)
        self.audio = RequestLimit(per_source=24, total=144)
        self.wav_bytes = RequestLimit(per_source=32 * 2**20, total=128 * 2**20)
        self.cold_bytes = RequestLimit(per_source=384 * 2**20, total=768 * 2**20)
        self.tickets = {}

    def issue(self, source, selection):
        now = monotonic()
        self.tickets = {peer: entry for peer, entry in self.tickets.items() if entry[0] > now}
        token = "rtt-" + secrets.token_urlsafe(24)
        self.tickets[source] = (now + TICKET_SECONDS, token, selection)
        return token

    def consume(self, source, token):
        entry = self.tickets.get(source)
        if entry is None or entry[0] <= monotonic() or not token.isascii() or not hmac.compare_digest(token, entry[1]):
            raise web.HTTPUnauthorized(text="An active session ticket is required")
        del self.tickets[source]
        return entry[2]


class ReviewAccess:
    def __init__(self, code, origins, behind_space):
        self.code = code.encode()
        self.origins = origins
        self.behind_space = behind_space
        self.secure = all(origin.startswith("https://") for origin in origins)
        self.key = secrets.token_bytes(32)
        self.until = 0
        self.failed = {}
        self.total = 0

    def sign(self, claim):
        return hmac.new(self.key, claim.encode(), hashlib.sha256).hexdigest()

    def permits(self, request):
        if not self.code:
            return True
        token = request.cookies.get(COOKIE, "")
        if not token.isascii() or len(token) > 128:
            return False
        claim, separator, signature = token.rpartition(".")
        expiry, _, nonce = claim.partition(".")
        return bool(
            separator
            and nonce
            and expiry.isdecimal()
            and int(expiry) > time()
            and hmac.compare_digest(signature, self.sign(claim))
        )

    def source(self, request):
        peer = request.remote or "unknown"
        if self.behind_space:
            try:
                if ipaddress.ip_address(peer).is_private:
                    # The ingress appends the connecting address. Ignore caller-controlled prefixes.
                    tail = request.headers.get("X-Forwarded-For", "").rsplit(",", 1)[-1].strip()
                    return str(ipaddress.ip_address(tail))
            except ValueError:
                pass
        return peer

    async def unlock(self, request):
        if not self.code:
            raise web.HTTPNotFound()
        if request.headers.get("Origin") not in self.origins:
            raise web.HTTPForbidden()
        if request.content_type != "application/x-www-form-urlencoded":
            raise web.HTTPUnsupportedMediaType()
        form = await request.post()
        source = self.source(request)
        now = monotonic()
        if now >= self.until:
            self.until = now + ATTEMPT_SECONDS
            self.failed.clear()
            self.total = 0
        if self.total >= TOTAL_ATTEMPTS or self.failed.get(source, 0) >= SOURCE_ATTEMPTS:
            raise web.HTTPTooManyRequests(headers={"Retry-After": str(int(self.until - now) + 1)})
        submitted = form.get("code", "")
        if not isinstance(submitted, str) or not hmac.compare_digest(submitted.encode(), self.code):
            self.failed[source] = self.failed.get(source, 0) + 1
            self.total += 1
            return prompt(401)
        claim = f"{int(time()) + SESSION_SECONDS}.{secrets.token_urlsafe(18)}"
        response = web.HTTPSeeOther(location="/")
        response.set_cookie(
            COOKIE,
            f"{claim}.{self.sign(claim)}",
            max_age=SESSION_SECONDS,
            httponly=True,
            secure=self.secure,
            samesite="Strict",
            path="/",
        )
        return response
