"""Opt-in upload client (stdlib only). Never raises: failures become UploadOutcome(ok=False)."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

from .lot import lot_request
from .resultjson import canonical_dumps, for_upload, run_id


@dataclass(frozen=True)
class UploadOutcome:
    ok: bool
    url: str | None
    grade: dict | None
    delete_token: str | None
    error: str | None
    n: int | None = None
    reason: str | None = None  # server's explanation when grade is None
    certifiable: bool | None = None  # server's verdict on a --certify upload (None: not said)
    certify_note: str | None = None  # why the server refused to certify
    card_url: str | None = None  # the card's history page


KEY_REJECTED = "API key was rejected by the server"
LOT_NEEDS_KEY = "the server takes a lot only with an account key, and none was sent"


class _Redirected(Exception):
    def __init__(self, code: int) -> None:
        super().__init__(f"server redirected the upload (HTTP {code}); check the --server URL")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow a redirect: it would carry the API key to whatever host the server names."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        raise _Redirected(code)


_opener = urllib.request.build_opener(_NoRedirect)


def _open(req, timeout):
    return _opener.open(req, timeout=timeout)


def _error_text(e: BaseException, api_key: str | None = None) -> str:
    if isinstance(e, urllib.error.HTTPError) and e.code == 401:
        return KEY_REJECTED
    if isinstance(e, _Redirected):
        return str(e)
    text = " ".join(f"{type(e).__name__}: {e}".split())
    if api_key:
        text = text.replace(api_key, "[redacted]")
    return text


def _fail(e: BaseException, api_key: str | None = None) -> UploadOutcome:
    return UploadOutcome(False, None, None, None, _error_text(e, api_key))


def _headers(api_key: str | None, extra: dict | None = None) -> dict:
    headers = {"Content-Type": "application/json", **(extra or {})}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
KEY_INVALID = "the API key contains invalid characters"
SERVER_INVALID = "the --server URL is not valid"
SERVER_NOT_HTTP = "the --server URL must start with http:// or https://"


def _split(server: str) -> tuple[str, str | None] | None:
    """The server URL's scheme and host, or None for a malformed URL such as http://[::1."""
    try:
        parts = urllib.parse.urlsplit(server)
        return parts.scheme, parts.hostname
    except ValueError:
        return None


def server_host(server: str) -> str | None:
    """The host a server URL names, or None when it has none or is malformed."""
    split = _split(server)
    return split[1] if split else None


def server_error(server: str) -> str | None:
    """Why `server` cannot be used as a server URL, or None. Only http(s) URLs with a host are used:
    urllib would otherwise open file: and other URLs, reading a local file as the server's response."""
    split = _split(server)
    if split is None:
        return SERVER_INVALID
    scheme, host = split
    if scheme not in ("http", "https") or not host:
        return SERVER_NOT_HTTP
    return None


def key_error(server: str, api_key: str | None) -> str | None:
    """Why `api_key` must not be sent to `server`, or None. The text never contains the key."""
    if not api_key:
        return None
    if (invalid := server_error(server)) is not None:
        return invalid
    if any(ch.isspace() or not ch.isprintable() for ch in api_key):
        return KEY_INVALID
    scheme, host = _split(server)
    if scheme != "https":
        if host not in LOCAL_HOSTS:
            return f"refusing to send the API key over plain http to {host}; use an https server URL"
    return None


def _refusal(server: str, api_key: str | None) -> str | None:
    """Why nothing may be sent: a malformed server URL or a key that must not go there."""
    return server_error(server) or key_error(server, api_key)


class ChallengeUnavailable(Exception):
    """The server could not issue a certification challenge."""


def fetch_challenge(server: str, timeout_s: float = 20) -> dict:
    """POST /v1/challenges; raises ChallengeUnavailable with a one-line message."""
    if (invalid := server_error(server)) is not None:
        raise ChallengeUnavailable(invalid)
    try:
        req = urllib.request.Request(
            f"{server.rstrip('/')}/v1/challenges",
            data=b"{}",
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode())
        if not isinstance(body, dict) or not isinstance(body.get("workload"), dict):
            raise ValueError("unexpected challenge response shape")
        for k in ("challenge_id", "nonce"):
            if not isinstance(body.get(k), str):
                raise ValueError(f"challenge missing {k}")
        w = body["workload"]
        offs = w.get("gemm_n_offsets")
        if (
            not isinstance(offs, list)
            or not offs
            or not all(type(o) is int for o in offs)  # type() rejects bools
            or type(w.get("order_seed")) is not int
        ):
            raise ValueError("challenge workload malformed")
        return body
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise ChallengeUnavailable("server has certification disabled") from e
        raise ChallengeUnavailable(f"challenge request failed (HTTP {e.code})") from e
    except Exception as e:  # noqa: BLE001
        msg = " ".join(f"{type(e).__name__}: {e}".split())
        raise ChallengeUnavailable(f"could not fetch challenge ({msg})") from e


def upload(result: dict, server: str, timeout_s: float = 20, api_key: str | None = None) -> UploadOutcome:
    if (refused := _refusal(server, api_key)) is not None:
        return UploadOutcome(False, None, None, None, refused)
    try:
        sent = for_upload(result)  # the header names what is sent, not the local file
        req = urllib.request.Request(
            f"{server.rstrip('/')}/v1/runs",
            data=canonical_dumps(sent).encode(),
            method="POST",
            headers=_headers(api_key, {"X-Run-Id": run_id(sent)}),
        )
        with _open(req, timeout_s) as resp:
            body = json.loads(resp.read().decode())
        if not isinstance(body, dict):
            raise ValueError("unexpected response shape")
        grade = body.get("grade")
        return UploadOutcome(
            True,
            body.get("url"),
            grade if isinstance(grade, dict) else None,
            body.get("delete_token"),
            None,
            body.get("n") if isinstance(body.get("n"), int) else None,
            body.get("reason") if isinstance(body.get("reason"), str) else None,
            body.get("certifiable") if isinstance(body.get("certifiable"), bool) else None,
            body.get("certify_note") if isinstance(body.get("certify_note"), str) else None,
            body.get("card_url") if isinstance(body.get("card_url"), str) else None,
        )
    except Exception as e:  # noqa: BLE001 - upload must never break the local run
        return _fail(e, api_key)


@dataclass(frozen=True)
class LotUploadOutcome:
    ok: bool
    url: str | None
    runs: list[dict]
    error: str | None
    needs_key: bool = False  # refused because the server wants an account key and none was sent


def upload_lot(
    summary: dict,
    results: list[dict],
    server: str,
    api_key: str | None = None,
    timeout_s: float = 120,
) -> LotUploadOutcome:
    """POST the whole lot in one request. Never raises."""
    if (refused := _refusal(server, api_key)) is not None:
        return LotUploadOutcome(False, None, [], refused)
    try:
        data = canonical_dumps(lot_request(summary, results)).encode()
        req = urllib.request.Request(
            f"{server.rstrip('/')}/v1/lots", data=data, method="POST", headers=_headers(api_key)
        )
        with _open(req, timeout_s) as resp:
            body = json.loads(resp.read().decode())
        if not isinstance(body, dict):
            raise ValueError("unexpected response shape")
        runs = body.get("runs")  # the server accepted the lot even if it said nothing usable about the runs
        runs = [r for r in runs if isinstance(r, dict)] if isinstance(runs, list) else []
        url = body.get("url")
        return LotUploadOutcome(True, url if isinstance(url, str) else None, runs, None)
    except Exception as e:  # noqa: BLE001 - upload must never break the local run
        if isinstance(e, urllib.error.HTTPError) and e.code == 401 and not api_key:
            # No key was sent, so none was rejected: the server takes lots only from accounts.
            return LotUploadOutcome(False, None, [], LOT_NEEDS_KEY, needs_key=True)
        return LotUploadOutcome(False, None, [], _error_text(e, api_key))
