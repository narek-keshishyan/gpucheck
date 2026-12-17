import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from gpucheck.resultjson import canonical_dumps, for_upload  # noqa: F401
from gpucheck.cli import main
from gpucheck.resultjson import canonical_dumps, run_id
from gpucheck.upload import UploadOutcome, upload, upload_lot

OK_BODY = {
    "run_id": "abc",
    "url": "https://x.test/r/abc",
    "grade": {"letter": "A"},
    "n": 12,
    "delete_token": "tok123",
}


@pytest.fixture
def server():
    state = {"status": 200, "body": json.dumps(OK_BODY).encode(), "requests": []}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            state["requests"].append(
                (self.path, dict(self.headers), self.rfile.read(n))
            )
            self.send_response(state["status"])
            self.send_header("Content-Type", "application/json")
            for k, v in state.get("headers", {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(state["body"])

        do_GET = do_POST  # a followed redirect shows up as a second recorded request

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    state["url"] = f"http://127.0.0.1:{srv.server_port}"
    yield state
    srv.shutdown()
    srv.server_close()


def _dead_url():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return f"http://127.0.0.1:{port}"


RESULT = {"schema_version": "1", "x": 1.5}


def test_upload_parses_certify_fields(server):
    server["body"] = json.dumps({**OK_BODY, "certifiable": False, "certify_note": "bad nonce"}).encode()
    o = upload(RESULT, server["url"])
    assert o.certifiable is False and o.certify_note == "bad nonce"
    server["body"] = json.dumps({**OK_BODY, "certifiable": "yes", "certify_note": 5}).encode()
    o = upload(RESULT, server["url"])
    assert o.certifiable is None and o.certify_note is None


def test_upload_happy_path(server):
    o = upload(RESULT, server["url"])
    assert o == UploadOutcome(True, OK_BODY["url"], OK_BODY["grade"], "tok123", None, 12)
    path, headers, body = server["requests"][0]
    assert path == "/v1/runs"
    assert body == canonical_dumps(RESULT).encode()
    assert headers["Content-Type"] == "application/json"
    assert headers["X-Run-Id"] == run_id(RESULT)


def test_upload_tolerates_missing_keys(server):
    server["body"] = b"{}"
    o = upload(RESULT, server["url"])
    assert o.ok and o.url is None and o.grade is None and o.delete_token is None


def test_upload_500(server):
    server["status"] = 500
    o = upload(RESULT, server["url"])
    assert not o.ok and o.error and "\n" not in o.error


def test_upload_connection_refused():
    o = upload(RESULT, _dead_url(), timeout_s=2)
    assert not o.ok and o.error and "\n" not in o.error


def test_upload_bad_json(server):
    server["body"] = b"<html>nope"
    o = upload(RESULT, server["url"])
    assert not o.ok and o.error


def _run(tmp_path, *extra):
    out = tmp_path / "r.json"
    rc = main(["--fake", "healthy", "--quick", "--json", str(out), *extra])
    return rc, out


def test_cli_yes_upload_prints_url_and_token(server, tmp_path, capsys):
    rc, out = _run(tmp_path, "--yes-upload", "--server", server["url"])
    assert rc == 0
    text = capsys.readouterr().out
    assert OK_BODY["url"] in text and "tok123" in text
    assert "save this token to delete the page later" in text
    # the saved file, less the field that stays local (the gpucheck version)
    assert server["requests"][0][2] == canonical_dumps(for_upload(json.loads(out.read_text()))).encode()


def test_cli_null_grade_prints_insufficient_reference(server, tmp_path, capsys):
    server["body"] = json.dumps({**OK_BODY, "grade": None}).encode()
    _run(tmp_path, "--yes-upload", "--server", server["url"])
    assert "insufficient reference (n=12)" in capsys.readouterr().out


def test_upload_failure_preserves_local_result(tmp_path, capsys):
    rc, out = _run(tmp_path, "--yes-upload", "--server", _dead_url())
    assert rc == 0 and out.exists()
    assert json.loads(out.read_text())["schema_version"] == "1"
    text = capsys.readouterr().out
    assert "upload failed" in text.lower()
    assert f"Upload it later with: gpucheck --upload-saved {out}" in text


def test_dry_run_sends_nothing(server, tmp_path, capsys):
    rc, out = _run(tmp_path, "--dry-run", "--yes-upload", "--server", server["url"])
    assert rc == 0
    assert server["requests"] == []
    printed = capsys.readouterr().out
    assert canonical_dumps(for_upload(json.loads(out.read_text()))) in printed


def test_non_tty_no_prompt_no_upload(server, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    rc, out = _run(tmp_path, "--server", server["url"])
    assert rc == 0 and server["requests"] == []
    assert capsys.readouterr().out.splitlines()[-1] == (
        f"Not uploaded. To upload this result, re-run with --yes-upload, "
        f"or upload the saved file later with: gpucheck --upload-saved {out}"
    )


def test_tty_prompt_yes_uploads(server, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda prompt="": (print(prompt, end=""), "y")[1])
    rc, _ = _run(tmp_path, "--server", server["url"])
    assert rc == 0 and len(server["requests"]) == 1
    assert f"Upload this result to {server['url']}? [y/N] " in capsys.readouterr().out


def test_tty_prompt_default_no(server, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    rc, _ = _run(tmp_path, "--server", server["url"])
    assert rc == 0 and server["requests"] == []


def test_offline_skips_upload_silently(server, tmp_path, capsys):
    rc, _ = _run(tmp_path, "--offline", "--yes-upload", "--server", server["url"])
    assert rc == 0 and server["requests"] == []
    out = capsys.readouterr().out.replace(str(tmp_path), "")
    assert "upload" not in out.lower()


# --- grade line formatting ---------------------------------------------------

from gpucheck.cli import format_grade  # noqa: E402

MODEL = "NVIDIA H100 80GB HBM3"


def test_format_graded_low_confidence():
    g = {"letter": "B", "ratio": 0.94123, "n": 12, "low_confidence": True}
    assert format_grade(UploadOutcome(True, None, g, None, None, 12), MODEL) == (
        "Grade B — 94.1% of the median clean reference run for NVIDIA H100 80GB HBM3 (n=12, low confidence)"
    )


def test_format_graded_confident():
    g = {"letter": "A", "ratio": 0.99, "n": 40, "low_confidence": False}
    assert format_grade(UploadOutcome(True, None, g, None, None, 40), MODEL) == (
        "Grade A — 99.0% of the median clean reference run for NVIDIA H100 80GB HBM3 (n=40)"
    )


@pytest.mark.parametrize(
    "reason",
    ["insufficient reference (n=3)", "measurements only", "no throughput measured", "unknown model"],
)
def test_format_null_grade_uses_reason_verbatim(reason):
    o = UploadOutcome(True, None, None, None, None, 3, reason)
    assert format_grade(o, MODEL) == f"Grade: {reason}"


def test_format_null_grade_without_reason_falls_back_to_n():
    assert format_grade(UploadOutcome(True, None, None, None, None, 4), MODEL) == (
        "Grade: insufficient reference (n=4)"
    )


def test_format_nothing_known():
    assert format_grade(UploadOutcome(True, None, None, None, None, None), MODEL) is None


def test_upload_parses_reason(server):
    server["body"] = json.dumps({**OK_BODY, "grade": None, "reason": "measurements only"}).encode()
    assert upload(RESULT, server["url"]).reason == "measurements only"


def test_cli_prints_formatted_grade(server, tmp_path, capsys):
    g = {"letter": "B", "ratio": 0.941, "n": 12, "low_confidence": True}
    server["body"] = json.dumps({**OK_BODY, "grade": g}).encode()
    _run(tmp_path, "--yes-upload", "--server", server["url"])
    assert "Grade B — 94.1% of the median clean reference run for NVIDIA H100 80GB HBM3 (n=12, low confidence)" in (
        capsys.readouterr().out
    )


# --- default server ----------------------------------------------------------


def test_default_server_is_production_and_used_without_flag(tmp_path, monkeypatch):
    from gpucheck import cli as cli_mod

    assert cli_mod.DEFAULT_SERVER == "https://gpucheck-api.fly.dev"
    seen = {}

    def fake_upload(result, server, timeout_s=20, api_key=None):
        seen["server"] = server
        return UploadOutcome(ok=True, url=None, grade=None, delete_token=None, error=None)

    monkeypatch.setattr(cli_mod, "upload", fake_upload)
    rc, _ = _run(tmp_path, "--yes-upload")
    assert rc == 0
    assert seen["server"] == cli_mod.DEFAULT_SERVER


# --- prompt interrupted -------------------------------------------------------


@pytest.mark.parametrize("exc", [EOFError, KeyboardInterrupt])
def test_prompt_eof_or_interrupt_means_no(server, tmp_path, capsys, monkeypatch, exc):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)

    def raise_(prompt=""):
        raise exc

    monkeypatch.setattr("builtins.input", raise_)
    rc, out = _run(tmp_path, "--server", server["url"])
    assert rc == 0 and server["requests"] == [] and out.exists()
    c = capsys.readouterr()
    assert "Traceback" not in c.out + c.err


def test_upload_sends_bearer_key_only_when_given(server):
    upload(RESULT, server["url"], api_key="gpk_secret")
    upload(RESULT, server["url"])
    with_key, without = (r[1] for r in server["requests"])
    assert with_key["Authorization"] == "Bearer gpk_secret" and "Authorization" not in without


def test_upload_401_names_the_key(server):
    server["status"] = 401
    out = upload(RESULT, server["url"], api_key="gpk_bad")
    assert out.ok is False and out.error == "API key was rejected by the server"


def test_upload_parses_card_url(server):
    server["body"] = json.dumps({**OK_BODY, "card_url": "https://x.test/g/abc"}).encode()
    assert upload(RESULT, server["url"]).card_url == "https://x.test/g/abc"


def test_single_account_upload_says_it_cannot_be_self_deleted(server, tmp_path, capsys):
    server["body"] = json.dumps({**OK_BODY, "delete_token": None}).encode()
    _run(tmp_path, "--yes-upload", "--server", server["url"], "--api-key", "gpk_secret")
    c = capsys.readouterr()
    assert "Account uploads cannot be self-deleted." in c.out and "Delete token" not in c.out
    assert "already uploaded" not in c.out
    assert "gpk_secret" not in c.out + c.err
    assert server["requests"][0][1]["Authorization"] == "Bearer gpk_secret"


def test_upload_refuses_redirects_and_does_not_forward_the_key(server):
    server["status"] = 302
    server["headers"] = {"Location": server["url"] + "/elsewhere"}
    out = upload(RESULT, server["url"], api_key="gpk_secret")
    assert out.ok is False
    assert out.error == "server redirected the upload (HTTP 302); check the --server URL"
    assert len(server["requests"]) == 1


def _raise_with_key(key):
    def boom(*a, **k):
        raise ValueError(f"Invalid header value b'Bearer {key}'")
    return boom


def test_upload_redacts_the_key_from_error_text(monkeypatch):
    monkeypatch.setattr("gpucheck.upload._open", _raise_with_key("gpk_secret"))
    out = upload(RESULT, "http://127.0.0.1:1", api_key="gpk_secret")
    assert out.ok is False and "gpk_secret" not in out.error and "[redacted]" in out.error


def test_upload_lot_redacts_the_key_from_error_text(monkeypatch):
    monkeypatch.setattr("gpucheck.upload._open", _raise_with_key("gpk_secret"))
    summary = {"lot_id": "x", "size": 1, "label": None, "cards": []}
    out = upload_lot(summary, [RESULT], "http://127.0.0.1:1", api_key="gpk_secret")
    assert out.ok is False and "gpk_secret" not in out.error and "[redacted]" in out.error


def test_cli_key_with_trailing_crlf_is_cleaned(server, tmp_path):
    _run(tmp_path, "--yes-upload", "--server", server["url"], "--api-key", "gpk_secret\r\n")
    assert server["requests"][0][1]["Authorization"] == "Bearer gpk_secret"


def test_cli_key_with_inner_whitespace_is_refused(server, tmp_path, capsys):
    rc, _ = _run(tmp_path, "--yes-upload", "--server", server["url"], "--api-key", "gpk se cret")
    c = capsys.readouterr()
    assert rc == 1 and "gpucheck: the API key contains invalid characters" in c.err
    assert "gpk se cret" not in c.out + c.err and server["requests"] == []


def test_anonymous_single_upload_without_token_says_it_was_already_uploaded(server, tmp_path, capsys):
    server["body"] = json.dumps({**OK_BODY, "delete_token": None}).encode()
    _run(tmp_path, "--yes-upload", "--server", server["url"])
    assert "The server returned no delete tokens: this was already uploaded." in capsys.readouterr().out


HTTP_ERROR = "refusing to send the API key over plain http to example.invalid; use an https server URL"
LOT = {"lot_id": "x", "size": 1, "label": None, "cards": []}


def _recording_opener(monkeypatch):
    calls = []

    def opener(req, timeout):
        calls.append(req.full_url)
        raise OSError("no network in tests")

    monkeypatch.setattr("gpucheck.upload._open", opener)
    return calls


def test_key_is_never_sent_over_plain_http(monkeypatch):
    calls = _recording_opener(monkeypatch)
    for out in (upload(RESULT, "http://example.invalid", api_key="gpk_secret"),
                upload_lot(LOT, [RESULT], "http://example.invalid/", api_key="gpk_secret")):
        assert out.ok is False and out.error == HTTP_ERROR
    assert calls == []


@pytest.mark.parametrize("url", ["http://localhost:1", "http://127.0.0.1:1", "http://[::1]:1",
                                 "https://example.invalid"])
def test_key_may_go_to_a_local_host_or_over_https(monkeypatch, url):
    calls = _recording_opener(monkeypatch)
    upload(RESULT, url, api_key="gpk_secret")
    upload_lot(LOT, [RESULT], url, api_key="gpk_secret")
    assert len(calls) == 2


def test_no_key_may_go_over_plain_http(monkeypatch):
    calls = _recording_opener(monkeypatch)
    upload(RESULT, "http://example.invalid")
    assert calls == ["http://example.invalid/v1/runs"]


@pytest.mark.parametrize("key", ["gpk se cret", "gpk_secret\n", "gpk\x00secret", "gpk\tsecret"])
def test_upload_refuses_a_malformed_key_without_echoing_it(monkeypatch, key):
    calls = _recording_opener(monkeypatch)
    for out in (upload(RESULT, "https://example.invalid", api_key=key),
                upload_lot(LOT, [RESULT], "https://example.invalid", api_key=key)):
        assert out.ok is False and out.error == "the API key contains invalid characters"
    assert calls == []


def test_single_run_refuses_a_key_over_plain_http(tmp_path, capsys, monkeypatch):
    calls = _recording_opener(monkeypatch)
    rc, out = _run(tmp_path, "--yes-upload", "--server", "http://example.invalid", "--api-key", "gpk_secret")
    c = capsys.readouterr()
    assert rc == 0 and calls == [] and out.exists()
    assert f"gpucheck: {HTTP_ERROR}" in c.err and f"gpucheck --upload-saved {out}" in c.out
    assert "gpk_secret" not in c.out + c.err


BAD_SERVER = "http://[::1"
BAD_SERVER_ERROR = "the --server URL is not valid"


@pytest.mark.parametrize("key", [None, "gpk_secret"])
def test_malformed_server_url_is_an_error_outcome(monkeypatch, key):
    calls = _recording_opener(monkeypatch)
    for out in (upload(RESULT, BAD_SERVER, api_key=key), upload_lot(LOT, [RESULT], BAD_SERVER, api_key=key)):
        assert out.ok is False and out.error == BAD_SERVER_ERROR
    assert calls == []


def _no_traceback_and_no_key(c):
    assert "Traceback" not in c.out + c.err and "gpk_secret" not in c.out + c.err


@pytest.mark.parametrize("key", [[], ["--api-key", "gpk_secret"]])
def test_single_run_with_a_malformed_server_url(tmp_path, capsys, monkeypatch, key):
    _recording_opener(monkeypatch)
    rc, out = _run(tmp_path, "--yes-upload", "--server", BAD_SERVER, *key)
    c = capsys.readouterr()
    assert rc == 0 and out.exists()
    _no_traceback_and_no_key(c)
    lines = [ln for ln in (c.out + c.err).splitlines() if BAD_SERVER_ERROR in ln]
    assert len(lines) == 1 and f"gpucheck --upload-saved {out}" in c.out


@pytest.mark.parametrize("key", [[], ["--api-key", "gpk_secret"]])
def test_lot_run_with_a_malformed_server_url(tmp_path, capsys, monkeypatch, key):
    _recording_opener(monkeypatch)
    d = tmp_path / "lot"
    rc = main(["--fake", "healthy,healthy", "--quick", "--lot-dir", str(d), "--yes-upload",
               "--server", BAD_SERVER, *key])
    c = capsys.readouterr()
    assert rc == 0 and (d / "lot.json").exists()
    _no_traceback_and_no_key(c)
    lines = [ln for ln in (c.out + c.err).splitlines() if BAD_SERVER_ERROR in ln]
    assert len(lines) == 1 and f"gpucheck --upload-saved {d}" in c.out


@pytest.mark.parametrize("key", [[], ["--api-key", "gpk_secret"]])
def test_upload_saved_with_a_malformed_server_url(tmp_path, capsys, monkeypatch, key):
    calls = _recording_opener(monkeypatch)
    d = tmp_path / "lot"
    main(["--fake", "healthy,healthy", "--offline", "--quick", "--lot-dir", str(d)])
    rc_single, single = _run(tmp_path, "--offline")
    capsys.readouterr()
    for path in (d, single):
        assert main(["--upload-saved", str(path), "--server", BAD_SERVER, *key]) == 1
        c = capsys.readouterr()
        _no_traceback_and_no_key(c)
        assert BAD_SERVER_ERROR in c.err and len(c.err.strip().splitlines()) == 1 and c.out == ""
    assert calls == []


NOT_HTTP = "the --server URL must start with http:// or https://"
NOT_HTTP_URLS = ["ftp://x", "file:///etc/passwd", "", "://"]


@pytest.mark.parametrize("key", [None, "gpk_secret"])
@pytest.mark.parametrize("url", NOT_HTTP_URLS)
def test_server_url_must_be_http_or_https(monkeypatch, url, key):
    def opened(*a, **k):
        pytest.fail("a request was opened")

    monkeypatch.setattr("gpucheck.upload._open", opened)
    monkeypatch.setattr("urllib.request.urlopen", opened)
    for out in (upload(RESULT, url, api_key=key), upload_lot(LOT, [RESULT], url, api_key=key)):
        assert out.ok is False and out.error == NOT_HTTP and "gpk_secret" not in out.error
