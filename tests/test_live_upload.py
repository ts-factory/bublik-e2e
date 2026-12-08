"""``live --transport upload``: a raw log appended to Bublik's live logs API."""

from __future__ import annotations

from datetime import datetime
import gzip
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import random
import re
import threading
from typing import Any, Iterator
import urllib.parse

import pytest
from typer.testing import CliRunner

from cli import app
from core.bundle import apply_mix, generate_bundle
from core.common import CliError
from core.constants import RUN_COMPLETE_FILE
from core.discovery import discover_fixtures
from core.live import live_spec
from core.live_files import LiveFiles, write_live_files
from core.live_upload import (
    HttpLiveApi,
    LiveNetworkError,
    encode_chunk,
    Misbehaviour,
    stream_raw_log,
    timeline,
)
from core.raw_log import read_records
from core.settings import DEFAULT_TIMEZONE

START = datetime(2026, 1, 2, 3, 4, 5, tzinfo=DEFAULT_TIMEZONE)
runner = CliRunner()
ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, LiveFiles]:
    """A basic run, published under ``<tmp>/pub/e2e``, and its live files."""
    root = tmp_path_factory.mktemp("live")
    fixture = discover_fixtures()["basic"]
    spec = live_spec(fixture, "nok-error", "fixture-default", START)
    bundle = root / "pub" / "e2e" / spec.id
    generate_bundle(fixture, spec, bundle, False)
    apply_mix(bundle, [], "nok-error", False)
    return bundle, write_live_files(bundle, root / ".live" / spec.id)


@pytest.fixture(scope="module")
def raw(run: tuple[Path, LiveFiles]) -> bytes:
    return run[1].raw_log.read_bytes()


@pytest.fixture(scope="module")
def steps(run: tuple[Path, LiveFiles]) -> dict[str, Any]:
    return run[1].read_steps()


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds


class FakeLive:
    """The pinned live API (contract section 1), in memory."""

    def __init__(
        self,
        *,
        clock: FakeClock | None = None,
        chunk_max: int = 1 << 20,
        cap: int | None = None,
        busy: tuple[int, ...] | range = (),
        # Appends whose answer is lost: stored, or (``unsent``) never arrived.
        lost: tuple[int, ...] | range = (),
        unsent: tuple[int, ...] | range = (),
        enabled: bool = True,
        encodings: tuple[str, ...] = ("gzip",),
        held: bytes = b"",
    ) -> None:
        self.clock = clock or FakeClock()
        self.chunk_max = chunk_max
        self.cap = cap
        self.busy = busy
        self.lost = lost
        self.unsent = unsent
        self.enabled = enabled
        self.encodings = list(encodings)
        self.data = bytearray(held)
        # (time, offset, body length, status)
        self.calls: list[tuple[float, int, int, int]] = []
        self.started: list[tuple[dict[str, Any], str | None]] = []
        self.aborted = False
        self.compressed = 0

    def capabilities(self) -> dict[str, Any]:
        if not self.enabled:
            return {"enabled": False}
        return {
            "enabled": True,
            "chunk_max": self.chunk_max,
            "interval": 3,
            "encodings": self.encodings,
        }

    def start(self, meta_data: dict[str, Any], project: str | None) -> dict[str, Any]:
        self.started.append((meta_data, project))
        return {"key": "k1", "offset": len(self.data), "run_path": "e2e/2026/01/02"}

    def append(
        self, key: str, offset: int, body: bytes, *, compress: bool = False
    ) -> tuple[int, dict[str, Any]]:
        """As :class:`HttpLiveApi` sends ``body`` and the server takes it."""
        wire, encoding = encode_chunk(body, compress)
        if len(self.calls) in self.unsent:
            self.calls.append((self.clock.t, offset, len(body), 0))
            raise LiveNetworkError("connection refused")
        index = len(self.calls)
        status, answer = self.receive(offset, wire, encoding)
        if index in self.lost:
            raise LiveNetworkError("timed out")
        return status, answer

    def receive(
        self, offset: int, wire: bytes, encoding: str | None
    ) -> tuple[int, dict[str, Any]]:
        """``PUT importruns/live/<key>/?offset=`` with ``wire`` as its body."""
        status, answer, size = self._receive(len(self.calls), offset, wire, encoding)
        self.calls.append((self.clock.t, offset, size, status))
        return status, answer

    def _receive(
        self, index: int, offset: int, wire: bytes, encoding: str | None
    ) -> tuple[int, dict[str, Any], int]:
        assert wire, "empty appends are never sent"
        # The view holds the body to chunk_max by its Content-Length first,
        # then the service holds the decompressed bytes to it.
        if len(wire) > self.chunk_max:
            return 413, {"message": "over the limit"}, len(wire)
        body = wire
        if encoding == "gzip":
            body = gzip.decompress(wire)
            if len(body) > self.chunk_max:
                return 413, {"message": "too big"}, len(body)
            self.compressed += 1
        if index in self.busy:
            return 503, {"message": "busy"}, len(body)
        if offset != len(self.data):
            return 409, {"offset": len(self.data)}, len(body)
        if self.cap is not None and len(self.data) + len(body) > self.cap:
            return 507, {"message": "over the run cap"}, len(body)
        self.data += body
        return 200, {"offset": len(self.data)}, len(body)

    def abort(self, key: str) -> None:
        self.aborted = True

    def stored(self) -> list[tuple[int, int]]:
        return [(at, at + n) for _, at, n, status in self.calls if status == 200]


def stream(server: FakeLive, raw: bytes, steps: dict[str, Any] | None, **kwargs):
    kwargs.setdefault("speed", 1.0)
    return stream_raw_log(
        server,
        raw,
        {"metas": []},
        project="bublik-e2e",
        steps=steps,
        sleep=server.clock.sleep,
        clock=server.clock,
        **kwargs,
    )


def record_ends(raw: bytes) -> set[int]:
    return {record.end for record in read_records(raw)}


def test_a_clean_upload_sends_the_log_as_it_is_written(
    raw: bytes, steps: dict[str, Any]
) -> None:
    server = FakeLive()
    result = stream(server, raw, steps)

    assert bytes(server.data) == raw
    assert result.finished and not result.aborted and result.stopped is None
    assert result.tests == len(steps["tests"]) and result.offset == len(raw)
    assert server.started == [({"metas": []}, "bublik-e2e")]
    # Paced on the log's own timeline: one append per cycle, every 3 s, and
    # every chunk ends at a record boundary.
    assert result.cycles > 3 and result.requests == len(server.calls)
    assert [t % 3 for t, *_ in server.calls] == [0] * len(server.calls)
    assert {end for _, end in server.stored()} <= record_ends(raw)
    assert result.resyncs == 0 and result.log == []


def test_speed_shortens_the_replay(raw: bytes, steps: dict[str, Any]) -> None:
    slow, fast = FakeLive(), FakeLive()
    stream(slow, raw, steps)
    stream(fast, raw, steps, speed=10)
    assert bytes(fast.data) == raw
    assert fast.clock.t < slow.clock.t


def test_chunks_stay_under_the_limit(raw: bytes, steps: dict[str, Any]) -> None:
    server = FakeLive(chunk_max=700)
    stream(server, raw, steps, chunk_max=10_000)
    assert bytes(server.data) == raw
    assert max(n for _, _, n, _ in server.calls) <= 700


def test_split_records_end_chunks_inside_a_record(
    raw: bytes, steps: dict[str, Any]
) -> None:
    server = FakeLive()
    result = stream(server, raw, steps, misbehave=Misbehaviour(split_records=True))
    assert bytes(server.data) == raw and result.finished
    ends = record_ends(raw)
    inside = [end for _, end in server.stored() if end not in ends]
    assert inside and server.stored()[-1][1] == len(raw)


def test_a_repeated_chunk_gets_409_and_the_upload_resyncs(
    raw: bytes, steps: dict[str, Any]
) -> None:
    server = FakeLive()
    result = stream(server, raw, steps, misbehave=Misbehaviour(repeat_every=2))
    assert bytes(server.data) == raw and result.finished
    assert result.resyncs > 0
    assert sum(1 for *_, status in server.calls if status == 409) == result.resyncs
    assert all("server is at" in line for line in result.log if "409" in line)


def test_skipped_cycles_send_nothing(raw: bytes, steps: dict[str, Any]) -> None:
    server = FakeLive()
    result = stream(server, raw, steps, misbehave=Misbehaviour(skip_every=2))
    assert bytes(server.data) == raw and result.finished
    # Cycle k runs at 3(k-1) s: the even cycles (3 s, 9 s, ...) send nothing.
    assert all(t % 6 == 0 for t, *_ in server.calls)
    # Every cycle skipped would never send a byte.
    with pytest.raises(CliError, match="--skip-every 1"):
        stream(FakeLive(), raw, steps, misbehave=Misbehaviour(skip_every=1))


def test_busy_answers_are_retried_next_cycle(raw: bytes, steps: dict[str, Any]) -> None:
    server = FakeLive(busy=(1, 2))
    result = stream(server, raw, steps)
    assert bytes(server.data) == raw and result.finished
    assert [line.split(" ")[0] for line in result.log] == ["503", "503"]
    assert server.calls[2][0] > server.calls[1][0] > server.calls[0][0]


def test_busy_for_too_long_stops_the_upload(raw: bytes, steps: dict[str, Any]) -> None:
    server = FakeLive(busy=range(1, 1000))
    result = stream(server, raw, steps)
    assert result.stopped == "HTTP 503 to 20 appends in a row"
    assert not result.finished and len(server.calls) == 21
    # A 503 now and then never adds up to a stop.
    server = FakeLive(busy=range(1, 1000, 2))
    result = stream(server, raw, steps, max_busy=2)
    assert result.finished and bytes(server.data) == raw


def test_appends_without_an_answer_are_retried(
    raw: bytes, steps: dict[str, Any]
) -> None:
    # Answer lost after the server stored the chunk: the retry gets 409.
    server = FakeLive(lost=(1,), unsent=(3, 4))
    result = stream(server, raw, steps)
    assert result.finished and bytes(server.data) == raw
    assert [status for *_, status in server.calls[:6]] == [200, 200, 409, 0, 0, 200]
    assert result.resyncs == 1 and "no answer at" in result.log[0]

    server = FakeLive(unsent=range(1, 1000))
    result = stream(server, raw, steps)
    assert result.stopped == "5 appends in a row got no answer"
    assert not result.finished and len(server.calls) == 6


def test_stop_after_leaves_the_run_unfinished_and_abort_says_so(
    raw: bytes, steps: dict[str, Any]
) -> None:
    first_end = min(test["end"] for test in steps["tests"])

    server = FakeLive()
    result = stream(server, raw, steps, stop_after=1)
    assert result.offset == len(server.data) == first_end
    assert result.tests == 1 and not result.finished and not server.aborted

    server = FakeLive()
    result = stream(server, raw, steps, stop_after=1, abort=True)
    assert result.offset == first_end and result.aborted and server.aborted

    server = FakeLive()
    result = stream(server, raw, steps, stop_after=0)
    assert bytes(server.data) == raw[:1] and result.tests == 0

    with pytest.raises(CliError, match="the log has"):
        stream(FakeLive(), raw, steps, stop_after=len(steps["tests"]) + 1)


def test_over_the_cap_the_upload_stops(raw: bytes, steps: dict[str, Any]) -> None:
    server = FakeLive(cap=len(raw) // 2)
    result = stream(server, raw, steps)
    assert result.stopped == "HTTP 507: over the run cap"
    assert not result.finished and not server.aborted
    assert result.offset == len(server.data) <= len(raw) // 2


def test_a_resumed_run_goes_on_from_the_server_offset(
    raw: bytes, steps: dict[str, Any]
) -> None:
    held = sorted(record_ends(raw))[5]
    server = FakeLive(held=raw[:held])
    result = stream(server, raw, steps)
    assert bytes(server.data) == raw and result.finished
    assert server.calls[0][1] >= held
    assert result.resumed_at == held and not result.sent_nothing


def test_a_run_held_in_full_sends_nothing(raw: bytes, steps: dict[str, Any]) -> None:
    server = FakeLive(held=raw)
    result = stream(server, raw, steps)
    assert result.requests == 0 and result.resumed_at == len(raw)
    assert result.sent_nothing


def test_a_server_holding_more_than_the_log_is_refused(
    raw: bytes, steps: dict[str, Any]
) -> None:
    with pytest.raises(CliError, match="not the log being replayed"):
        stream(FakeLive(held=raw + b"x"), raw, steps)


def test_gzip_chunks(raw: bytes, steps: dict[str, Any]) -> None:
    server = FakeLive()
    stream(server, raw, steps, compress=True)
    assert bytes(server.data) == raw and 0 < server.compressed <= len(server.calls)
    # Chunks at the limit still fit when gzip cannot shrink them.
    server = FakeLive(chunk_max=40)
    assert stream(server, raw, steps, compress=True, chunk_max=40).finished
    assert bytes(server.data) == raw


def test_the_fake_holds_chunks_to_the_limit_as_the_server_does() -> None:
    noise = random.Random(1).randbytes(100)
    # By Content-Length first: a gzip body over the limit, though its bytes fit.
    assert FakeLive(chunk_max=100).receive(0, gzip.compress(noise), "gzip")[0] == 413
    # Then by the bytes it decompresses to.
    assert FakeLive(chunk_max=50).receive(0, gzip.compress(b"x" * 51), "gzip")[0] == 413
    assert FakeLive(chunk_max=50).receive(0, gzip.compress(b"x" * 50), "gzip")[0] == 200
    # What the uploader sends never trips either.
    assert encode_chunk(noise, True) == (noise, None)
    packed, encoding = encode_chunk(b"x" * 100, True)
    assert encoding == "gzip" and gzip.decompress(packed) == b"x" * 100
    with pytest.raises(CliError, match="gzip"):
        stream(FakeLive(encodings=()), raw, steps, compress=True)


def test_the_feature_off_is_an_error(raw: bytes) -> None:
    with pytest.raises(CliError, match="live logs are off"):
        stream(FakeLive(enabled=False), raw, None)


def test_test_ends_read_from_the_log_match_the_steps(
    raw: bytes, steps: dict[str, Any]
) -> None:
    from_log = timeline(raw)
    from_steps = timeline(raw, steps)
    assert from_log.test_ends == from_steps.test_ends
    assert from_log.size == len(raw) and len(from_log.test_ends) == len(steps["tests"])
    # Without a steps file, --stop-after still counts tests.
    server = FakeLive()
    assert stream(server, raw, None, stop_after=2).offset == from_log.test_ends[1]


# --- over HTTP ----------------------------------------------------------------------


class Bublik(ThreadingHTTPServer):
    """Just enough of Bublik over HTTP for the live upload and its hand-over."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.live = FakeLive()
        self.requests: list[tuple[str, str, dict[str, str]]] = []
        self.uploads: list[bytes] = []
        self.sources: list[str] = []
        # Login sessions: the access and refresh cookies the server honours.
        self.sessions: set[str] = set()
        self.refreshes: set[str] = set()
        # Every Nth append, the access cookies expire.
        self.expire_every: int | None = None
        self.puts = 0
        # False: a Bublik without importruns/upload/ (the standalone live logs).
        self.has_upload = True
        # Where /moved/ redirects to.
        self.moved_to = ""

    def expire(self) -> None:
        self.sessions.clear()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


class Handler(BaseHTTPRequestHandler):
    server: Bublik

    def log_message(self, *args: Any) -> None:
        pass

    def _answer(self, status: int, body: Any, headers: dict[str, str] | None = None):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def _not_found(self) -> None:
        """Django's own 404: an HTML page."""
        page = (
            b"<!DOCTYPE html><html><head><title>Page not found at "
            + self.path.encode()
            + b"</title></head><body>"
            + b"<p>Using the URLconf defined in bublik.urls ...</p>" * 40
            + b"</body></html>"
        )
        self.send_response(404)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(page)))
        self.end_headers()
        self.wfile.write(page)

    def _body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def _cookie(self, name: str) -> str | None:
        morsel = SimpleCookie(self.headers.get("Cookie") or "").get(name)
        return morsel.value if morsel else None

    def _authorized(self) -> bool:
        return self.headers.get("Authorization") == "Bearer bpat_test" or (
            self._cookie("access_token") in self.server.sessions
        )

    def _new_session(self) -> None:
        n = len(self.server.requests)
        self.server.sessions.add(f"a{n}")
        self.server.refreshes.add(f"r{n}")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", "2")
        self.send_header("Set-Cookie", f"access_token=a{n}; Path=/")
        self.send_header("Set-Cookie", f"refresh_token=r{n}; Path=/")
        self.end_headers()
        self.wfile.write(b"{}")

    def _route(self, method: str) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path, query = parsed.path, urllib.parse.parse_qs(parsed.query)
        self.server.requests.append((method, self.path, dict(self.headers)))
        live = self.server.live
        if path == "/moved/":
            self.send_response(302)
            self.send_header("Location", self.server.moved_to)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        if path == "/api/v2/importruns/upload/" and not self.server.has_upload:
            return self._not_found()
        if method == "OPTIONS":
            return self._answer(200, {"name": "Importruns"})
        if method == "POST" and path == "/auth/login/":
            body = json.loads(self._body())
            if body == {"email": "a@b.c", "password": "pw"}:
                return self._new_session()
            return self._answer(401, {"message": "bad login"})
        if method == "POST" and path == "/auth/refresh/":
            refresh = self._cookie("refresh_token")
            if refresh not in self.server.refreshes:
                return self._answer(403, {"messages": ["Not a valid refresh token"]})
            self.server.refreshes.discard(refresh)
            return self._new_session()
        if path.startswith("/api/v2/session_import/"):
            return self._answer(200, [{"status": "SUCCESS", "run_id": 42}])
        if not self._authorized():
            # Bublik's answer to a request without a valid login cookie.
            return self._answer(403, {"messages": ["Not Authenticated"]})
        base = "/api/v2/importruns/live/"
        if path == base and method == "GET":
            return self._answer(200, live.capabilities())
        if path == base and method == "POST":
            body = json.loads(self._body())
            return self._answer(200, live.start(body["meta_data"], body["project"]))
        if path == base + "k1/" and method == "PUT":
            offset = int(query["offset"][0])
            encoding = self.headers.get("Content-Encoding")
            status, answer = live.receive(offset, self._body(), encoding)
            self.server.puts += 1
            if (
                self.server.expire_every
                and self.server.puts % self.server.expire_every == 0
            ):
                self.server.expire()
            return self._answer(status, answer)
        if path == base + "k1/abort/" and method == "POST":
            live.abort("k1")
            return self._answer(200, {})
        if path == "/api/v2/importruns/upload/" and method == "POST":
            self.server.uploads.append(self._body())
            return self._answer(200, {"job_id": 7, "job_tasks_data": [], "url": "x"})
        if path == "/api/v2/importruns/source/" and method == "GET":
            self.server.sources.append(query["url"][0])
            return self._answer(200, {"job_id": 8})
        return self._answer(404, {"message": "no route"})

    def do_GET(self) -> None:
        self._route("GET")

    def do_POST(self) -> None:
        self._route("POST")

    def do_PUT(self) -> None:
        self._route("PUT")

    def do_OPTIONS(self) -> None:
        self._route("OPTIONS")


@pytest.fixture
def bublik() -> Iterator[Bublik]:
    server = Bublik()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def test_http_api_with_a_token(bublik: Bublik) -> None:
    api = HttpLiveApi(bublik.url, token="bpat_test")
    assert api.capabilities()["enabled"] is True
    assert api.start({"metas": []}, None)["key"] == "k1"
    assert api.append("k1", 0, b"\x01ab") == (200, {"offset": 3})
    assert api.append("k1", 0, b"\x01ab") == (409, {"offset": 3})
    assert api.append("k1", 3, b"cd", compress=True) == (200, {"offset": 5})
    assert bytes(bublik.live.data) == b"\x01abcd"
    api.abort("k1")
    assert bublik.live.aborted
    assert api.upload_bundle(b"TAR-BYTES") == 7
    assert api.import_source("http://host/logs/e2e/run") == 8
    upload = bublik.uploads[0]
    assert b'name="file"; filename="bundle.tar"' in upload and b"TAR-BYTES" in upload
    assert b'name="project"' not in upload
    assert bublik.sources == ["http://host/logs/e2e/run"]
    put = next(r for r in bublik.requests if r[0] == "PUT")
    assert put[2]["Authorization"] == "Bearer bpat_test"


def test_http_api_logs_in_without_a_token(bublik: Bublik) -> None:
    api = HttpLiveApi(bublik.url, email="a@b.c", password="pw")
    assert api.start({"metas": []}, "p")["offset"] == 0
    # The access cookie expired: the session is refreshed, the request resent.
    bublik.expire()
    assert api.append("k1", 0, b"\x01ab") == (200, {"offset": 3})
    assert [path for _, path, _ in bublik.requests if path.startswith("/auth/")] == [
        "/auth/login/",
        "/auth/refresh/",
    ]
    # The refresh cookie is gone too: a new login.
    bublik.expire()
    bublik.refreshes.clear()
    assert api.append("k1", 3, b"cd") == (200, {"offset": 5})
    assert bublik.requests[-3][1] == "/auth/refresh/"
    assert bublik.requests[-2][1] == "/auth/login/"
    with pytest.raises(CliError, match="HTTP 401"):
        HttpLiveApi(bublik.url, email="a@b.c", password="wrong")
    with pytest.raises(CliError, match="a token or a login"):
        HttpLiveApi(bublik.url)


def test_a_login_that_expires_mid_run_is_renewed(
    bublik: Bublik, raw: bytes, steps: dict[str, Any]
) -> None:
    bublik.expire_every = 3
    api = HttpLiveApi(bublik.url, email="a@b.c", password="pw")
    result = stream_raw_log(
        api,
        raw,
        {"metas": []},
        steps=steps,
        speed=1000,
        interval=0.01,
        chunk_max=len(raw) // 10,
    )
    assert result.finished and bytes(bublik.live.data) == raw
    refreshes = sum(1 for _, path, _ in bublik.requests if path == "/auth/refresh/")
    # Expired after every third append; the last expiry is never noticed.
    assert refreshes == (bublik.puts - 1) // 3 > 0


def test_a_token_refused_is_not_renewed(bublik: Bublik) -> None:
    api = HttpLiveApi(bublik.url, token="bpat_wrong")
    with pytest.raises(CliError, match="HTTP 403"):
        api.capabilities()
    assert [path for _, path, _ in bublik.requests] == ["/api/v2/importruns/live/"]


def test_http_api_probes_for_the_upload_action(bublik: Bublik) -> None:
    api = HttpLiveApi(bublik.url, token="bpat_test")
    assert api.has_upload()
    bublik.has_upload = False
    assert not api.has_upload()
    # A page in place of JSON is told by its title, not dumped.
    with pytest.raises(CliError) as error:
        api.upload_bundle(b"TAR")
    assert str(error.value) == (
        f"HTTP 404 from {bublik.url}/api/v2/importruns/upload/: "
        "Page not found at /api/v2/importruns/upload/"
    )


def test_the_token_does_not_follow_a_redirect_to_another_host(
    bublik: Bublik,
) -> None:
    other = Bublik()
    thread = threading.Thread(target=other.serve_forever, daemon=True)
    thread.start()
    try:
        api = HttpLiveApi(bublik.url, token="bpat_test")
        bublik.moved_to = f"{bublik.url}/api/v2/importruns/live/"
        assert api._request("GET", "/moved/")[1]["enabled"] is True
        assert bublik.requests[-1][2]["Authorization"] == "Bearer bpat_test"

        bublik.moved_to = f"{other.url}/api/v2/importruns/live/"
        with pytest.raises(CliError, match="HTTP 403"):
            api._request("GET", "/moved/")
        assert "Authorization" not in other.requests[-1][2]
    finally:
        other.shutdown()
        other.server_close()


def test_http_api_raises_on_unknown_keys(bublik: Bublik) -> None:
    api = HttpLiveApi(bublik.url, token="bpat_test")
    with pytest.raises(CliError, match="HTTP 404"):
        api.append("nope", 0, b"x")


def live_cli(bublik: Bublik, *args: str) -> Any:
    return runner.invoke(
        app,
        [
            "live",
            "--transport",
            "upload",
            "--url",
            bublik.url,
            "--token",
            "bpat_test",
            "--speed",
            "1000",
            "--batch-interval",
            "0.01",
            *args,
        ],
    )


def test_cli_replays_a_raw_log_and_uploads_the_bundle(
    bublik: Bublik, run: tuple[Path, LiveFiles], raw: bytes
) -> None:
    _, files = run
    result = live_cli(
        bublik,
        "--raw-log",
        str(files.raw_log),
        "--then-import",
        "--final-path",
        "upload",
    )
    output = ANSI_RE.sub("", result.output)
    assert result.exit_code == 0, output
    assert bytes(bublik.live.data) == raw
    meta, project = bublik.live.started[0]
    assert meta == json.loads(files.meta_data.read_text()) and project is None
    assert files.bundle.read_bytes() in bublik.uploads[0]
    assert "upload import" in output and output.rstrip().endswith("/42")


def test_cli_source_hand_over_publishes_the_bundle(
    bublik: Bublik, run: tuple[Path, LiveFiles], tmp_path: Path
) -> None:
    import shutil

    bundle, files = run
    publish = tmp_path / "e2e"
    copy = publish / bundle.name
    shutil.copytree(bundle, copy)
    result = live_cli(
        bublik,
        "--raw-log", str(files.raw_log),
        "--then-import",
        "--bundle", str(copy),
        "--publish-dir", str(publish),
        "--split-records",
        "--repeat-every", "2",
        "--gzip",
    )  # fmt: skip
    assert result.exit_code == 0, ANSI_RE.sub("", result.output)
    assert bublik.sources == [f"{bublik.url}/logs/e2e/{bundle.name}"]
    assert (copy / RUN_COMPLETE_FILE).is_file()
    assert bytes(bublik.live.data) == files.raw_log.read_bytes()


def test_cli_resuming_a_run_held_in_full_hands_nothing_over(
    bublik: Bublik, run: tuple[Path, LiveFiles], raw: bytes
) -> None:
    _, files = run
    bublik.live.data += raw
    result = live_cli(
        bublik,
        "--raw-log",
        str(files.raw_log),
        "--then-import",
        "--final-path",
        "upload",
    )
    output = ANSI_RE.sub("", result.output).replace("\n", " ")
    assert result.exit_code == 1, output
    assert "nothing uploaded" in output and "✓" not in output
    assert "nothing to hand over" in output and bublik.uploads == []


def test_cli_upload_hand_over_needs_the_upload_action(
    bublik: Bublik, run: tuple[Path, LiveFiles]
) -> None:
    _, files = run
    bublik.has_upload = False
    result = live_cli(
        bublik,
        "--raw-log",
        str(files.raw_log),
        "--then-import",
        "--final-path",
        "upload",
    )
    output = ANSI_RE.sub("", result.output).replace("\n", " ")
    assert result.exit_code == 1
    assert "has no importruns/upload/" in output and "--final-path source" in output
    # Found before the replay, not after it.
    assert bublik.live.started == [] and not bublik.live.calls


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("no bundle", "--then-import needs the finished run"),
        ("a tar for source", "imports a published bundle directory"),
        ("outside the publish dir", "is not under the publish dir"),
        ("missing", "does not exist"),
    ],
)
def test_cli_checks_the_hand_over_before_the_replay(
    bublik: Bublik,
    run: tuple[Path, LiveFiles],
    tmp_path: Path,
    case: str,
    message: str,
) -> None:
    import shutil

    bundle, files = run
    lone = tmp_path / "lone"
    lone.mkdir()
    for path in (files.raw_log, files.meta_data, files.steps):
        shutil.copy(path, lone / path.name)
    publish = tmp_path / "e2e"
    publish.mkdir()
    args = {
        "no bundle": ["--raw-log", str(lone / files.raw_log.name), "--final-path", "upload"],
        "a tar for source": ["--raw-log", str(files.raw_log), "--publish-dir", str(publish)],
        "outside the publish dir": [
            "--raw-log", str(files.raw_log), "--bundle", str(bundle),
            "--publish-dir", str(publish),
        ],
        "missing": [
            "--raw-log", str(files.raw_log), "--bundle", str(tmp_path / "nope.tar"),
            "--final-path", "upload",
        ],
    }[case]  # fmt: skip
    result = live_cli(bublik, *args, "--then-import")
    assert result.exit_code == 1
    assert message in ANSI_RE.sub("", result.output).replace("\n", " ")
    assert bublik.requests == []


def test_cli_project_must_match_the_bundle_for_the_hand_over(
    bublik: Bublik, run: tuple[Path, LiveFiles], raw: bytes
) -> None:
    _, files = run
    meta_project = next(
        meta["value"]
        for meta in json.loads(files.meta_data.read_text())["metas"]
        if meta["name"] == "PROJECT"
    )
    hand_over = ("--then-import", "--final-path", "upload")
    result = live_cli(
        bublik, "--raw-log", str(files.raw_log), "--project", "elsewhere", *hand_over
    )
    output = ANSI_RE.sub("", result.output).replace("\n", " ")
    assert result.exit_code == 1
    assert f"the bundle's PROJECT meta ({meta_project})" in output
    assert bublik.requests == []

    result = live_cli(
        bublik, "--raw-log", str(files.raw_log), "--project", meta_project, *hand_over
    )
    assert result.exit_code == 0, ANSI_RE.sub("", result.output)
    assert bublik.live.started[0][1] == meta_project
    assert bytes(bublik.live.data) == raw


def test_cli_stop_after_and_abort(
    bublik: Bublik, run: tuple[Path, LiveFiles], steps: dict[str, Any]
) -> None:
    _, files = run
    result = live_cli(
        bublik, "--raw-log", str(files.raw_log), "--stop-after", "2", "--abort"
    )
    output = ANSI_RE.sub("", result.output)
    assert result.exit_code == 0, output
    assert bublik.live.aborted and "aborted" in output
    assert len(bublik.live.data) == sorted(t["end"] for t in steps["tests"])[1]
    assert output.rstrip().endswith("e2e/2026/01/02")


def test_cli_dry_run_writes_the_live_files(tmp_path: Path) -> None:
    out = tmp_path / "live"
    result = runner.invoke(
        app,
        ["live", "basic", "--transport", "upload", "--dry-run", "--output", str(out)],
    )
    assert result.exit_code == 0, ANSI_RE.sub("", result.output)
    names = {"log.raw", "steps.json", "meta_data.json", "bundle.tar"}
    assert {path.name for path in out.iterdir()} == names
    assert result.output.split() == [str(out / name) for name in (
        "log.raw", "steps.json", "meta_data.json", "bundle.tar"
    )]  # fmt: skip


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["basic", "--split-records"], "--split-records only apply to --transport upload"),
        (["basic", "--final-path", "upload"], "only apply to --transport upload"),
        ([], "give a FIXTURE"),
        (["basic", "--transport", "carrier-pigeon"], "--transport must be"),
        (["basic", "--transport", "upload", "--abort"], "needs --stop-after"),
        (["basic", "--transport", "upload", "--dry-run"], "needs --output DIR"),
        (["basic", "--transport", "upload", "--drop-rate", "5"], "listener"),
        (["basic", "--transport", "upload", "--skip-every", "1"], "would skip every cycle"),
        (["basic", "--transport", "upload", "--skip-every", "-1"], "cannot be negative"),
        (["basic", "--transport", "upload", "--steps", "s.json"], "only applies to --raw-log"),
        (["--transport", "upload"], "give a FIXTURE to generate, or --raw-log"),
        (["--transport", "upload", "--raw-log", "nope.raw"], "is not a file"),
        (
            ["basic", "--transport", "upload", "--then-import", "--stop-after", "1"],
            "needs a finished run",
        ),
        (
            ["basic", "--transport", "upload", "--then-import"],
            "--final-path source imports the bundle from the publish dir",
        ),
    ],
)  # fmt: skip
def test_cli_rejects_conflicting_options(
    args: list[str], message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("BUBLIK_E2E_PUBLISH_DIR", raising=False)
    result = runner.invoke(app, ["live", *args])
    assert result.exit_code == 1
    assert message in ANSI_RE.sub("", result.output).replace("\n", " ")
