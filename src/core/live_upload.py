"""Upload a TE raw log to Bublik as appended bytes, as an engine host would.

Bublik's live logs (``/api/v2/importruns/live/``) take a run in progress as
the bytes of its raw log: the uploader starts the run with its metas, then
every few seconds sends what the Logger wrote since, at the offset the server
holds. This module is that uploader for a raw log on disk, paced on the
log's own timestamps, with ways to misbehave the way a real one can:

* a chunk that ends inside a record (the uploader read the file while the
  Logger was writing it);
* a chunk sent twice (a retry after a lost answer), which the server refuses
  with 409 and the right offset;
* cycles skipped (the uploader was busy or offline), so the next chunk is
  larger.

The API, pinned in the live logs contract:

* ``GET  importruns/live/``                capabilities
* ``POST importruns/live/``                start: ``{meta_data, project}``
* ``PUT  importruns/live/<key>/?offset=N`` append: 200/409 ``{offset}``,
  413/507 stop, 503 retry next cycle, 404 unknown key or feature off
* ``POST importruns/live/<key>/abort/``    the run will not go on
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime
import gzip
import http.cookiejar
import json
from pathlib import Path
import re
import shutil
import tempfile
import time as time_module
from typing import Any, Callable, Protocol
import urllib.error
import urllib.parse
import urllib.request
import uuid

from rich.live import Live
from rich.text import Text

from core.bundle import get_meta_value
from core.common import CliError, console, read_json
from core.constants import RUN_COMPLETE_FILE
from core.live import (
    _generate,
    _setup_project,
    live_spec,
    parse_stop_after,
    resolve_fixture,
    wait_for_import,
)
from core.live_files import (
    BUNDLE_TAR_FILE,
    live_files_in,
    write_bundle_tar,
    write_live_files,
)
from core.planning import validate_conclusion
from core.raw_log import read_records
from core.settings import DEFAULT_TIMEZONE, Settings

LIVE_PATH = "/api/v2/importruns/live/"
UPLOAD_PATH = "/api/v2/importruns/upload/"
SOURCE_PATH = "/api/v2/importruns/source/"
# Below the server's chunk cap by default: a raw log is appended in pieces
# no TE uploader would exceed between two cycles.
DEFAULT_CHUNK = 4 * 1024 * 1024
# Appends in a row answered 503 before the upload gives up: a minute at the
# default interval, past any burst of imports the server can be busy with.
MAX_BUSY = 20
# Appends in a row lost to the network (no answer, a timeout) before the
# upload gives up; each is retried the next cycle at the same offset.
MAX_LOST = 5


class LiveApiError(CliError):
    def __init__(self, status: int, body: Any, url: str) -> None:
        self.status = status
        self.body = body
        message = body
        if isinstance(body, dict):
            # Bublik's errors are ``{messages: [...]}``; the live API's ``{message}``.
            message = body.get("message") or body.get("messages")
        if isinstance(message, list):
            message = "; ".join(str(part) for part in message)
        super().__init__(f"HTTP {status} from {url}: {message or ''}".rstrip(": "))


class LiveNetworkError(CliError):
    """A request that got no answer: refused, reset, timed out."""


class LiveApi(Protocol):
    def capabilities(self) -> dict[str, Any]: ...

    def start(self, meta_data: dict[str, Any], project: str | None) -> dict[str, Any]:
        """``{key, offset, run_path}``."""

    def append(
        self, key: str, offset: int, body: bytes, *, compress: bool = False
    ) -> tuple[int, dict[str, Any]]:
        """The status and JSON answer; never raises for 409/413/503/507.

        Raises :class:`LiveNetworkError` when the request got no answer.
        """

    def abort(self, key: str) -> None: ...


# --- HTTP ---------------------------------------------------------------------


def _decode(raw: bytes) -> Any:
    if not raw.strip():
        return {}
    try:
        return json.loads(raw)
    except ValueError:
        return {"message": _summary(raw)}


def _summary(raw: bytes, limit: int = 120) -> str:
    """A non-JSON answer in a few words: an HTML page's title, else its text."""
    text = raw.decode("utf-8", "replace")
    title = re.search(r"<title[^>]*>(.*?)</title>", text, re.IGNORECASE | re.DOTALL)
    if title:
        text = title.group(1)
    else:
        text = re.sub(r"<[^>]*>", " ", text)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


class _KeepTokenAtHome(urllib.request.HTTPRedirectHandler):
    """Follow redirects, but not with the token to another host (or to http)."""

    def redirect_request(
        self, req: urllib.request.Request, fp: Any, code: int, msg: str,
        headers: Any, newurl: str,
    ) -> urllib.request.Request | None:  # fmt: skip
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        old, target = urllib.parse.urlsplit(req.full_url), urllib.parse.urlsplit(newurl)
        if new is not None and (
            target.netloc != old.netloc
            or (old.scheme == "https" and target.scheme != "https")
        ):
            new.remove_header("Authorization")
        return new


class HttpLiveApi:
    """The live API over HTTP, with a personal access token or a login cookie.

    A login's access cookie lasts an hour (Bublik's ``ACCESS_TOKEN_LIFETIME``)
    while a replay can take longer: a request refused for want of it renews
    the session (``auth/refresh/``, else a new login) and is sent once more.
    """

    def __init__(
        self,
        base_url: str,
        *,
        token: str | None = None,
        email: str | None = None,
        password: str | None = None,
        timeout: float = 60,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self.opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()),
            _KeepTokenAtHome(),
        )
        self.credentials: tuple[str, str] | None = None
        if token is None:
            if email is None or password is None:
                raise CliError("the live upload API needs a token or a login")
            self.credentials = (email, password)
            self._login()

    def _login(self) -> None:
        assert self.credentials is not None
        email, password = self.credentials
        self._request(
            "POST",
            "/auth/login/",
            json.dumps({"email": email, "password": password}).encode(),
            {"Content-Type": "application/json"},
            renew=False,
        )

    def _renew(self) -> None:
        """A fresh access cookie: refreshed by the refresh cookie, else logged in."""
        try:
            self._request("POST", "/auth/refresh/", b"", renew=False)
        except LiveApiError:
            self._login()

    def _request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        *,
        ok: tuple[int, ...] = (200,),
        renew: bool = True,
    ) -> tuple[int, Any]:
        url = path if path.startswith("http") else f"{self.base_url}{path}"
        status, raw = self._send(method, url, body, headers)
        # An expired access cookie is a 401 when sent, a 403 ("Not
        # Authenticated") once the cookie jar has dropped it.
        if status in (401, 403) and renew and self.credentials is not None:
            self._renew()
            status, raw = self._send(method, url, body, headers)
        answer = _decode(raw)
        if status not in ok:
            raise LiveApiError(status, answer, url)
        return status, answer

    def _send(
        self,
        method: str,
        url: str,
        body: bytes | None,
        headers: dict[str, str] | None,
    ) -> tuple[int, bytes]:
        request = urllib.request.Request(url, data=body, method=method)
        for name, value in (headers or {}).items():
            request.add_header(name, value)
        if self.token:
            request.add_header("Authorization", f"Bearer {self.token}")
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as error:
            return error.code, error.read()
        except (urllib.error.URLError, OSError) as error:
            raise LiveNetworkError(f"{method} {url} failed: {error}") from error

    def capabilities(self) -> dict[str, Any]:
        return self._request("GET", LIVE_PATH)[1]

    def start(self, meta_data: dict[str, Any], project: str | None) -> dict[str, Any]:
        body = json.dumps({"meta_data": meta_data, "project": project}).encode()
        return self._request(
            "POST", LIVE_PATH, body, {"Content-Type": "application/json"}
        )[1]

    def append(
        self, key: str, offset: int, body: bytes, *, compress: bool = False
    ) -> tuple[int, dict[str, Any]]:
        body, encoding = encode_chunk(body, compress)
        headers = {"Content-Type": "application/octet-stream"}
        if encoding:
            headers["Content-Encoding"] = encoding
        path = f"{LIVE_PATH}{urllib.parse.quote(key)}/?offset={offset}"
        return self._request("PUT", path, body, headers, ok=(200, 409, 413, 503, 507))

    def abort(self, key: str) -> None:
        self._request("POST", f"{LIVE_PATH}{urllib.parse.quote(key)}/abort/", b"")

    def import_source(self, url: str) -> int:
        """Schedule a source import of ``url``; the job id."""
        query = urllib.parse.urlencode({"url": url})
        return _job_id(self._request("GET", f"{SOURCE_PATH}?{query}")[1])

    def has_upload(self) -> bool:
        """Whether this Bublik takes bundles at ``importruns/upload/``.

        Asked with ``OPTIONS``, which DRF answers without authentication; a
        Bublik without the action has no such URL and answers 404.
        """
        status, _ = self._send("OPTIONS", f"{self.base_url}{UPLOAD_PATH}", None, None)
        return status not in (404, 405)

    def upload_bundle(self, tar_bytes: bytes, *, project_id: int | None = None) -> int:
        """``POST importruns/upload/`` with a bundle tar; the import job id.

        Without ``project_id`` Bublik takes the project from the PROJECT meta.
        """
        boundary = uuid.uuid4().hex
        parts = []
        if project_id is not None:
            parts.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="project"'
                f"\r\n\r\n{project_id}\r\n".encode()
            )
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
            f'filename="bundle.tar"\r\nContent-Type: application/x-tar\r\n\r\n'.encode()
            + tar_bytes
            + b"\r\n"
        )
        parts.append(f"--{boundary}--\r\n".encode())
        headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
        return _job_id(self._request("POST", UPLOAD_PATH, b"".join(parts), headers)[1])


def encode_chunk(body: bytes, compress: bool) -> tuple[bytes, str | None]:
    """The bytes an append sends for ``body``, and their ``Content-Encoding``.

    The server holds a chunk to ``chunk_max`` by its Content-Length before it
    decompresses it, so a chunk gzip would grow (a short one, or bytes that do
    not compress) goes up as it is.
    """
    if compress:
        packed = gzip.compress(body, mtime=0)
        if len(packed) < len(body):
            return packed, "gzip"
    return body, None


def _job_id(answer: Any) -> int:
    job_id = answer.get("job_id") if isinstance(answer, dict) else None
    if not isinstance(job_id, int):
        raise CliError(f"the import was not scheduled: {answer!r}")
    return job_id


# --- the raw log's timeline -----------------------------------------------------


@dataclass(frozen=True)
class Timeline:
    """Where records end in a raw log, and when the Logger wrote them."""

    ends: list[int]
    # Microseconds since the first record, never decreasing: agents' messages
    # can carry an earlier time than the record before them.
    times: list[int]
    # End offset of each leaf test, in the order the tests end.
    test_ends: list[int]
    size: int

    def end_before(self, elapsed_us: float) -> int:
        """Offset just after the last record written by ``elapsed_us``."""
        lo, hi = 0, len(self.times)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.times[mid] <= elapsed_us:
                lo = mid + 1
            else:
                hi = mid
        return self.ends[lo - 1] if lo else 1

    def next_end(self, offset: int) -> int | None:
        """End of the record after the one ending at ``offset``."""
        lo, hi = 0, len(self.ends)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.ends[mid] <= offset:
                lo = mid + 1
            else:
                hi = mid
        return self.ends[lo] if lo < len(self.ends) else None


def timeline(data: bytes, steps: dict[str, Any] | None = None) -> Timeline:
    """The timeline of ``data``; test ends from ``steps``, or read from the log."""
    ends: list[int] = []
    times: list[int] = []
    test_ends: list[int] = []
    node_types: dict[int, str] = {}
    first = None
    latest = 0
    for record in read_records(data):
        if first is None:
            first = record.ts_us
        latest = max(latest, record.ts_us - first)
        ends.append(record.end)
        times.append(latest)
        if steps is None and record.text(0) == "Tester" and record.text(1) == "Control":
            message = record.mi() or {}
            msg = message.get("msg") or {}
            if message.get("type") == "test_start":
                node_types[msg.get("id")] = msg.get("node_type")
            elif message.get("type") == "test_end" and node_types.get(
                msg.get("id")
            ) == ("test"):
                test_ends.append(record.end)
    if steps is not None:
        test_ends = sorted(test["end"] for test in steps["tests"])
    if not ends:
        raise CliError("the raw log holds no complete record")
    return Timeline(ends=ends, times=times, test_ends=test_ends, size=ends[-1])


# --- uploading ------------------------------------------------------------------


@dataclass
class Misbehaviour:
    """Ways the uploader departs from a clean stream."""

    #: End every chunk inside the next record, half way through it.
    split_records: bool = False
    #: Every Nth cycle, first send the previous chunk again, at its old offset.
    repeat_every: int = 0
    #: Every Nth cycle, send nothing.
    skip_every: int = 0


@dataclass
class UploadResult:
    key: str
    run_path: str
    offset: int
    finished: bool
    tests: int
    stopped: str | None = None
    aborted: bool = False
    cycles: int = 0
    requests: int = 0
    resyncs: int = 0
    #: The offset the server held when the run started (non-zero: resumed).
    resumed_at: int = 0
    log: list[str] = field(default_factory=list)

    @property
    def sent_nothing(self) -> bool:
        """The server held all of it already: nothing of this log went up."""
        return self.resumed_at > 0 and self.offset == self.resumed_at


def stream_raw_log(
    api: LiveApi,
    data: bytes,
    meta_data: dict[str, Any],
    *,
    project: str | None = None,
    steps: dict[str, Any] | None = None,
    speed: float = 1.0,
    interval: float | None = None,
    stop_after: int | None = None,
    chunk_max: int | None = None,
    compress: bool = False,
    misbehave: Misbehaviour | None = None,
    abort: bool = False,
    sleep: Callable[[float], None] = time_module.sleep,
    clock: Callable[[], float] = time_module.monotonic,
    on_progress: Callable[[int, int, int], None] | None = None,
    line: Timeline | None = None,
    max_busy: int = MAX_BUSY,
    max_lost: int = MAX_LOST,
) -> UploadResult:
    """Upload ``data`` on its own timeline divided by ``speed``.

    Every ``interval`` seconds (the server's suggestion by default) the bytes
    the Logger has written by then go up, in chunks of at most ``chunk_max``.
    With ``stop_after`` the upload ends after that many tests have ended,
    leaving the run in progress (and, with ``abort``, says so to the server).
    ``line`` saves reading the log again when the caller already has it.
    A 503 or an append that got no answer is retried the next cycle (a lost
    answer then gets 409 and the server's offset); after ``max_busy`` 503s or
    ``max_lost`` lost appends in a row the upload stops.
    """
    if speed <= 0:
        raise CliError(f"--speed must be positive, got {speed}")
    misbehave = misbehave or Misbehaviour()
    if misbehave.skip_every == 1:
        raise CliError("--skip-every 1 would skip every cycle: use 0 or 2 and up")
    caps = api.capabilities()
    if not caps.get("enabled"):
        raise CliError("live logs are off on this instance (importruns/live/)")
    if interval is None:
        interval = float(caps.get("interval") or 3)
    if interval <= 0:
        raise CliError(f"--batch-interval must be positive, got {interval}")
    server_max = int(caps.get("chunk_max") or 0)
    limit = chunk_max or DEFAULT_CHUNK
    if server_max:
        limit = min(limit, server_max)
    if compress and "gzip" not in (caps.get("encodings") or []):
        raise CliError("the instance does not take gzip-compressed chunks")

    line = line or timeline(data, steps)
    goal = line.size
    if stop_after is not None:
        if stop_after > len(line.test_ends):
            raise CliError(
                f"--stop-after {stop_after}: the log has {len(line.test_ends)} tests"
            )
        goal = line.test_ends[stop_after - 1] if stop_after else 1
        goal = min(goal, line.size)

    started = api.start(meta_data, project)
    key = str(started["key"])
    offset = int(started.get("offset") or 0)
    if offset > line.size:
        # Not this log: another one with the same key metas, longer than it.
        raise CliError(
            f"the server already holds {offset} bytes of this run, more than the "
            f"{line.size} of the raw log: it is not the log being replayed"
        )
    result = UploadResult(
        key=key, run_path=str(started.get("run_path", "")), offset=offset,
        finished=False, tests=0, resumed_at=offset,
    )  # fmt: skip

    def tests_done() -> int:
        return sum(1 for end in line.test_ends if end <= result.offset)

    in_a_row = {"busy": 0, "lost": 0}

    def send(at: int, upto: int) -> str | None:
        """Send ``data[at:upto]``; None when the server holds it, else why not."""
        while at < upto:
            piece = data[at : min(upto, at + limit)]
            result.requests += 1
            try:
                status, answer = api.append(key, at, piece, compress=compress)
            except LiveNetworkError as error:
                in_a_row["lost"] += 1
                if in_a_row["lost"] >= max_lost:
                    result.stopped = f"{max_lost} appends in a row got no answer"
                    result.log.append(str(error))
                    return "stop"
                result.log.append(f"no answer at {at} ({error}): next cycle")
                return "busy"
            in_a_row["lost"] = 0
            in_a_row["busy"] = in_a_row["busy"] + 1 if status == 503 else 0
            if status == 200:
                at = int(answer["offset"])
                result.offset = at
            elif status == 409:
                # Not where the server is: carry on from its offset.
                result.resyncs += 1
                result.offset = int(answer["offset"])
                result.log.append(f"409 at {at}: server is at {result.offset}")
                return "resync"
            elif status == 503:
                if in_a_row["busy"] >= max_busy:
                    result.stopped = f"HTTP 503 to {max_busy} appends in a row"
                    return "stop"
                result.log.append(f"503 at {at}: busy, next cycle")
                return "busy"
            else:  # 413, 507: live uploads stop for this run
                message = answer.get("message", "") if isinstance(answer, dict) else ""
                result.stopped = f"HTTP {status}: {message}".strip()
                return "stop"
        return None

    wall_start = clock()
    previous: tuple[int, int] | None = None
    while True:
        result.cycles += 1
        cycle = result.cycles
        elapsed_us = (clock() - wall_start) * speed * 1_000_000
        written = min(line.end_before(elapsed_us), goal)
        upto = written
        if misbehave.split_records and written < goal:
            following = line.next_end(written)
            if following is not None:
                upto = min(goal, written + max(1, (following - written) // 2))

        skip = misbehave.skip_every and cycle % misbehave.skip_every == 0
        if not skip:
            if (
                misbehave.repeat_every
                and cycle % misbehave.repeat_every == 0
                and previous
            ):
                result.log.append(
                    f"cycle {cycle}: repeating {previous[0]}..{previous[1]}"
                )
                if send(*previous) == "stop":
                    break
            if result.offset < upto:
                at = result.offset
                outcome = send(at, upto)
                previous = (at, result.offset) if result.offset > at else previous
                if outcome == "resync" and result.offset < upto:
                    outcome = send(result.offset, upto)
                if outcome == "stop":
                    break
            elif result.offset > upto:
                # The server holds more than this run has written (a resumed
                # run): nothing to send until the log catches up.
                pass
        if on_progress is not None:
            on_progress(tests_done(), len(line.test_ends), result.offset)
        if result.offset >= goal:
            break
        sleep(interval)

    result.tests = tests_done()
    result.finished = (
        result.stopped is None and stop_after is None and result.offset >= line.size
    )
    if abort and not result.finished:
        api.abort(key)
        result.aborted = True
    return result


# --- the live command over the upload API ------------------------------------------


@dataclass(frozen=True)
class LiveInput:
    """What one upload replays: the raw log, its metas and how the run ends."""

    label: str
    raw_log: bytes
    meta_data: dict[str, Any]
    steps: dict[str, Any] | None
    # The finished run: a bundle tar (or a bundle dir to pack) for the upload
    # path, a bundle dir under the publish dir for the source path.
    bundle: Path | None


def _input_from_files(args: argparse.Namespace) -> LiveInput:
    """``--raw-log`` and its companions; siblings named as ``generate`` names them."""
    raw_log: Path = args.raw_log
    if not raw_log.is_file():
        raise CliError(f"--raw-log {raw_log} is not a file")
    siblings = live_files_in(raw_log.parent)
    meta_path = args.meta_data or siblings.meta_data
    if not meta_path.is_file():
        raise CliError(
            f"--raw-log needs the run's metas: pass --meta-data (no {meta_path})"
        )
    steps_path = args.steps or (siblings.steps if siblings.steps.is_file() else None)
    bundle = args.bundle or (siblings.bundle if siblings.bundle.is_file() else None)
    return LiveInput(
        label=raw_log.parent.name or raw_log.name,
        raw_log=raw_log.read_bytes(),
        meta_data=read_json(meta_path),
        steps=read_json(steps_path) if steps_path is not None else None,
        bundle=bundle,
    )


def _validate_upload_options(args: argparse.Namespace, settings: Settings) -> None:
    if args.speed <= 0:
        raise CliError(f"--speed must be positive, got {args.speed}")
    if args.batch_interval is not None and args.batch_interval <= 0:
        raise CliError(f"--batch-interval must be positive, got {args.batch_interval}")
    for name in ("repeat_every", "skip_every"):
        if getattr(args, name) < 0:
            flag = "--" + name.replace("_", "-")
            raise CliError(f"{flag} cannot be negative")
    if args.skip_every == 1:
        raise CliError("--skip-every 1 would skip every cycle: use 0 or 2 and up")
    if args.chunk_size is not None and args.chunk_size <= 0:
        raise CliError(f"--chunk-size must be positive, got {args.chunk_size}")
    if args.drop_rate:
        raise CliError(
            "--drop-rate is for --transport listener; a raw log has no events to drop"
        )
    if args.raw_log is None:
        for name in ("meta_data", "steps", "bundle"):
            if getattr(args, name) is not None:
                raise CliError(f"--{name.replace('_', '-')} only applies to --raw-log")
    if args.abort and args.stop_after is None:
        raise CliError("--abort says the run will not go on: it needs --stop-after")
    if args.then_import and args.stop_after is not None:
        raise CliError("--then-import needs a finished run; drop --stop-after")
    if args.dry_run:
        if args.then_import or args.raw_log is not None:
            raise CliError("--dry-run writes a generated run's live files only")
        if args.output is None:
            raise CliError("--dry-run with --transport upload needs --output DIR")
    elif args.output is not None:
        raise CliError("--output only applies to --dry-run")
    if (
        args.then_import
        and args.final_path == "source"
        and settings.publish_dir is None
    ):
        raise CliError(
            "--final-path source imports the bundle from the publish dir: pass "
            "--publish-dir <path> (or set BUBLIK_E2E_PUBLISH_DIR)"
        )


def _check_project(args: argparse.Namespace, live: LiveInput) -> None:
    """Refuse a ``--project`` the final import would not follow.

    The hand-over imports the bundle into the project of its PROJECT meta;
    a live run started in another project is not the one it takes over.
    """
    if not args.then_import or args.project is None:
        return
    meta_project = get_meta_value(live.meta_data.get("metas") or [], "PROJECT")
    if args.project != meta_project:
        raise CliError(
            f"--project {args.project} with --then-import: the final import goes "
            f"to the bundle's PROJECT meta ({meta_project or 'none'}) and could not "
            "take the live run over; drop --project"
        )


def _hand_over_bundle(
    args: argparse.Namespace, settings: Settings, bundle: Path | None, work_dir: Path
) -> Path:
    """The bundle ``--then-import`` hands over, checked before the replay starts.

    For ``--final-path upload`` a bundle tar (a bundle dir is packed), for
    ``--final-path source`` a bundle dir under the publish dir.
    """
    if bundle is None:
        raise CliError(
            "--then-import needs the finished run: pass --bundle (a bundle tar or "
            "directory), or keep bundle.tar next to the raw log"
        )
    if args.final_path == "upload":
        if bundle.is_dir():
            return write_bundle_tar(bundle, work_dir / BUNDLE_TAR_FILE)
        if not bundle.is_file():
            raise CliError(f"--bundle {bundle} does not exist")
        return bundle

    publish_dir = settings.publish_dir
    assert publish_dir is not None
    if not bundle.is_dir():
        raise CliError(
            f"--final-path source imports a published bundle directory, not {bundle}"
        )
    try:
        bundle.resolve().relative_to(publish_dir.resolve())
    except ValueError as exc:
        raise CliError(
            f"--bundle {bundle} is not under the publish dir {publish_dir}"
        ) from exc
    return bundle


def _finish(
    args: argparse.Namespace, settings: Settings, api: HttpLiveApi, bundle: Path
) -> int:
    """Hand ``bundle`` over the way ``--final-path`` says; the job id."""
    if args.final_path == "upload":
        return api.upload_bundle(bundle.read_bytes())

    publish_dir = settings.publish_dir
    assert publish_dir is not None
    relative = bundle.resolve().relative_to(publish_dir.resolve())
    (bundle / RUN_COMPLETE_FILE).write_text("")
    quoted = "/".join(
        urllib.parse.quote(part) for part in (publish_dir.name, *relative.parts)
    )
    return api.import_source(f"{settings.logs_base_url}/{quoted}")


def upload_live_run(args: argparse.Namespace) -> None:
    """``live --transport upload``: replay a raw log over the live upload API."""
    settings = Settings.from_args(args)
    _validate_upload_options(args, settings)
    work_dir = Path(tempfile.mkdtemp(prefix="bublik-e2e-live-"))
    try:
        if args.raw_log is not None:
            live = _input_from_files(args)
            _check_project(args, live)
            project = args.project
        else:
            if args.fixture is None:
                raise CliError("give a FIXTURE to generate, or --raw-log")
            validate_conclusion(args.conclusion)
            fixture = resolve_fixture(args.fixture)
            now = datetime.now(DEFAULT_TIMEZONE)
            now = now.replace(microsecond=now.microsecond // 1000 * 1000)
            mix_name = "live-inline" if args.mix else "fixture-default"
            spec = live_spec(fixture, args.conclusion, mix_name, now)
            publish_dir = settings.publish_dir
            bundle_dir = (
                publish_dir / spec.id
                if publish_dir is not None and not args.dry_run
                else work_dir / spec.id
            )
            _generate(args, settings, fixture, spec, bundle_dir)
            files = write_live_files(bundle_dir, args.output or work_dir / "live")
            if args.dry_run:
                for path in (files.raw_log, files.steps, files.meta_data, files.bundle):
                    print(str(path))
                return
            live = LiveInput(
                label=spec.id,
                raw_log=files.raw_log.read_bytes(),
                meta_data=read_json(files.meta_data),
                steps=files.read_steps(),
                bundle=bundle_dir if args.final_path == "source" else files.bundle,
            )
            _check_project(args, live)
            project = args.project or fixture.project
            if args.setup_projects:
                _setup_project(
                    settings.base_url, settings, fixture, work_dir / "cookies.txt"
                )

        line = timeline(live.raw_log, live.steps)
        stop_after = parse_stop_after(args.stop_after, len(line.test_ends))
        # Whatever would stop the hand-over is found before a replay that can
        # take hours, not after it.
        bundle = (
            _hand_over_bundle(args, settings, live.bundle, work_dir)
            if args.then_import
            else None
        )
        token = settings.token
        api = HttpLiveApi(
            settings.base_url,
            token=token,
            email=None if token else settings.email,
            password=None if token else settings.password,
        )
        if bundle is not None and args.final_path == "upload" and not api.has_upload():
            raise CliError(
                "this Bublik has no importruns/upload/ to hand the run over to: "
                "use --final-path source"
            )
        progress = Text()
        with Live(progress, console=console, refresh_per_second=4):

            def on_progress(tests: int, total: int, offset: int) -> None:
                progress.plain = (
                    f"uploading {live.label}: {tests}/{total} tests · "
                    f"{offset}/{line.size} bytes"
                )

            result = stream_raw_log(
                api,
                live.raw_log,
                live.meta_data,
                project=project,
                steps=live.steps,
                speed=args.speed,
                interval=args.batch_interval,
                stop_after=stop_after,
                chunk_max=args.chunk_size,
                compress=args.gzip,
                misbehave=Misbehaviour(
                    split_records=args.split_records,
                    repeat_every=args.repeat_every,
                    skip_every=args.skip_every,
                ),
                abort=args.abort,
                on_progress=on_progress,
                line=line,
            )
        for entry in result.log:
            console.print(f"[dim]{entry}[/]")
        summary = (
            f"{result.tests}/{len(line.test_ends)} tests, {result.offset}/{line.size} "
            f"bytes in {result.requests} requests over {result.cycles} cycles"
        )
        if result.resumed_at:
            summary += f", resuming at {result.resumed_at}"
        if result.sent_nothing:
            console.print(
                f"[yellow]![/] nothing uploaded for {live.label}: the server "
                f"already held {result.resumed_at}/{line.size} bytes of the run"
            )
        elif result.finished:
            console.print(f"[green]✓[/] uploaded {live.label}: {summary}")
        elif result.stopped:
            console.print(
                f"[red]✗[/] live upload of {live.label} stopped ({result.stopped}) "
                f"after {summary}"
            )
        else:
            state = "aborted" if result.aborted else "left in progress"
            console.print(f"[yellow]![/] stopped {live.label} after {summary}; {state}")

        if args.then_import:
            if not result.finished:
                raise CliError("the live upload did not finish; nothing to hand over")
            if result.sent_nothing:
                # An earlier upload (maybe of other bytes, maybe aborted) holds
                # the run: this replay did not make it, so it hands nothing over.
                raise CliError(
                    "the live run was already uploaded, not by this replay; "
                    "nothing to hand over (import the bundle directly)"
                )
            assert bundle is not None
            job_id = _finish(args, settings, api, bundle)
            run_id = wait_for_import(settings.base_url, job_id, args.timeout)
            console.print(
                f"[green]✓[/] {args.final_path} import of {live.label} finished "
                f"as run {run_id}"
            )
            print(settings.run_url_template.format(runId=run_id))
        else:
            print(result.run_path)
        if result.stopped:
            raise CliError(f"live upload stopped: {result.stopped}")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
