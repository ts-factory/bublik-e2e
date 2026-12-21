"""Write a TE raw log for a generated fixture bundle.

A Test Environment run leaves a *raw log*: the Logger's ``tmp_raw_log``, the
file the TE log tools index, split into a bundle and turn into log pages. Bublik
takes live runs as appended bytes of that file, so testing the feature without a
TE needs one. This module writes it from a bundle's ``bublik.json`` and its
ready-made ``json/`` pages:

* the Tester's MI messages, as a real run logs them: the MI versions, the
  execution plan and the TRC tags first, then a ``test_start`` and a
  ``test_end`` per node (the same objects ``core.live`` replays as events);
* each node's log rows, taken from its page, with the node id as the log id.

Next to it goes a *steps file*: the byte offsets where each node starts, where
each of its own rows ends and where it ends, so a test can upload "up to the
middle of test N" exactly.

The format, from TE's ``include/te_raw_log.h``: one version byte (1), then
records of version(1) ts_sec(4) ts_usec(4) level(2) log_id(4), big-endian, then
fields each prefixed by a 2-byte length (entity, user, format, args...), ended
by the length ``0xFFFF``. TE's tools sort records by time when they split a
log, so the writer gives every record a distinct, increasing timestamp: the
order in the file is the order on the pages.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import struct
from typing import Any, Iterator

from core.common import CliError, read_json

RAW_LOG_VERSION = 1
END_OF_RECORD = 0xFFFF
# A field's length is 16 bits and 0xFFFF ends a record.
FIELD_MAX = END_OF_RECORD - 1
RECORD_HEADER = struct.Struct(">BIIHI")

# include/logger_defs.h
LEVELS = {
    "ERROR": 0x0001,
    "WARN": 0x0002,
    "RING": 0x0004,
    "INFO": 0x0008,
    "VERB": 0x0010,
    "ENTRY/EXIT": 0x0020,
    "PACKET": 0x0040,
    "MI": 0x0080,
}
LEVEL_MI = LEVELS["MI"]
LEVEL_CONTROL = 0x8000

# include/te_defs.h
TESTER_ENTITY = "Tester"
CONTROL_USER = "Control"
EXEC_PLAN_USER = "Execution Plan"
TRC_TAGS_USER = "TRC tags"
MI_VERSIONS_USER = "Tester MI versions"
VERDICT_USER = "Verdict"
ARTIFACT_USER = "Artifact"

# The Tester MI versions a current TE writes (rgt-tester-mi-version).
MI_VERSIONS = {
    "type": "tester_mi_versions",
    "test_plan": 1,
    "test_start": 2,
    "test_end": 2,
}
TEXT_CONTENT = "te-log-table-content-text"
MI_CONTENT = "te-log-table-content-mi"


@dataclass(frozen=True)
class Record:
    """One raw log record, before encoding."""

    ts_us: int
    level: int
    log_id: int
    entity: str
    user: str
    fmt: str
    args: tuple[str, ...] = ()


def encode_record(record: Record) -> bytes:
    """The record's bytes, exactly as TE's Logger writes them."""
    sec, usec = divmod(record.ts_us, 1_000_000)
    out = bytearray(
        RECORD_HEADER.pack(RAW_LOG_VERSION, sec, usec, record.level, record.log_id)
    )
    for value in (record.entity, record.user, record.fmt, *record.args):
        data = value.encode("utf-8")
        if len(data) > FIELD_MAX:
            raise CliError(f"raw log field longer than {FIELD_MAX} bytes")
        out += struct.pack(">H", len(data)) + data
    out += struct.pack(">H", END_OF_RECORD)
    return bytes(out)


@dataclass(frozen=True)
class RawRecord:
    """A record read back from a raw log: where it is and its fields."""

    offset: int
    length: int
    ts_us: int
    level: int
    log_id: int
    fields: tuple[bytes, ...]  # entity, user, format, args...

    @property
    def end(self) -> int:
        return self.offset + self.length

    def text(self, index: int) -> str:
        return (
            self.fields[index].decode("utf-8", "replace")
            if index < len(self.fields)
            else ""
        )

    def mi(self) -> dict[str, Any] | None:
        """The JSON payload of an MI message (format ``%s``...), else None."""
        if not self.level & LEVEL_MI or len(self.fields) < 4:
            return None
        try:
            payload = json.loads(b"".join(self.fields[3:]))
        except ValueError:
            return None
        return payload if isinstance(payload, dict) else None


def read_records(data: bytes, pos: int = 1) -> Iterator[RawRecord]:
    """Yield each complete record of ``data`` from ``pos`` (after the version byte).

    Stops at the first incomplete record, so it reads a log cut anywhere.
    """
    size = len(data)
    while pos + RECORD_HEADER.size <= size:
        start = pos
        version, sec, usec, level, log_id = RECORD_HEADER.unpack_from(data, pos)
        if version != RAW_LOG_VERSION:
            raise CliError(f"raw log record at offset {pos} has version {version}")
        pos += RECORD_HEADER.size
        fields: list[bytes] = []
        while True:
            if pos + 2 > size:
                return
            (length,) = struct.unpack_from(">H", data, pos)
            pos += 2
            if length == END_OF_RECORD:
                break
            if pos + length > size:
                return
            fields.append(bytes(data[pos : pos + length]))
            pos += length
        yield RawRecord(
            start, pos - start, sec * 1_000_000 + usec, level, log_id, tuple(fields)
        )


def complete_prefix(data: bytes) -> int:
    """Length of the longest prefix of ``data`` that ends on a record boundary."""
    end = 1 if data else 0
    for record in read_records(data):
        end = record.end
    return end


def _text_args(text: str) -> tuple[str, tuple[str, ...]]:
    """A ``%s`` format per chunk, so a long text fits the 16-bit field length.

    TE's Logger splits a long argument the same way, into fields of at most
    ``FIELD_MAX`` bytes; a format of one ``%s`` per field reads back the same.
    """
    data = text.encode("utf-8")
    chunks: list[str] = []
    while len(data) > FIELD_MAX:
        cut = FIELD_MAX
        # Never split a UTF-8 sequence: back off continuation bytes.
        while cut > 0 and (data[cut] & 0xC0) == 0x80:
            cut -= 1
        chunks.append(data[:cut].decode("utf-8"))
        data = data[cut:]
    chunks.append(data.decode("utf-8"))
    return "%s" * len(chunks), tuple(chunks)


def _mi_json(payload: Any) -> str:
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


# --- turning a bundle into records ------------------------------------------


@dataclass
class _Item:
    """A record to write, with what the steps file says about it."""

    ts_us: int
    record: Record
    node: int | None = None
    kind: str = ""  # "start", "row", "end", or "" for run-level messages


@dataclass
class _Node:
    node_id: int
    parent: int
    plan_id: int
    name: str
    type: str
    path: list[str]
    items: list[_Item] = field(default_factory=list)


def _us(value: float) -> int:
    return int(round(value * 1_000_000))


def _params(raw: Any) -> list[list[str]] | None:
    items = raw.items() if isinstance(raw, dict) else raw or []
    params = [[str(name), str(value)] for name, value in items]
    return params or None


def _page_rows(json_dir: Path, node_id: int) -> list[dict[str, Any]]:
    """The rows of a node's own log table, from its complete page."""
    for name in (f"node_id{node_id}_all.json", f"node_id{node_id}.json"):
        path = json_dir / name
        if path.is_file():
            break
    else:
        return []
    rows: list[dict[str, Any]] = []
    for root in read_json(path).get("root") or []:
        for item in root.get("content") or []:
            if item.get("type") == "te-log-table":
                rows.extend(item.get("data") or [])
    return rows


def _row_ts(row: dict[str, Any]) -> float | None:
    value = row.get("timestamp")
    if isinstance(value, dict):
        value = value.get("timestamp")
    return float(value) if isinstance(value, (int, float)) else None


def _row_record(row: dict[str, Any], ts_us: int, node: _Node) -> Record:
    entity = str(row.get("entity_name") or node.name)
    user = str(row.get("user_name") or "Self")
    level = LEVELS.get(str(row.get("level", "RING")).upper(), LEVELS["RING"])
    contents = row.get("log_content") or []
    mi = [c.get("content") for c in contents if c.get("type") == MI_CONTENT]
    if mi and isinstance(mi[0], dict):
        # A measurement is an MI artifact; TE logs it as such, and only from a
        # test (rgt asserts control messages come from tests).
        control = LEVEL_CONTROL if node.type == "test" else 0
        fmt, args = _text_args(_mi_json(mi[0]))
        return Record(ts_us, LEVEL_MI | control, node.node_id, entity, user, fmt, args)
    texts = [
        c["content"]
        if isinstance(c.get("content"), str)
        else _mi_json(c.get("content"))
        for c in contents
    ]
    if node.type == "test" and user in (VERDICT_USER, ARTIFACT_USER):
        # Verdicts and artifacts are control messages of the test.
        level |= LEVEL_CONTROL
    fmt, args = _text_args("\n".join(texts))
    return Record(ts_us, level, node.node_id, entity, user, fmt, args)


def _start_msg(node: dict[str, Any], info: _Node) -> dict[str, Any]:
    msg: dict[str, Any] = {
        "id": info.node_id,
        "parent": info.parent,
        "plan_id": info.plan_id,
        "name": node["name"],
        "node_type": node["type"],
        "params": _params(node.get("params")),
        "reqs": list(node.get("reqs") or []) or None,
    }
    if node.get("objective"):
        msg["objective"] = node["objective"]
    if node["type"] == "test":
        msg["hash"] = node.get("hash", "")
        msg["tin"] = node.get("tin", -1)
    return {"type": "test_start", "version": 2, "msg": msg}


def _end_msg(node: dict[str, Any], info: _Node) -> dict[str, Any]:
    result = (node.get("obtained") or {}).get("result") or {}
    obtained: dict[str, Any] = {
        "status": result.get("status", "PASSED"),
        # TE writes null when a node has no verdicts list (packages).
        "verdicts": list(result["verdicts"] or []) if "verdicts" in result else None,
    }
    if "artifacts" in result:
        obtained["artifacts"] = list(result["artifacts"] or [])
    msg: dict[str, Any] = {
        "id": info.node_id,
        "parent": info.parent,
        "plan_id": info.plan_id,
        "error": node.get("err") or None,
        "obtained": obtained,
        "tags_expr": None,
        "exp_key": None,
        "exp_notes": None,
    }
    expected = (node.get("expected") or {}).get("results")
    if node["type"] == "test":
        msg["exp_status"] = "UNEXPECTED" if node.get("err") else "EXPECTED"
        msg["expected"] = [
            {
                key: value
                for key, value in result.items()
                if key in ("status", "verdicts")
            }
            for result in expected or []
        ] or None
        exp = node.get("expected") or {}
        msg["tags_expr"] = exp.get("tag_expression")
        msg["exp_key"] = exp.get("key")
        msg["exp_notes"] = exp.get("notes")
    return {"type": "test_end", "version": 2, "msg": msg}


def _plan(node: dict[str, Any]) -> dict[str, Any]:
    # Mirrors core.live.build_plan: one plan node per visit, pre-order ids.
    plan: dict[str, Any] = {"name": node["name"], "type": node["type"]}
    children = node.get("iters") or []
    if children:
        plan["children"] = [_plan(child) for child in children]
    return plan


def _tags(tags: dict[str, Any]) -> list[dict[str, str]]:
    out = []
    for name, value in sorted(tags.items()):
        tag = {"name": str(name)}
        if value is not None:
            tag["value"] = str(value)
        out.append(tag)
    return out


@dataclass(frozen=True)
class RawLog:
    """A written raw log: its bytes and the offsets the steps file records."""

    data: bytes
    steps: dict[str, Any]


def build_raw_log(bundle_dir: Path) -> RawLog:
    """The raw log of a bundle, and its steps file."""
    bublik = read_json(bundle_dir / "bublik.json")
    roots = bublik.get("iters") or []
    if not roots:
        raise CliError(f"bundle {bundle_dir} has no iterations")
    root = roots[0]
    json_dir = bundle_dir / "json"

    items: list[_Item] = []
    nodes: list[_Node] = []
    counters = {"node": 1, "plan": 0}

    def add(
        ts_us: int, record: Record, node: int | None = None, kind: str = ""
    ) -> None:
        items.append(_Item(ts_us, record, node, kind))

    def control(ts_us: int, user: str, payload: dict[str, Any], **kw: Any) -> None:
        fmt, args = _text_args(_mi_json(payload))
        add(
            ts_us,
            Record(ts_us, LEVEL_MI | LEVEL_CONTROL, 0, TESTER_ENTITY, user, fmt, args),
            **kw,
        )

    start_us = _us(root["start_ts_utc"])
    control(start_us, MI_VERSIONS_USER, MI_VERSIONS)
    control(
        start_us,
        EXEC_PLAN_USER,
        {"type": "test_plan", "version": 1, "plan": _plan(root)},
    )
    control(
        start_us,
        TRC_TAGS_USER,
        {"type": "trc_tags", "version": 1, "tags": _tags(bublik.get("tags") or {})},
    )

    def visit(node: dict[str, Any], parent: int, path: list[str]) -> None:
        info = _Node(
            node_id=int(node.get("test_id") or counters["node"]),
            parent=parent,
            plan_id=counters["plan"],
            name=node["name"],
            type=node["type"],
            path=[*path, node["name"]] if node["type"] != "session" else list(path),
        )
        counters["node"] += 1
        counters["plan"] += 1
        nodes.append(info)
        begin = _us(node["start_ts_utc"])
        finish = max(begin, _us(node["end_ts_utc"]))
        control(
            begin, CONTROL_USER, _start_msg(node, info), node=info.node_id, kind="start"
        )
        rows: list[tuple[int, dict[str, Any]]] = []
        for row in _page_rows(json_dir, info.node_id):
            ts = _row_ts(row)
            # A row outside its node would land in another node's page.
            rows.append(
                (min(max(_us(ts) if ts is not None else begin, begin), finish), row)
            )
        rows.sort(key=lambda pair: pair[0])  # stable: page order breaks ties
        rows.reverse()

        def rows_until(limit: int | None) -> None:
            # A node's own rows go between its children, never inside one:
            # TE gives a record to whichever node is open at its time.
            while rows and (limit is None or rows[-1][0] <= limit):
                ts_us, row = rows.pop()
                add(ts_us, _row_record(row, ts_us, info), node=info.node_id, kind="row")

        for child in node.get("iters") or []:
            rows_until(_us(child["start_ts_utc"]))
            visit(child, info.node_id, info.path)
        rows_until(None)
        control(
            finish, CONTROL_USER, _end_msg(node, info), node=info.node_id, kind="end"
        )

    visit(root, 0, [])

    # TE's tools sort records by time before splitting a log; make every
    # timestamp distinct and increasing, so that sort keeps this order.
    data = bytearray([RAW_LOG_VERSION])
    last = -1
    offsets: dict[int, dict[str, Any]] = {
        node.node_id: {"start": None, "rows": [], "end": None} for node in nodes
    }
    preamble = 0
    for item in items:
        ts_us = max(item.ts_us, last + 1)
        last = ts_us
        record = item.record
        if record.ts_us != ts_us:
            record = Record(
                ts_us,
                record.level,
                record.log_id,
                record.entity,
                record.user,
                record.fmt,
                record.args,
            )
        data += encode_record(record)
        if item.node is None:
            preamble = len(data)
            continue
        entry = offsets[item.node]
        if item.kind == "row":
            entry["rows"].append(len(data))
        else:
            entry[item.kind] = len(data)

    def describe(node: _Node) -> dict[str, Any]:
        entry = offsets[node.node_id]
        return {
            "name": node.name,
            "nodeId": node.node_id,
            "parentId": node.parent,
            "type": node.type,
            "path": node.path,
            "start": entry["start"],
            "rows": entry["rows"],
            "end": entry["end"],
        }

    steps = {
        "version": 1,
        "size": len(data),
        "preamble": preamble,
        "nodes": [describe(node) for node in nodes],
        "tests": [describe(node) for node in nodes if node.type == "test"],
    }
    return RawLog(bytes(data), steps)


RAW_LOG_FILE = "log.raw"
STEPS_FILE = "steps.json"


def write_raw_log(bundle_dir: Path, output_dir: Path) -> tuple[Path, Path]:
    """Write ``log.raw`` and ``steps.json`` for ``bundle_dir`` into ``output_dir``."""
    raw = build_raw_log(bundle_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / RAW_LOG_FILE
    steps_path = output_dir / STEPS_FILE
    raw_path.write_bytes(raw.data)
    steps_path.write_text(json.dumps(raw.steps, indent=2) + "\n", encoding="utf-8")
    return raw_path, steps_path
