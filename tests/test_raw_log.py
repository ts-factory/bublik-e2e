from __future__ import annotations

from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

import pytest

from core.bundle import apply_mix, generate_bundle
from core.discovery import discover_fixtures
from core.live import build_plan, live_spec
from core.raw_log import (
    FIELD_MAX,
    LEVEL_CONTROL,
    LEVEL_MI,
    RAW_LOG_VERSION,
    Record,
    build_raw_log,
    complete_prefix,
    encode_record,
    read_records,
    write_raw_log,
)
from core.settings import DEFAULT_TIMEZONE

START = datetime(2026, 1, 2, 3, 4, 5, tzinfo=DEFAULT_TIMEZONE)
# A Bublik checkout, as for the schema test in test_cli.py: its raw log parser
# (bublik/core/live_logs/rawlog.py, no Django needed) reads what we write.
DJANGO_ROOT = os.environ.get("BUBLIK_DJANGO_ROOT")
BACKEND_RAWLOG = (
    Path(DJANGO_ROOT) / "bublik" / "core" / "live_logs" / "rawlog.py"
    if DJANGO_ROOT
    else None
)


def make_bundle(tmp_path: Path, name: str, conclusion: str = "ok") -> Path:
    fixture = discover_fixtures()[name]
    spec = live_spec(fixture, conclusion, "fixture-default", START)
    bundle = tmp_path / spec.id
    generate_bundle(fixture, spec, bundle, False)
    apply_mix(bundle, [], conclusion, False)
    return bundle


def walk(node: dict[str, Any]) -> list[dict[str, Any]]:
    nodes = [node]
    for child in node.get("iters") or []:
        nodes.extend(walk(child))
    return nodes


def page_rows(bundle: Path, node_id: int) -> list[dict[str, Any]]:
    json_dir = bundle / "json"
    path = json_dir / f"node_id{node_id}_all.json"
    if not path.is_file():
        path = json_dir / f"node_id{node_id}.json"
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for root in json.loads(path.read_text())["root"]:
        for item in root["content"]:
            if item["type"] == "te-log-table":
                rows.extend(item["data"])
    return rows


def control_messages(data: bytes) -> list[dict[str, Any]]:
    return [
        record.mi()
        for record in read_records(data)
        if record.text(0) == "Tester" and record.text(1) == "Control"
    ]


def test_record_round_trip() -> None:
    record = Record(1_776_762_017_001_002, 0x0004, 7, "ent", "usr", "%s", ("héllo",))
    data = bytes([RAW_LOG_VERSION]) + encode_record(record)
    (read,) = list(read_records(data))
    assert (read.offset, read.length, read.end) == (1, len(data) - 1, len(data))
    assert (read.ts_us, read.level, read.log_id) == (record.ts_us, 0x0004, 7)
    assert [read.text(i) for i in range(4)] == ["ent", "usr", "%s", "héllo"]
    # Big-endian header: version, seconds, microseconds, level, log id.
    assert data[1:16].hex() == "01" + "69e73ca1" + "000003ea" + "0004" + "00000007"
    assert data[-2:] == b"\xff\xff"


def test_a_cut_log_reads_up_to_the_last_complete_record() -> None:
    records = [Record(10**15 + i, 4, 1, "e", "u", "%s", ("x" * i,)) for i in range(5)]
    data = bytes([RAW_LOG_VERSION]) + b"".join(encode_record(r) for r in records)
    ends = [record.end for record in read_records(data)]
    assert len(ends) == 5 and ends[-1] == len(data)
    for cut in range(1, len(data)):
        prefix = complete_prefix(data[:cut])
        assert prefix == max([1, *(end for end in ends if end <= cut)])


@pytest.mark.parametrize("name", ["basic", "net-drv-ts", "dpdk-ethdev-ts"])
def test_raw_log_covers_the_bundle(tmp_path: Path, name: str) -> None:
    bundle = make_bundle(tmp_path, name, "nok-error")
    bublik = json.loads((bundle / "bublik.json").read_text())
    raw = build_raw_log(bundle)
    data = raw.data

    records = list(read_records(data))
    assert data[0] == RAW_LOG_VERSION
    assert records[-1].end == len(data) == raw.steps["size"]
    times = [record.ts_us for record in records]
    assert times == sorted(times) and len(set(times)) == len(times)

    nodes = walk(bublik["iters"][0])
    assert [node["nodeId"] for node in raw.steps["nodes"]] == [
        node["test_id"] for node in nodes
    ]
    # TE numbers nodes as they start, which is how a live import counts them.
    assert [node["test_id"] for node in nodes] == list(range(1, len(nodes) + 1))
    leaves = [node for node in raw.steps["nodes"] if node["type"] == "test"]
    assert raw.steps["tests"] == leaves

    by_end = {record.end: record for record in records}
    for step, node in zip(raw.steps["nodes"], nodes):
        assert step["name"] == node["name"] and step["path"] == node["path"]
        start = by_end[step["start"]].mi()
        end = by_end[step["end"]].mi()
        assert start["type"] == "test_start" and start["msg"]["id"] == step["nodeId"]
        assert end["type"] == "test_end" and end["msg"]["id"] == step["nodeId"]
        assert end["msg"]["obtained"]["status"] == node["obtained"]["result"]["status"]
        assert step["start"] < step["end"]
        assert step["rows"] == sorted(step["rows"])
        assert all(step["start"] < row < step["end"] for row in step["rows"])
        assert len(step["rows"]) == len(page_rows(bundle, step["nodeId"]))
        assert all(by_end[row].log_id == step["nodeId"] for row in step["rows"])
    for test in raw.steps["tests"]:
        inside = [r for r in records if test["start"] <= r.offset < test["end"]]
        # A test's span holds its own rows and its end, nothing else.
        assert [r.end for r in inside] == [*test["rows"], test["end"]]


def test_run_level_messages_come_first(tmp_path: Path) -> None:
    bundle = make_bundle(tmp_path, "basic")
    bublik = json.loads((bundle / "bublik.json").read_text())
    raw = build_raw_log(bundle)
    head = [r for r in read_records(raw.data) if r.end <= raw.steps["preamble"]]
    assert [r.text(1) for r in head] == [
        "Tester MI versions",
        "Execution Plan",
        "TRC tags",
    ]
    assert all(r.level == LEVEL_MI | LEVEL_CONTROL and r.log_id == 0 for r in head)
    assert head[1].mi()["plan"] == build_plan(bublik["iters"][0])
    tags = {tag["name"]: tag.get("value") for tag in head[2].mi()["tags"]}
    assert tags == bublik["tags"]
    assert raw.steps["nodes"][0]["start"] > raw.steps["preamble"]


def test_messages_carry_what_rgt_bublik_json_reads(tmp_path: Path) -> None:
    bundle = make_bundle(tmp_path, "basic", "nok-error")
    bublik = json.loads((bundle / "bublik.json").read_text())
    messages = control_messages(build_raw_log(bundle).data)
    starts = [m["msg"] for m in messages if m["type"] == "test_start"]
    ends = [m["msg"] for m in messages if m["type"] == "test_end"]
    nodes = walk(bublik["iters"][0])
    for start, node in zip(starts, nodes):
        assert start["name"] == node["name"]
        assert start["node_type"] == node["type"]
        assert dict(start["params"] or []) == node["params"]
        if node["type"] == "test":
            assert start["hash"] == node["hash"] and start["tin"] == node["tin"]
    for end in ends:
        node = next(n for n in nodes if n["test_id"] == end["id"])
        result = node["obtained"]["result"]
        assert end["obtained"]["status"] == result["status"]
        assert end["obtained"].get("verdicts") == result.get("verdicts")
        assert (end["error"] or "") == node["err"]
    # Version 2 Tester MI, which rgt-core reads strictly: no unknown keys.
    assert all(m["version"] == 2 for m in messages)
    assert {key for m in starts for key in m} <= {
        "id", "parent", "plan_id", "name", "node_type", "params", "reqs",
        "objective", "hash", "tin",
    }  # fmt: skip


def test_verdicts_and_artifacts_of_tests_are_control_messages(tmp_path: Path) -> None:
    bundle = make_bundle(tmp_path, "basic")
    raw = build_raw_log(bundle)
    tests = {node["nodeId"] for node in raw.steps["tests"]}
    seen = set()
    for record in read_records(raw.data):
        user = record.text(1)
        if user in ("Verdict", "Artifact"):
            seen.add(user)
            assert bool(record.level & LEVEL_CONTROL) == (record.log_id in tests)
        if record.level & LEVEL_MI and record.log_id in tests:
            assert record.mi()["type"] == "measurement"
    assert seen == {"Verdict", "Artifact"}


def write_bundle(tmp_path: Path, rows: dict[int, list[tuple[float, str]]]) -> Path:
    """A two-level bundle: package 1 with tests 2 and 3, back to back."""

    def node(test_id: int, name: str, kind: str, start: float, end: float, **kw):
        return {
            "test_id": test_id,
            "name": name,
            "type": kind,
            "start_ts_utc": start,
            "end_ts_utc": end,
            "params": {},
            "path": kw.pop("path"),
            "obtained": {"result": {"status": "PASSED", "verdicts": []}},
            "err": "",
            **kw,
        }

    tests = [
        node(2, "a", "test", 10.0, 11.0, path=["p", "a"], hash="h", tin=0),
        node(3, "b", "test", 11.0, 12.0, path=["p", "b"], hash="h", tin=1),
    ]
    root = node(1, "p", "pkg", 9.0, 13.0, path=["p"], iters=tests)
    bundle = tmp_path / "bundle"
    (bundle / "json").mkdir(parents=True)
    (bundle / "bublik.json").write_text(json.dumps({"iters": [root], "tags": {}}))
    for node_id, items in rows.items():
        data = [
            {
                "level": "RING",
                "entity_name": "e",
                "user_name": "u",
                "timestamp": {"timestamp": ts, "formatted": ""},
                "log_content": [{"type": "te-log-table-content-text", "content": text}],
            }
            for ts, text in items
        ]
        page = {"root": [{"content": [{"type": "te-log-table", "data": data}]}]}
        (bundle / "json" / f"node_id{node_id}.json").write_text(json.dumps(page))
    return bundle


def order(data: bytes) -> list[str]:
    out = []
    for record in read_records(data):
        message = record.mi()
        if record.text(1) == "Control":
            out.append(f"{message['type'][5:]}:{message['msg']['id']}")
        elif record.log_id:
            out.append(f"{record.log_id}:{record.text(3)}")
    return out


def test_package_rows_go_between_its_children(tmp_path: Path) -> None:
    bundle = write_bundle(
        tmp_path,
        {
            # At the first child's start, at the boundary between the
            # children, inside the second child, and after it.
            1: [(10.0, "at-a"), (11.0, "between"), (11.5, "inside-b"), (12.5, "after")],
            2: [(10.5, "a-row"), (11.0, "a-last")],
            3: [(11.0, "b-first"), (99.0, "late")],
        },
    )
    assert order(build_raw_log(bundle).data) == [
        "start:1",
        "1:at-a",
        "start:2",
        "2:a-row",
        "2:a-last",
        "end:2",
        "1:between",
        "start:3",
        "3:b-first",
        # Clamped to the test's end: a row outside its node would be read as
        # another node's.
        "3:late",
        "end:3",
        "1:inside-b",
        "1:after",
        "end:1",
    ]


# 2 bytes each: three fields; 3 bytes each: a field may not end mid-character.
@pytest.mark.parametrize("text", ["é" * (FIELD_MAX + 1), "€" * FIELD_MAX])
def test_long_rows_are_split_into_fields(tmp_path: Path, text: str) -> None:
    bundle = write_bundle(tmp_path, {2: [(10.5, text)]})
    raw = build_raw_log(bundle)
    (row,) = [
        r for r in read_records(raw.data) if r.end in raw.steps["tests"][0]["rows"]
    ]
    assert row.text(2) == "%s" * (len(row.fields) - 3) and len(row.fields) >= 5
    assert all(len(field) <= FIELD_MAX for field in row.fields)
    assert b"".join(row.fields[3:]).decode() == text


def test_write_raw_log_writes_both_files(tmp_path: Path) -> None:
    bundle = make_bundle(tmp_path, "basic")
    raw_path, steps_path = write_raw_log(bundle, tmp_path / "live")
    steps = json.loads(steps_path.read_text())
    assert raw_path.stat().st_size == steps["size"]
    assert steps == build_raw_log(bundle).steps


def backend_rawlog() -> ModuleType:
    assert BACKEND_RAWLOG is not None
    spec = importlib.util.spec_from_file_location("bublik_rawlog", BACKEND_RAWLOG)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(
    BACKEND_RAWLOG is None or not BACKEND_RAWLOG.is_file(),
    reason="Bublik checkout with live logs (BUBLIK_DJANGO_ROOT) is unavailable",
)
@pytest.mark.parametrize("name", ["basic", "net-drv-ts", "dpdk-ethdev-ts"])
def test_bublik_reads_the_raw_log_as_written(tmp_path: Path, name: str) -> None:
    be = backend_rawlog()
    raw = build_raw_log(make_bundle(tmp_path, name, "nok-error"))
    data = raw.data
    be.check_header(data)

    theirs, pos = be.scan(data, 1, 0)
    ours = list(read_records(data))
    assert pos == len(data)
    assert [(r.offset, r.end, r.level, r.log_id) for r in theirs] == [
        (r.offset, r.end, r.level, r.log_id) for r in ours
    ]
    assert [r.sec * 1_000_000 + r.usec for r in theirs] == [r.ts_us for r in ours]
    # Every MI message parses, as the same JSON, and the Tester's test starts
    # and ends nest.
    stack: list[int] = []
    for mine, record in zip(ours, theirs):
        if not record.is_mi:
            continue
        message = record.mi_message()
        assert message is not None and message == mine.mi()
        if record.entity == be.TESTER and record.user == be.CONTROL:
            msg = message["msg"]
            if message["type"] == "test_start":
                if stack:
                    assert msg["parent"] == stack[-1]
                stack.append(msg["id"])
            else:
                assert stack.pop() == msg["id"]
    assert stack == []
    # The steps file points at record ends only.
    ends = {r.end for r in theirs}
    for node in raw.steps["nodes"]:
        assert {node["start"], node["end"], *node["rows"]} <= ends, node["name"]
    # A cut log is read up to its last complete record, wherever it is cut.
    view = memoryview(data)
    for cut in range(1, len(data), max(1, len(data) // 100)):
        _, upto = be.scan(view[:cut], 1, 0)
        assert upto == max([1, *(end for end in ends if end <= cut)])
