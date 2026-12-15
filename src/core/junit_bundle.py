"""Turn JUnit XML reports into a Bublik run-log bundle.

One bundle is one run of unit tests, from one report or several (Jest,
Vitest, ``node --test``, pytest): each report a package named as the command
line names it, then a package per directory and file the test lives in, then
one per ``describe`` (or class), then the test. Where a test lives comes from
the first of these that says: a dotted ``classname`` (pytest's module and
class), the ``file`` attribute (jest-junit), a suite named like a source file
(Vitest). What the run was tested against comes from the same environment
facts as a Playwright run's.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
import shutil
from typing import Any
import xml.etree.ElementTree as ET

from core.bundle import format_bublik_timestamp, recompute_package_statuses
from core.common import CliError
from core.constants import RUN_COMPLETE_FILE
from core.log_json import Node, Row, status_level, text_row, write_json_logs
from core.playwright_bundle import (
    SCHEMA_DIR,
    UNEXPECTED,
    Facts,
    Leaf,
    _first_line,
    _hash,
    _package,
    _parse_ms,
    _place,
    _strip_private,
    _walk,
    _write,
    bublik_name,
    bublik_timestamp,
    mark_unexpected_packages,
    run_cfg,
    run_metas,
    run_tags,
    strip_ansi,
)
from core.run_log_schema import (
    load_meta_data_validator,
    load_run_log_validator,
    validate_meta_data,
    validate_run_log,
)

_DOTTED = re.compile(r"^\w+(\.\w+)+$")
_SOURCE_FILE = re.compile(r"\.(py|[cm]?[jt]sx?)$")
_TEST_SUFFIX = re.compile(r"(\.(spec|test|unit))?\.(py|[cm]?[jt]sx?)$")
# pytest's parametrized ids: test_x[1-a].
_PARAM_ID = re.compile(r"^(.+)\[(.+)\]$")
_CHAIN = " > "


@dataclass
class Case:
    """One testcase of a report, and what its log is made of."""

    location: list[str]
    chain: list[str]
    name: str
    param: str
    status: str
    verdicts: list[str]
    details: list[tuple[str, str, str]]
    duration_ms: int
    anchor_ms: int | None
    source: str


@dataclass
class Report:
    name: str
    cases: list[Case]
    # problem says why the report gave nothing: missing, not XML.
    problem: str = ""


@dataclass
class Conversion:
    root: Node
    cases: dict[int, Case]
    plan: dict[str, Any]

    def tests(self) -> list[Node]:
        return [node for node in _walk(self.root) if node["type"] == "test"]


def _file_parts(path: str) -> list[str]:
    parts = [p for p in path.replace("\\", "/").split("/") if p not in ("", ".", "..")]
    if parts:
        parts[-1] = _TEST_SUFFIX.sub("", parts[-1]) or parts[-1]
    return parts


def _text(element: ET.Element | None) -> str:
    return strip_ansi((element.text or "").strip()) if element is not None else ""


def _case(element: ET.Element, suites: list[str], anchor_ms: int | None) -> Case:
    classname = element.get("classname", "") or ""
    file = element.get("file", "") or ""
    in_file = next(
        (i for i in range(len(suites) - 1, -1, -1) if _SOURCE_FILE.search(suites[i])),
        None,
    )
    if _DOTTED.match(classname):
        # pytest: the module and class; its one suite is named "pytest".
        location, source, chain = classname.split("."), classname, []
    elif file:
        # node --test (22.13 on): a suite per describe, and classname the
        # innermost one, "test" outside any. jest-junit: one suite per file,
        # classname the describe chain.
        location, source = _file_parts(file), file
        chain = [s for s in suites if not _SOURCE_FILE.search(s)]
        if not chain and classname and classname != "test":
            chain = classname.split(_CHAIN)
    elif in_file is not None:
        # Vitest: a suite per file.
        location, source = _file_parts(suites[in_file]), suites[in_file]
        chain = suites[in_file + 1 :]
    else:
        # node --test: a suite per describe, no file.
        location, source, chain = [], "", list(suites)
    name = element.get("name", "") or "test"
    if file and (file == name or file.replace("\\", "/").endswith("/" + name)):
        # node --test 24: a file that failed outside any test, named by its path.
        name = "file"
    *ancestors, name = name.split(_CHAIN)
    chain += ancestors
    param = ""
    match = _PARAM_ID.match(name)
    if match:
        name, param = match.group(1), match.group(2)

    status, verdicts, details = "PASSED", [], []
    for tag in ("failure", "error"):
        for item in element.findall(tag):
            message = item.get("message", "") or ""
            body = _text(item)
            line = _first_line(message) or _first_line(body) or tag
            verdict = f"error: {line}" if tag == "error" else line
            status = "FAILED"
            if verdict not in verdicts:
                verdicts.append(verdict)
            text = body if strip_ansi(message).strip() in body else f"{message}\n{body}"
            details.append(("ERROR", "Verdict", text.strip() or line))
    skipped = element.find("skipped")
    if status == "PASSED" and skipped is not None:
        status = "SKIPPED"
        message = skipped.get("message", "") or ""
        # node --test says message="true".
        if message and message != "true":
            verdicts.append(_first_line(message))
        if _text(skipped) or message not in ("", "true"):
            details.append(("WARN", "Verdict", _text(skipped) or message))
    for tag, level, user in (
        ("system-out", "INFO", "stdout"),
        ("system-err", "WARN", "stderr"),
    ):
        for item in element.findall(tag):
            if _text(item):
                details.append((level, user, _text(item)))
    try:
        duration_ms = max(0, int(float(element.get("time", "0") or 0) * 1000))
    except ValueError:
        duration_ms = 0
    return Case(
        location=location,
        chain=chain,
        name=name,
        param=param,
        status=status,
        verdicts=verdicts,
        details=details,
        duration_ms=duration_ms,
        anchor_ms=anchor_ms,
        source=source,
    )


def parse_report(name: str, xml: str) -> Report:
    """The testcases of a JUnit XML report, in the order it lists them."""
    try:
        top = ET.fromstring(xml)
    except ET.ParseError as exc:
        return Report(name, [], f"not JUnit XML: {exc}")
    cases: list[Case] = []

    def walk(element: ET.Element, suites: list[str], anchor_ms: int | None) -> None:
        for child in element:
            if child.tag == "testcase":
                cases.append(_case(child, suites, anchor_ms))
            elif child.tag == "testsuite":
                anchor = _parse_ms(child.get("timestamp")) or anchor_ms
                walk(child, [*suites, child.get("name", "") or "suite"], anchor)

    if top.tag == "testsuite":
        walk(top, [top.get("name", "") or "suite"], _parse_ms(top.get("timestamp")))
    elif top.tag == "testsuites":
        walk(top, [], None)
    else:
        return Report(name, [], f"not JUnit XML: the root is <{top.tag}>")
    _strip_common_dirs(cases)
    return Report(name, cases)


def _strip_common_dirs(cases: list[Case]) -> None:
    """Drop the leading directories every located test shares (never a file)."""
    located = [case.location for case in cases if case.location]
    if not located:
        return
    common = 0
    shortest = min(len(location) for location in located)
    while common < shortest - 1 and len({loc[common] for loc in located}) == 1:
        common += 1
    for case in cases:
        if case.location:
            case.location = case.location[common:]


def read_report(name: str, path: Path) -> Report:
    try:
        xml = path.read_text(encoding="utf-8")
    except OSError as exc:
        return Report(name, [], f"cannot read {path}: {exc.strerror or exc}")
    return parse_report(name, xml)


def convert(reports: list[Report], facts: Facts) -> Conversion:
    """Build the run's tree: a package per report, then the test's location
    and describe chain, then the test; siblings in the order the reports list
    them, laid end to end. A report that gave nothing is a failed test of its
    own, so the run says so."""
    ts_name = facts.ts_name
    cases_by_node: dict[int, Case] = {}

    def package(parent: Node, name: str) -> Node:
        name = bublik_name(name)
        for child in parent["iters"]:
            if child["type"] == "pkg" and child["name"] == name:
                return child
        child = _package(name, [*parent["path"], name], [])
        parent["iters"].append(child)
        return child

    def test(parent: Node, case: Case) -> None:
        name = bublik_name(case.name)
        params = {"param": case.param} if case.param else {}
        node_path = [*parent["path"], name]
        node: Node = {
            "name": name,
            "type": "test",
            "params": params,
            "hash": _hash(node_path, params),
            "reqs": [],
            "objective": case.name if name != case.name else "",
            "err": UNEXPECTED if case.status == "FAILED" else "",
            "obtained": {"result": {"status": case.status, "verdicts": case.verdicts}},
            "expected": {"results": [{"status": "PASSED"}]},
            "path": node_path,
            "path_str": "/".join(node_path),
            "iters": [],
        }
        parent["iters"].append(node)
        cases_by_node[id(node)] = case

    root = _package(ts_name, [ts_name], [])
    for report in reports:
        report_node = package(root, report.name)
        if report.problem:
            test(
                report_node,
                Case(
                    location=[],
                    chain=[],
                    name="results",
                    param="",
                    status="FAILED",
                    verdicts=[f"no results: {report.problem}"],
                    details=[("ERROR", "Verdict", report.problem)],
                    duration_ms=0,
                    anchor_ms=None,
                    source="",
                ),
            )
        for case in report.cases:
            parent = report_node
            for part in [*case.location, *case.chain]:
                parent = package(parent, part)
            test(parent, case)
    root["iters"] = [node for node in root["iters"] if node["iters"]]
    if not root["iters"]:
        raise CliError("the reports hold no test")

    anchors = [case.anchor_ms for case in cases_by_node.values() if case.anchor_ms]
    total = sum(case.duration_ms for case in cases_by_node.values())
    first = (
        min(anchors, default=None)
        or _parse_ms(facts.started_at)
        or int(datetime.now(timezone.utc).timestamp() * 1000) - total
    )
    # Tests run one after the other from their suite's timestamp (or the
    # run's start), each as long as it took.
    leaves: dict[int, Leaf] = {}
    for key, case in cases_by_node.items():
        start = case.anchor_ms or first
        leaves[key] = Leaf(
            attempts=[],
            tags=[],
            raw_start_ms=start,
            raw_end_ms=start + case.duration_ms,
        )
    _place(root, first, leaves)

    plan_id = 0

    def plan_of(node: Node) -> dict[str, Any]:
        nonlocal plan_id
        node["plan_id"] = plan_id
        plan_id += 1
        plan: dict[str, Any] = {"name": node["name"], "type": node["type"]}
        children = [plan_of(child) for child in node["iters"]]
        if children:
            plan["children"] = children
        return plan

    plan = plan_of(root)
    cases: dict[int, Case] = {}
    tin = 0
    for test_id, node in enumerate(_walk(root), start=1):
        node["test_id"] = test_id
        if node["type"] == "test":
            node["tin"] = tin
            tin += 1
            cases[test_id] = cases_by_node[id(node)]
    recompute_package_statuses(root)
    mark_unexpected_packages(root)
    return Conversion(root=root, cases=cases, plan=plan)


def metas(conversion: Conversion, facts: Facts) -> list[dict[str, str]]:
    root = conversion.root
    start = bublik_timestamp(datetime.fromtimestamp(root["start_ts_utc"], timezone.utc))
    finish = bublik_timestamp(datetime.fromtimestamp(root["end_ts_utc"], timezone.utc))
    return run_metas(
        facts,
        "",
        start=start,
        cfg=run_cfg(facts, facts.ts_name),
        finish=finish,
        # As a Playwright run's: any unexpected result is a run error.
        status="ERROR" if root["err"] else "DONE",
    )


def _rows_for(conversion: Conversion):
    def rows_for(node: Node) -> list[Row] | None:
        if node["type"] != "test":
            return None
        case = conversion.cases[node["test_id"]]
        status = node["obtained"]["result"]["status"]
        name = node["name"]
        rows: list[Row] = []

        def add(level: str, entity: str, user: str, key: str, content: str) -> None:
            utc = node[f"{key}_ts_utc"]
            ts = format_bublik_timestamp(datetime.fromtimestamp(utc, timezone.utc))
            rows.append(text_row(len(rows) + 1, level, entity, user, ts, utc, content))

        add("INFO", name, "TAPI Jumps", "start", "Main test entity")
        start_text = f"{name} start"
        if case.source:
            start_text += f"\n{case.source}"
        add(status_level(status), name, "Step", "start", start_text)
        for level, user, text in case.details:
            add(level, name, user, "start", text)
        add(
            status_level(status),
            "Tester",
            "Run",
            "end",
            f"Obtained result is:\n{status}",
        )
        return rows

    return rows_for


@dataclass
class Written:
    path: Path
    tests: int
    unexpected: int


def write_bundle(
    reports: list[Report],
    facts: Facts,
    bundle_dir: Path,
    *,
    schemas: Path | None = SCHEMA_DIR,
) -> Written:
    """Write the bundle into ``bundle_dir`` (replacing it), validated, ``.done`` last."""
    conversion = convert(reports, facts)
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True)
    write_json_logs(
        conversion.root, bundle_dir / "json", rows_for=_rows_for(conversion)
    )
    _strip_private(conversion.root)
    root = conversion.root
    _write(
        bundle_dir / "meta_data.json",
        {"version": 1, "metas": metas(conversion, facts)},
    )
    _write(
        bundle_dir / "bublik.json",
        {
            "plan": conversion.plan,
            "iters": [root],
            "tags": run_tags(facts, ""),
            "start_ts": root["start_ts"],
            "start_ts_utc": root["start_ts_utc"],
            "end_ts": root["end_ts"],
            "end_ts_utc": root["end_ts_utc"],
        },
    )
    if schemas is not None:
        run_log_schema = schemas / "run_log.json"
        meta_data_schema = schemas / "meta_data.json"
        validate_run_log(
            bundle_dir / "bublik.json",
            run_log_schema,
            load_run_log_validator(run_log_schema),
        )
        validate_meta_data(
            bundle_dir / "meta_data.json",
            meta_data_schema,
            load_meta_data_validator(meta_data_schema),
        )
    (bundle_dir / RUN_COMPLETE_FILE).write_text("")
    tests = conversion.tests()
    return Written(
        path=bundle_dir,
        tests=len(tests),
        unexpected=sum(1 for node in tests if node["err"]),
    )
