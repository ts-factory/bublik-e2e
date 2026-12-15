from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from cli import app
from core.common import CliError
from core.junit_bundle import convert, metas, parse_report, read_report, write_bundle
from core.playwright_bundle import Facts, facts_from_env

FIXTURE = Path(__file__).parent / "fixtures" / "junit"
ENV = {
    "PREVIEW_NAME": "chat",
    "PREVIEW_FQDN": "https://chat.bublik.example",
    "PREVIEW_DEPLOYMENT": "42",
    "APP": "bublik",
    "JOB_RUN_URL": "http://preview.local/check-runs/7",
    "PREVIEW_SOURCE_UI_SHA": "879fe337c333bd4c2c2794d8e59000e483eb499e",
    "PREVIEW_SOURCE_UI_REPOSITORY": "https://github.com/ts-factory/bublik-ui.git",
}


def facts(ts_name: str = "unit") -> Facts:
    out = facts_from_env(ENV, "")
    out.ts_name = ts_name
    return out


def report(name: str, file: str | None = None):
    return read_report(name, FIXTURE / f"{file or name}.xml")


def walk(node: dict[str, Any]) -> Iterator[dict[str, Any]]:
    yield node
    for child in node["iters"]:
        yield from walk(child)


def outline(node: dict[str, Any], depth: int = 0) -> list[str]:
    line = f"{'  ' * depth}{node['type']} {node['name']}"
    if node["params"]:
        line += f" {node['params']}"
    if node["type"] == "test":
        line += f" {node['obtained']['result']['status']}"
    lines = [line]
    for child in node["iters"]:
        lines.extend(outline(child, depth + 1))
    return lines


def by_name(root: dict[str, Any], name: str) -> dict[str, Any]:
    return next(node for node in walk(root) if node["name"] == name)


def result(node: dict[str, Any]) -> tuple[str, str, list[str]]:
    obtained = node["obtained"]["result"]
    return obtained["status"], node["err"], obtained.get("verdicts", [])


def test_pytest_tests_sit_in_their_modules_and_classes() -> None:
    root = convert([report("pytest")], facts()).root
    assert outline(root) == [
        "pkg unit",
        "  pkg pytest",
        "    pkg tests",
        "      pkg test_a",
        "        test test_top_level PASSED",
        "        pkg TestThings",
        "          test test_fails FAILED",
        "          test test_skipped SKIPPED",
        "    pkg mcp",
        "      pkg tests",
        "        pkg test_b",
        "          test test_errors FAILED",
        "          test test_param {'param': '1'} PASSED",
        "          test test_param {'param': '2'} FAILED",
    ]
    assert result(by_name(root, "test_fails")) == (
        "FAILED",
        "Unexpected test result(s)",
        ["AssertionError: 1 != 2"],
    )
    assert result(by_name(root, "test_errors")) == (
        "FAILED",
        "Unexpected test result(s)",
        ['error: failed on setup with "RuntimeError: fixture broke"'],
    )
    assert result(by_name(root, "test_skipped")) == ("SKIPPED", "", ["not today"])
    assert root["err"] == "Unexpected test result(s)"
    assert root["obtained"]["result"]["status"] == "FAILED"


def test_jest_tests_sit_in_their_files_and_describes() -> None:
    root = convert([report("jest")], facts()).root
    assert outline(root) == [
        "pkg unit",
        "  pkg jest",
        "    pkg shared",
        "      pkg hooks",
        "        pkg src",
        "          pkg a",
        "            test top level passes PASSED",
        "            pkg outer",
        "              pkg inner",
        "                test fails FAILED",
        "              test skipped one SKIPPED",
        "    pkg bublik",
        "      pkg config",
        "        pkg src",
        "          pkg b",
        "            pkg config",
        "              test reads the defaults PASSED",
    ]
    # No message attribute: the body's first line is the verdict.
    assert result(by_name(root, "fails"))[2] == [
        "Error: expect(received).toBe(expected) // Object.is equality"
    ]


def test_vitest_and_node_tests_sit_in_their_describes() -> None:
    root = convert([report("vitest"), report("node-test", "node")], facts()).root
    assert outline(root) == [
        "pkg unit",
        "  pkg vitest",
        "    pkg a",
        "      test top level passes PASSED",
        "      pkg outer",
        "        pkg inner",
        "          test fails FAILED",
        "        test skipped one SKIPPED",
        "        test logs PASSED",
        "  pkg node-test",
        "    test top level passes PASSED",
        "    pkg outer",
        "      pkg inner",
        "        test fails FAILED",
        "      test skipped one SKIPPED",
    ]
    node_skip = list(walk(root["iters"][1]))[-1]
    # node --test's message="true" is no verdict.
    assert result(node_skip) == ("SKIPPED", "", [])


def test_node_24_tests_sit_in_their_files_and_describes() -> None:
    root = convert([report("node-test", "node24")], facts()).root
    assert outline(root) == [
        "pkg unit",
        "  pkg node-test",
        "    pkg classification",
        "      test file FAILED",
        "    pkg latest-read",
        "      pkg latestRead",
        "        test reads once per key PASSED",
        "        pkg failures",
        "          test a failed read is tried again PASSED",
        "    pkg lone-result",
        "      test top level passes PASSED",
    ]


def test_siblings_are_laid_end_to_end_from_the_suite_timestamp() -> None:
    root = convert([report("pytest")], facts()).root
    tests = [node for node in walk(root) if node["type"] == "test"]
    # 2026-10-30T23:07:03.815+03:00
    assert tests[0]["start_ts_utc"] == pytest.approx(1793390823.815, abs=0.001)
    assert tests[0]["end_ts_utc"] - tests[0]["start_ts_utc"] == pytest.approx(
        0.25, abs=0.001
    )
    assert tests[1]["start_ts_utc"] == pytest.approx(tests[0]["end_ts_utc"], abs=0.001)
    for before, after in zip(tests, tests[1:]):
        assert after["start_ts_utc"] >= before["end_ts_utc"]
    assert [node["tin"] for node in tests] == list(range(len(tests)))
    nodes = list(walk(root))
    assert [node["test_id"] for node in nodes] == list(range(1, len(nodes) + 1))


def test_a_report_that_gave_nothing_is_a_failed_test(tmp_path: Path) -> None:
    broken = tmp_path / "broken.xml"
    broken.write_text("<testsuites><testcase")
    reports = [
        report("vitest"),
        read_report("jest", tmp_path / "missing.xml"),
        read_report("pytest", broken),
    ]
    root = convert(reports, facts()).root
    jest = by_name(root, "jest")
    status, err, verdicts = result(jest["iters"][0])
    assert (jest["iters"][0]["name"], status, err) == (
        "results",
        "FAILED",
        "Unexpected test result(s)",
    )
    assert verdicts[0].startswith("no results: cannot read")
    assert result(by_name(root, "pytest")["iters"][0])[2][0].startswith(
        "no results: not JUnit XML"
    )


def test_no_test_at_all_is_an_error() -> None:
    with pytest.raises(CliError, match="no test"):
        convert([parse_report("jest", "<testsuites/>")], facts())


def test_metas_carry_the_preview_and_no_browser() -> None:
    conversion = convert([report("vitest")], facts("bublik-ui-unit"))
    items = {
        item["name"]: item["value"]
        for item in metas(conversion, facts("bublik-ui-unit"))
    }
    assert items["TS_NAME"] == "bublik-ui-unit"
    assert items["CFG"] == "chat"
    assert items["PREVIEW"] == "chat"
    assert items["RUN_STATUS"] == "ERROR"
    assert items["UI_REV"] == ENV["PREVIEW_SOURCE_UI_SHA"]
    assert "BROWSER" not in items and "BROWSERS" not in items


def test_bundle_is_valid_and_logs_show_the_failure(tmp_path: Path) -> None:
    written = write_bundle(
        [report("pytest"), report("vitest")], facts(), tmp_path / "bundle"
    )
    assert (written.tests, written.unexpected) == (10, 4)
    bundle = written.path
    assert (bundle / ".done").exists()
    run = json.loads((bundle / "bublik.json").read_text())
    assert "browser" not in run["tags"] and run["tags"]["preview"] == "chat"
    test_id = by_name(run["iters"][0], "test_fails")["test_id"]
    log = json.loads((bundle / "json" / f"node_id{test_id}.json").read_text())
    rows = log["root"][0]["content"][-1]["data"]
    texts = [(row["user_name"], row["log_content"][0]["content"]) for row in rows]
    assert texts[1] == ("Step", "test_fails start\nbublik.tests.test_a.TestThings")
    assert texts[2][0] == "Verdict" and "E       AssertionError: 1 != 2" in texts[2][1]
    assert texts[3] == ("stdout", "hello from stdout")
    assert texts[-1] == ("Run", "Obtained result is:\nFAILED")


def test_cli_writes_the_bundle(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "junit",
            "--results",
            f"jest={FIXTURE / 'jest.xml'}",
            "--results",
            f"node-test={FIXTURE / 'node.xml'}",
            "--publish-dir",
            str(tmp_path),
            "--bundle-id",
            "unit-1",
            "--ts-name",
            "bublik-ui-unit",
        ],
        env=ENV,
    )
    assert result.exit_code == 0, result.output
    assert "7 tests, 2 unexpected" in result.output
    meta = json.loads((tmp_path / "unit-1" / "meta_data.json").read_text())
    assert {"name": "TS_NAME", "value": "bublik-ui-unit"} in meta["metas"]


def test_cli_refuses_results_without_a_name(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "junit",
            "--results",
            str(FIXTURE / "jest.xml"),
            "--publish-dir",
            str(tmp_path),
            "--bundle-id",
            "unit-1",
        ],
    )
    assert result.exit_code == 1
    assert "expected NAME=FILE" in result.output
