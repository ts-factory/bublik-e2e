"""``+live`` runs: planned, generated with their live files, never seeded."""

from __future__ import annotations

import io
import json
from pathlib import Path
import re
import tarfile
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from cli import app
from core import importer
from core.common import CliError
from core.discovery import discover_fixtures
from core.manifest_models import Manifest
from core.planning import parse_day_entry
from core.raw_log import read_records
from core.trackers import project_trackers

runner = CliRunner()
ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
UPLOADS = {
    "name": "E2E Uploads",
    "uri": ["s3://bublik-e2e-logs/uploads/"],
    "storage": {"type": "s3", "upload": True},
}


def test_parse_day_entry_supports_the_live_marker() -> None:
    _, specs = parse_day_entry(
        "2026-04-21:basic.ok+live=1,net-drv-ts.nok-warning@warn+live=2,ok+ui=1,"
        "net-drv-ts.ok+only(basic/rss)+live=1"
    )
    assert specs == [
        ("basic", "ok", None, None, 1, "live", None),
        ("net-drv-ts", "nok-warning", "warn", None, 2, "live", None),
        (None, "ok", None, None, 1, "ui", None),
        ("net-drv-ts", "ok", None, None, 1, "live", ("basic", "rss")),
    ]


def test_project_logs_bases_follow_the_fixtures() -> None:
    fixtures = discover_fixtures()
    projects = project_trackers(fixtures, {}, {"basic": [UPLOADS]})
    by_name = {project["name"]: project for project in projects}
    assert by_name[fixtures["basic"].project]["logsBases"] == [UPLOADS]
    assert by_name[fixtures["net-drv-ts"].project]["logsBases"] == []
    with pytest.raises(CliError, match="unknown fixture"):
        project_trackers(fixtures, {}, {"nope": [UPLOADS]})


def write_plan(tmp_path: Path) -> Path:
    plan = tmp_path / "plan.yaml"
    plan.write_text(
        """
version: 1
fixtures:
  basic:
    logsBases:
      - name: E2E Uploads
        uri: ["s3://bublik-e2e-logs/uploads/"]
        storage: {type: s3, upload: true}
days:
  2026-04-22:
    - basic.ok=1
    - basic.nok-error+live=1
    - net-drv-ts.ok+live=1
"""
    )
    return plan


def schema_args(tmp_path: Path) -> list[str]:
    schema = tmp_path / "schema.json"
    schema.write_text(
        json.dumps({"$schema": "http://json-schema.org/draft-07/schema#"})
    )
    return ["--run-log-schema", str(schema), "--meta-data-schema", str(schema)]


def test_generate_writes_the_live_files_of_live_runs(tmp_path: Path) -> None:
    publish = tmp_path / "logs" / "e2e"
    manifest_path = tmp_path / "manifest.json"
    result = runner.invoke(
        app,
        [
            "generate",
            "--plan",
            str(write_plan(tmp_path)),
            "--publish-dir",
            str(publish),
            "--manifest",
            str(manifest_path),
            "--url",
            "http://host:42000",
            *schema_args(tmp_path),
        ],
    )
    assert result.exit_code == 0, ANSI_RE.sub("", result.output)
    manifest = json.loads(manifest_path.read_text())
    Manifest.model_validate(manifest)
    bundles = {bundle["id"]: bundle for bundle in manifest["bundles"]}
    seeded = bundles["basic-2026-04-22-ok-001"]
    assert seeded["importVia"] == "api" and "live" not in seeded
    assert (publish / seeded["id"] / ".done").is_file()

    upload = bundles["basic-2026-04-22-nok-error-002"]
    source = bundles["net-drv-ts-2026-04-22-ok-003"]
    assert upload["importVia"] == source["importVia"] == "live"
    assert upload["live"]["finalPath"] == "upload"
    assert source["live"]["finalPath"] == "source"

    live = upload["live"]
    run_dir = publish.resolve() / ".live" / upload["id"]
    assert live["rawLog"] == str(run_dir / "log.raw")
    assert live["steps"] == str(run_dir / "steps.json")
    assert live["metaData"] == str(run_dir / "meta_data.json")
    assert live["bundle"] == str(run_dir / "bundle.tar")
    assert live["bundleDir"] == str(publish.resolve() / upload["id"])
    assert live["publishDir"] == str(publish.resolve())
    assert live["sourceBase"] == "http://host:42000/logs/e2e/"
    assert upload["importUrl"] == live["sourceBase"] + upload["id"]
    assert live["project"] == upload["project"]

    # The finished bundle stays served, but is not marked complete.
    bundle_dir = Path(live["bundleDir"])
    assert (bundle_dir / "bublik.json").is_file()
    assert not (bundle_dir / ".done").exists()

    raw = Path(live["rawLog"]).read_bytes()
    steps = json.loads(Path(live["steps"]).read_text())
    assert live["size"] == len(raw) == steps["size"]
    assert live["tests"] == len(steps["tests"])
    assert list(read_records(raw))[-1].end == len(raw)

    # Started: RUNNING and no finish. Finished (tar, bundle dir): as generated.
    started = json.loads(Path(live["metaData"]).read_text())
    metas = {meta["name"]: meta["value"] for meta in started["metas"]}
    assert metas["RUN_STATUS"] == "RUNNING" and "FINISH_TIMESTAMP" not in metas
    assert metas["START_TIMESTAMP"] == live["startTimestamp"]

    with tarfile.open(live["bundle"]) as tar:
        names = tar.getnames()
        assert names[:2] == ["meta_data.json", "bublik.json"]
        assert all(n.startswith("json/") for n in names[2:]) and len(names) > 2
        final = json.load(tar.extractfile("meta_data.json"))
    assert final == json.loads((bundle_dir / "meta_data.json").read_text())
    final_metas = {meta["name"]: meta["value"] for meta in final["metas"]}
    assert final_metas["RUN_STATUS"] != "RUNNING" and "FINISH_TIMESTAMP" in final_metas
    assert final_metas["START_TIMESTAMP"] == live["startTimestamp"]

    projects = {project["name"]: project for project in manifest["projects"]}
    assert projects[upload["project"]]["logsBases"][0]["storage"]["upload"] is True
    assert projects[source["project"]]["logsBases"] == []


def test_a_same_length_start_timestamp_swap_keeps_the_tar_valid(
    tmp_path: Path,
) -> None:
    """What the Playwright suite does to make a run of its own (contract §3)."""
    from core.live_files import write_bundle_tar

    bundle = tmp_path / "bundle"
    (bundle / "json").mkdir(parents=True)
    old = "2026-04-22T12:13:36.046000+03:00"
    new = "2026-04-22T12:59:01.000000+03:00"
    meta = {"version": 1, "metas": [{"name": "START_TIMESTAMP", "value": old}]}
    (bundle / "meta_data.json").write_text(json.dumps(meta))
    (bundle / "bublik.json").write_text("{}")
    (bundle / "json" / "node_id1.json").write_text("{}")
    data = write_bundle_tar(bundle, tmp_path / "bundle.tar").read_bytes()
    swapped = data.replace(old.encode(), new.encode())
    with tarfile.open(fileobj=io.BytesIO(swapped)) as tar:
        got = json.load(tar.extractfile("meta_data.json"))
        assert tar.getnames() == ["meta_data.json", "bublik.json", "json/node_id1.json"]
    assert got["metas"][0]["value"] == new
    # Deterministic: the same bundle packs the same bytes.
    assert write_bundle_tar(bundle, tmp_path / "again.tar").read_bytes() == data


def test_import_leaves_live_bundles_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = {
        "bundles": [
            {"id": f"run-{i}", "importUrl": f"http://host/logs/run-{i}/"}
            for i in range(3)
        ]
    }
    manifest["bundles"][1]["importVia"] = "live"
    monkeypatch.setattr(importer, "login", lambda *a, **k: None)
    looked_up: list[str] = []
    monkeypatch.setattr(
        importer,
        "find_existing_run_id",
        lambda base, url, jar=None: looked_up.append(url) or None,
    )
    scheduled: list[str] = []
    monkeypatch.setattr(
        importer, "schedule_import", lambda b, url, j: scheduled.append(url) or 7
    )
    monkeypatch.setattr(
        importer,
        "persist_imported_runs",
        lambda path, m, base, jobs, timeout: {},
    )
    args = SimpleNamespace(
        url="http://host",
        env_file=None,
        email="a@b.c",
        password="x",
        setup_projects=False,
        timeout=5,
        include_ui=True,
    )
    importer.import_via_api(args, manifest, tmp_path / "manifest.json")
    live_url = manifest["bundles"][1]["importUrl"]
    assert live_url not in scheduled and live_url not in looked_up
    assert len(scheduled) == 2
    assert manifest["bundles"][1]["runId"] is None


def test_setup_projects_appends_the_plan_logs_bases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str, object]] = []

    def fake_curl(url: str, *, method: str = "GET", payload=None, cookie_jar=None):
        calls.append((method, url, payload))
        if url.endswith("/projects/") and method == "GET":
            return [{"name": "p1", "id": 1}, {"name": "p2", "id": 2}]
        if url.endswith("/config/") and method == "GET":
            return []
        return {"id": len(calls)}

    monkeypatch.setattr(importer, "curl_json", fake_curl)
    manifest = {
        "bundles": [{"project": "p1"}, {"project": "p2"}],
        "projects": [
            {"name": "p1", "fixtures": ["a"], "trackers": [], "logsBases": [UPLOADS]},
            {"name": "p2", "fixtures": ["b"], "trackers": []},
        ],
    }
    importer.ensure_api_projects(manifest, "http://host", Path("jar"))
    references = {
        payload["project"]: payload["content"]["LOGS_BASES"]
        for method, url, payload in calls
        if method == "POST" and isinstance(payload, dict)
        and payload.get("name") == "references"
    }  # fmt: skip
    assert references[1] == [
        {"uri": ["http://host/logs/"], "name": "Local Logs Base"},
        UPLOADS,
    ]
    assert references[2] == [{"uri": ["http://host/logs/"], "name": "Local Logs Base"}]


def test_plan_command_counts_live_runs(tmp_path: Path) -> None:
    result = runner.invoke(app, ["plan", "--plan", str(write_plan(tmp_path))])
    output = ANSI_RE.sub("", result.output)
    assert result.exit_code == 0, output
    assert "3 runs" in output and "2 fed live" in output
