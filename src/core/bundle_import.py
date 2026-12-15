"""Import one published bundle into a Bublik instance through its API."""

from __future__ import annotations

import json
import shutil
import subprocess
import tarfile
import tempfile
import time as time_module
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from core.common import CliError, normalize_url
from core.importer import (
    curl_json,
    find_existing_run_id,
    login,
    meta_config,
    per_conf_config,
    schedule_import,
    upsert_config,
)
from core.settings import Settings

LOGS_BASE_NAME = "Published runs"


def ensure_project(base_url: str, cookie_jar: Path, name: str, create: bool) -> int:
    projects = curl_json(f"{base_url}/api/v2/projects/", cookie_jar=cookie_jar)
    for project in projects or []:
        if project.get("name") == name:
            return int(project["id"])
    if not create:
        raise CliError(
            f"project {name!r} does not exist in {base_url}; "
            "pass --setup-project to create it"
        )
    created = curl_json(
        f"{base_url}/api/v2/projects/",
        method="POST",
        payload={"name": name},
        cookie_jar=cookie_jar,
    )
    return int(created["id"])


def merged_references(
    current: dict[str, Any],
    logs_bases: Iterable[str],
    revisions: dict[str, dict[str, str]],
) -> dict[str, Any]:
    """``current`` with the logs bases and revision links added; nothing removed.

    A base no entry has yet gets an entry of its own, ``LOGS_BASE_NAME`` and
    then numbered: Bublik takes an entry's URIs for mirrors of one place and
    links each run under it to the last. A ``LOGS_BASE_NAME`` listing several,
    as earlier versions wrote it, is split the same way.
    """
    merged = dict(current)
    bases: list[dict[str, Any]] = []
    for base in merged.get("LOGS_BASES") or []:
        uris = base.get("uri") or []
        if base.get("name") == LOGS_BASE_NAME and len(uris) > 1:
            bases.append({**base, "uri": uris[:1]})
            bases.extend({"name": "", "uri": [uri]} for uri in uris[1:])
        else:
            bases.append(dict(base))
    for logs_base in logs_bases:
        if not any(logs_base in (base.get("uri") or []) for base in bases):
            bases.append({"name": "", "uri": [logs_base]})
    taken = {base["name"] for base in bases}
    n = 1
    for base in bases:
        if base["name"]:
            continue
        while (name := LOGS_BASE_NAME if n == 1 else f"{LOGS_BASE_NAME} {n}") in taken:
            n += 1
        base["name"] = name
        taken.add(name)
    merged["LOGS_BASES"] = bases
    if revisions:
        merged["REVISIONS"] = {**(merged.get("REVISIONS") or {}), **revisions}
    return merged


def ensure_project_configs(
    base_url: str,
    cookie_jar: Path,
    project_id: int,
    revisions: dict[str, dict[str, str]],
    logs_bases: Sequence[str] = (),
) -> None:
    """Give the project what an import into it needs, keeping what it has.

    ``references`` is merged (its issue trackers, other logs bases and revision
    links stay); ``per_conf`` and ``meta`` are written only when the project has
    none, since someone may have tuned them by hand. ``logs_bases`` are added to
    the logs bases beside the instance's own ``/logs/``: where bundles served
    elsewhere are fetched from.
    """
    configs = curl_json(f"{base_url}/api/v2/config/", cookie_jar=cookie_jar) or []

    def find(name: str) -> dict[str, Any] | None:
        return next(
            (
                config
                for config in configs
                if config.get("type") == "global"
                and config.get("name") == name
                and config.get("project") == project_id
            ),
            None,
        )

    bases = [f"{base_url}/logs/", *logs_bases]
    existing = find("references")
    current: dict[str, Any] = {}
    if existing is not None:
        detail = curl_json(
            f"{base_url}/api/v2/config/{existing['id']}/", cookie_jar=cookie_jar
        )
        current = (detail or {}).get("content") or {}
    merged = merged_references(current, bases, revisions)
    if existing is None or merged != current:
        upsert_config(
            base_url,
            cookie_jar,
            configs,
            config_type="global",
            name="references",
            description="Logs bases and revision links of published runs",
            content=merged,
            project_id=project_id,
        )
    if find("per_conf") is None:
        upsert_config(
            base_url,
            cookie_jar,
            configs,
            config_type="global",
            name="per_conf",
            description="Main project configuration",
            content=per_conf_config(),
            project_id=project_id,
        )
    existing = find("meta")
    current = meta_config()
    if existing is not None:
        detail = curl_json(
            f"{base_url}/api/v2/config/{existing['id']}/", cookie_jar=cookie_jar
        )
        current = (detail or {}).get("content") or {}
    merged = merged_meta(current)
    if existing is None or merged != current:
        # Saving it makes Bublik categorize the metas it already has again.
        upsert_config(
            base_url,
            cookie_jar,
            configs,
            config_type="global",
            name="meta",
            description="Meta categorization configuration",
            content=merged,
            project_id=project_id,
        )


#: Categories a published run's metas need; a priority of 1 to 3 makes a tag
#: one of the run's important tags.
RUN_CATEGORIES: dict[str, dict[str, Any]] = {
    "Preview": {
        "type": "tag",
        "set-comment": "The preview the run tested",
        "set-patterns": ["^preview$"],
        "set-priority": 1,
    },
}


def merged_meta(current: dict[str, Any]) -> dict[str, Any]:
    """``current`` with the run's categories it lacks; one it has stays as is."""
    return {**RUN_CATEGORIES, **current}


def wait_for_import(
    base_url: str,
    job_id: int,
    import_url: str,
    cookie_jar: Path,
    timeout: int,
    header_file: Path | None = None,
) -> int:
    expected = normalize_url(import_url)
    deadline = time_module.monotonic() + timeout
    last: Any = None
    while time_module.monotonic() < deadline:
        try:
            last = curl_json(
                f"{base_url}/api/v2/session_import/{job_id}/",
                cookie_jar=cookie_jar,
                header_file=header_file,
            )
        except CliError:
            last = None
        for task in last or []:
            if normalize_url(str(task.get("run_source_url", ""))) != expected:
                continue
            status = str(task.get("status", "")).upper()
            if status == "FAILURE":
                raise CliError(f"import of {import_url} failed: {task!r}")
            run_id = task.get("run_id")
            if status == "SUCCESS" and isinstance(run_id, int) and run_id > 0:
                return run_id
        time_module.sleep(2)
    raise CliError(
        f"import of {import_url} did not finish within {timeout}s; last: {last!r}"
    )


def import_bundle(
    settings: Settings,
    import_url: str,
    project: str,
    *,
    setup_project: bool,
    revisions: dict[str, dict[str, str]],
    timeout: int,
    logs_bases: Sequence[str] = (),
) -> int:
    """Import the bundle at ``import_url`` and return its run id.

    A bundle already imported from that URL is not imported again. With
    ``setup_project``, ``logs_bases`` join the project's logs bases.
    """
    base_url = settings.base_url
    cookie_dir = Path(tempfile.mkdtemp(prefix="bublik-e2e-bundle-"))
    cookie_jar = cookie_dir / "cookies.txt"
    try:
        login(base_url, settings, cookie_jar)
        project_id = ensure_project(base_url, cookie_jar, project, setup_project)
        if setup_project:
            ensure_project_configs(
                base_url, cookie_jar, project_id, revisions, logs_bases
            )
        existing = find_existing_run_id(base_url, import_url, cookie_jar)
        if existing is not None:
            return existing
        job_id = schedule_import(base_url, import_url, cookie_jar, project_id)
        return wait_for_import(base_url, job_id, import_url, cookie_jar, timeout)
    finally:
        shutil.rmtree(cookie_dir, ignore_errors=True)


#: How long sending a bundle may take: its videos and traces can be large.
UPLOAD_MAX_TIME = 1800


def write_tar(bundle_dir: Path, tar_path: Path) -> None:
    """A plain tar of the bundle's files, at their paths in it, as Bublik's upload takes it."""
    with tarfile.open(tar_path, "w") as tar:
        for path in sorted(bundle_dir.rglob("*")):
            if path.is_file():
                tar.add(path, arcname=path.relative_to(bundle_dir).as_posix())


def send_tar(
    base_url: str, tar_path: Path, cookie_jar: Path, header_file: Path | None
) -> dict[str, Any]:
    """POST the tar to ``importruns/upload/``; Bublik's answer: ``job_id`` and ``url``."""
    url = f"{base_url}/api/v2/importruns/upload/"
    command = [
        "curl",
        "--silent",
        "--show-error",
        "--connect-timeout",
        "10",
        "--max-time",
        str(UPLOAD_MAX_TIME),
        "--write-out",
        "\n%{http_code}",
        "--cookie",
        str(cookie_jar),
        "--form",
        f"file=@{tar_path};type=application/x-tar",
    ]
    if header_file is not None:
        command.extend(["--header", f"@{header_file}"])
    command.append(url)
    try:
        completed = subprocess.run(
            command,
            text=True,
            capture_output=True,
            check=False,
            timeout=UPLOAD_MAX_TIME + 5,
        )
    except subprocess.TimeoutExpired as exc:
        raise CliError(f"curl timed out for {url}") from exc
    if completed.returncode != 0:
        raise CliError(f"curl failed for {url}: {completed.stderr.strip()}")
    body, _, status = completed.stdout.rpartition("\n")
    if status.strip() not in {"200", "201"}:
        raise CliError(f"HTTP {status.strip()} returned by {url}: {body.strip()}")
    try:
        answer = json.loads(body)
    except json.JSONDecodeError as exc:
        raise CliError(f"invalid JSON returned by {url}") from exc
    if not isinstance(answer.get("job_id"), int) or not answer.get("url"):
        raise CliError(f"{url} did not answer a job_id and url: {answer!r}")
    return answer


def upload_bundle(
    settings: Settings, bundle_dir: Path, *, token: str | None, timeout: int
) -> int:
    """Upload the bundle to Bublik, which stores it in its S3 upload base and imports it.

    The project is the bundle's PROJECT meta; its ``references`` must have an
    upload base. With ``token`` (a personal access token) no login is made.
    Returns the run id.
    """
    base_url = settings.base_url
    work = Path(tempfile.mkdtemp(prefix="bublik-e2e-upload-"))
    cookie_jar = work / "cookies.txt"
    header_file: Path | None = None
    try:
        if token:
            header_file = work / "headers"
            header_file.touch(mode=0o600)
            header_file.write_text(f"Authorization: Bearer {token}\n", encoding="utf-8")
        else:
            login(base_url, settings, cookie_jar)
        tar_path = work / "bundle.tar"
        write_tar(bundle_dir, tar_path)
        answer = send_tar(base_url, tar_path, cookie_jar, header_file)
        return wait_for_import(
            base_url, answer["job_id"], answer["url"], cookie_jar, timeout, header_file
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)
