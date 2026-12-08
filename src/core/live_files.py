"""The files of a live run: what an engine host has while a TE run goes on.

For a generated bundle, a live run is four files, written side by side:

* ``log.raw`` and ``steps.json`` (:mod:`core.raw_log`): the raw log the
  uploader sends, and where each node starts and ends in it;
* ``meta_data.json``: the metas posted when the run starts. TE's listener
  sends them before the run has a result, so ``RUN_STATUS`` is ``RUNNING`` and
  there is no ``FINISH_TIMESTAMP``;
* ``bundle.tar``: the finished run as ``POST importruns/upload/`` takes a
  bundle with ready-made pages (``meta_data.json``, ``bublik.json``,
  ``json/``, ``attachments/``), for the final publish.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
from pathlib import Path
import tarfile
from typing import Any

from core.bundle import get_meta_value, upsert_meta
from core.common import CliError, read_json
from core.raw_log import RAW_LOG_FILE, STEPS_FILE, write_raw_log

META_DATA_FILE = "meta_data.json"
BUNDLE_TAR_FILE = "bundle.tar"
# What importruns/upload/ accepts in a bundle besides bublik.json.
BUNDLE_DIRS = ("json", "attachments")


@dataclass(frozen=True)
class LiveFiles:
    raw_log: Path
    steps: Path
    meta_data: Path
    bundle: Path

    def read_steps(self) -> dict[str, Any]:
        return read_json(self.steps)


def live_meta_data(meta: dict[str, Any]) -> dict[str, Any]:
    """The metas of a run that has started and not finished."""
    metas = [dict(item) for item in meta.get("metas", [])]
    upsert_meta(metas, "RUN_STATUS", "RUNNING")
    metas = [item for item in metas if item.get("name") != "FINISH_TIMESTAMP"]
    return {"version": meta.get("version", 1), "metas": metas}


def start_timestamp(meta: dict[str, Any]) -> str:
    value = get_meta_value(meta.get("metas", []), "START_TIMESTAMP")
    if not value:
        raise CliError("meta_data.json has no START_TIMESTAMP")
    return value


def _tar_add(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = 0o644
    tar.addfile(info, io.BytesIO(data))


def write_bundle_tar(bundle_dir: Path, path: Path) -> Path:
    """Pack ``bundle_dir`` the way ``importruns/upload/`` takes a bundle.

    ``meta_data.json`` comes first and the archive is uncompressed, so a test
    can give the run a ``START_TIMESTAMP`` of its own by replacing the string
    in place (a same-length change keeps a tar valid). Members are sorted and
    carry no owner or time, so the same bundle always packs the same bytes.
    ``.done`` is left out: the storage writes its own.
    """
    for required in (META_DATA_FILE, "bublik.json"):
        if not (bundle_dir / required).is_file():
            raise CliError(f"bundle {bundle_dir} has no {required}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w", format=tarfile.USTAR_FORMAT) as tar:
        _tar_add(tar, META_DATA_FILE, (bundle_dir / META_DATA_FILE).read_bytes())
        _tar_add(tar, "bublik.json", (bundle_dir / "bublik.json").read_bytes())
        for top in BUNDLE_DIRS:
            for file in sorted((bundle_dir / top).rglob("*")):
                if file.is_file():
                    _tar_add(
                        tar, file.relative_to(bundle_dir).as_posix(), file.read_bytes()
                    )
    return path


def write_live_files(bundle_dir: Path, output_dir: Path) -> LiveFiles:
    """Write the live files of ``bundle_dir`` into ``output_dir``."""
    raw_log, steps = write_raw_log(bundle_dir, output_dir)
    meta = read_json(bundle_dir / META_DATA_FILE)
    meta_path = output_dir / META_DATA_FILE
    meta_path.write_text(
        json.dumps(live_meta_data(meta), indent=2) + "\n", encoding="utf-8"
    )
    bundle = write_bundle_tar(bundle_dir, output_dir / BUNDLE_TAR_FILE)
    return LiveFiles(raw_log=raw_log, steps=steps, meta_data=meta_path, bundle=bundle)


def live_files_in(output_dir: Path) -> LiveFiles:
    return LiveFiles(
        raw_log=output_dir / RAW_LOG_FILE,
        steps=output_dir / STEPS_FILE,
        meta_data=output_dir / META_DATA_FILE,
        bundle=output_dir / BUNDLE_TAR_FILE,
    )
