"""Keep training I/O local and publish recoverable runs to Drive."""

import hashlib
import json
import os
import shutil
from pathlib import Path

import torch


def config_id(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def copy_file(source, destination):
    atomic_write(destination, lambda temporary: shutil.copyfile(source, temporary))


def write_json(path, value):
    atomic_write(path, lambda temporary: temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    ))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class RunStore:
    """A run is complete once its manifest and every recorded file verify."""

    def __init__(self, local_root, drive_root, parts, config, *, sync_config=False):
        self.config = config
        self.run_id = config_id(config)
        self.local = Path(local_root).joinpath(*parts, self.run_id)
        self.drive = Path(drive_root).joinpath(*parts, self.run_id) if drive_root else None
        self.local.mkdir(parents=True, exist_ok=True)
        for folder in filter(None, (self.local, self.drive)):
            recorded = folder / "config.json"
            if recorded.exists() and read_json(recorded) != config:
                raise ValueError(f"Configuration does not match {recorded}")
        self.json("config.json", config, sync=sync_config)

    @classmethod
    def _verify_folder(cls, folder, run_id):
        marker = folder / "complete.json"
        if not marker.exists():
            return None
        manifest = read_json(marker)
        if manifest["run_id"] == run_id and all(
            (folder / name).is_file() and file_digest(folder / name) == digest
            for name, digest in manifest["files"].items()
        ):
            return manifest
        return None

    @classmethod
    def exists_complete(cls, local_root, drive_root, parts, config):
        """Check completion without creating directories or writing config files."""
        run_id = config_id(config)
        local = Path(local_root).joinpath(*parts, run_id)
        drive = Path(drive_root).joinpath(*parts, run_id) if drive_root else None
        return any(cls._verify_folder(folder, run_id) is not None for folder in filter(None, (drive, local)))

    def mirror(self, name):
        if self.drive is not None:
            copy_file(self.local / name, self.drive / name)

    def remove(self, name):
        for folder in filter(None, (self.local, self.drive)):
            (folder / name).unlink(missing_ok=True)

    def restore(self, name):
        path = self.local / name
        if not path.exists() and self.drive is not None and (self.drive / name).is_file():
            copy_file(self.drive / name, path)
        return path

    def json(self, name, value, sync=True):
        write_json(self.local / name, value)
        if sync:
            self.mirror(name)

    def tensor(self, name, value, sync=True):
        atomic_write(self.local / name, lambda temporary: torch.save(value, temporary))
        if sync:
            self.mirror(name)

    def complete(self, names):
        files = {name: file_digest(self.local / name) for name in ("config.json", *names)}
        self.mirror("config.json")
        for name in names:
            self.mirror(name)
        self.json("complete.json", {"run_id": self.run_id, "files": files}, sync=True)

    def is_complete(self):
        for folder in filter(None, (self.drive, self.local)):
            manifest = self._verify_folder(folder, self.run_id)
            if manifest is not None:
                if folder == self.local and self.drive is not None:
                    self.complete([name for name in manifest["files"] if name != "config.json"])
                return True
        return False


def load_tensors(path):
    return torch.load(path, map_location="cpu", weights_only=True)
