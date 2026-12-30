"""Saves that survive being interrupted, and that only one copy of a job can add to.

    <root>/run-000001/step-000000200.pt      the data
    <root>/run-000001/step-000000200.json    its size and SHA-256, written last
    <root>/run-000002/...

Two rules do the work:

1. A save counts only when its .json exists and matches the data. The .json is written after the
   data is safely on disk, so a save cut off halfway is simply not there. Older saves are never
   overwritten.
2. Every start of a job claims the next run number by creating its folder, which the file system
   lets exactly one process do. Each run writes only to its own folder, and readers prefer the
   highest run. If a machine drops off the network and its job is restarted elsewhere, the old copy
   can keep writing, but nothing will ever read it in place of the new copy's work.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

_RUN = re.compile(r"^run-(\d{6})$")
_STEP = re.compile(r"^step-(\d{9})\.json$")
_CHUNK = 1 << 20


class Superseded(RuntimeError):
    """A newer copy of this job has started, so this one must stop."""


class OutOfTime(RuntimeError):
    """The save could not finish before the deadline. Earlier saves are untouched."""


@dataclass(frozen=True)
class Save:
    run: int
    step: int
    path: Path
    sha256: str
    size: int
    saved_at: float

    def is_whole(self) -> bool:
        """Read the file back and compare it with what was meant to be written."""
        try:
            if self.path.stat().st_size != self.size:
                return False
            with open(self.path, "rb") as f:
                return hashlib.file_digest(f, "sha256").hexdigest() == self.sha256
        except OSError:
            return False


class SaveStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    # reading

    def runs(self) -> list[int]:
        try:
            names = os.listdir(self.root)
        except FileNotFoundError:
            return []
        return sorted(int(m[1]) for n in names if (m := _RUN.match(n)))

    def saves(self, run: int) -> list[Save]:
        """Saves of one run that were finished, oldest first. Their contents aren't checked here."""
        folder = self._folder(run)
        found = []
        try:
            names = sorted(os.listdir(folder))
        except FileNotFoundError:
            return []
        for name in names:
            if not (m := _STEP.match(name)):
                continue
            try:
                meta = json.loads((folder / name).read_text())
                found.append(
                    Save(
                        run=run,
                        step=int(m[1]),
                        path=folder / f"step-{m[1]}.pt",
                        sha256=meta["sha256"],
                        size=meta["size"],
                        saved_at=meta["saved_at"],
                    )
                )
            except (OSError, ValueError, KeyError):
                continue
        return found

    def newest_good(self, is_whole: Callable[[Save], bool] = Save.is_whole) -> Save | None:
        for run in reversed(self.runs()):
            for save in reversed(self.saves(run)):
                if is_whole(save):
                    return save
        return None

    # writing

    def claim(self) -> int:
        """Become the newest copy of this job. Exactly one process can win each number."""
        self.root.mkdir(parents=True, exist_ok=True)
        while True:
            run = max(self.runs(), default=0) + 1
            try:
                self._folder(run).mkdir()
                (self._folder(run) / "started").touch()  # its time says when this copy began
                _sync_folder(self.root)
                return run
            except FileExistsError:
                continue

    def check_current(self, run: int) -> None:
        newest = max(self.runs(), default=0)
        if newest > run:
            raise Superseded(f"run {newest} has started, so run {run} is stopping")

    def write(
        self,
        run: int,
        step: int,
        data: bytes | memoryview,
        deadline: float | None = None,
        keep: int = 2,
    ) -> Save:
        """Write a save, read it back, and only then mark it finished.

        `deadline` is a time.monotonic() value. Past it, the attempt is dropped. `keep` is at least
        2 because a restarting copy may be reading the newest save while this one finishes its last.
        """
        if keep < 2:
            raise ValueError("keep must be at least 2")
        self.check_current(run)
        folder = self._folder(run)
        path = folder / f"step-{step:09d}.pt"
        digest = hashlib.sha256(data).hexdigest()
        part = path.with_suffix(".pt.part")
        view = memoryview(data)
        try:
            with open(part, "wb") as f:
                for at in range(0, len(view), _CHUNK):
                    _check_deadline(deadline)
                    f.write(view[at : at + _CHUNK])
                f.flush()
                os.fsync(f.fileno())
        except FileNotFoundError:
            raise Superseded(f"run {run} was tidied away by a newer run") from None
        os.replace(part, path)
        save = Save(run, step, path, digest, len(view), time.time())
        _check_deadline(deadline)
        if not save.is_whole():
            raise OSError(f"{path} did not read back as written")
        meta = {"sha256": save.sha256, "size": save.size, "saved_at": save.saved_at}
        note = path.with_suffix(".json.part")
        with open(note, "w") as f:
            json.dump(meta, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(note, path.with_suffix(".json"))
        _sync_folder(folder)
        self._tidy(run, keep)
        return save

    def _tidy(self, run: int, keep: int) -> None:
        """Runs only after a good save, so there is always something newer than what goes."""
        for old in self.saves(run)[:-keep]:
            old.path.with_suffix(".json").unlink(missing_ok=True)
            old.path.unlink(missing_ok=True)
        if len(self.saves(run)) >= keep:
            for older in self.runs():
                # Keep the numbered folder itself out of reach of reuse: numbers only ever go up,
                # because the current run's folder is never removed.
                if older < run:
                    shutil.rmtree(self._folder(older), ignore_errors=True)

    def _folder(self, run: int) -> Path:
        return self.root / f"run-{run:06d}"


def _check_deadline(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() > deadline:
        raise OutOfTime("ran out of time while saving")


def _sync_folder(folder: Path) -> None:
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
