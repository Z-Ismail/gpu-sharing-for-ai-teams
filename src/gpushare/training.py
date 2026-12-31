"""Makes a PyTorch training loop safe to stop at any moment.

    run = SafeTraining("/saves/my-job", model, optimizer, save_every_s=600, stop_limit_s=30)
    for step in run.steps(total=10_000):
        loss = train_one_step(step)

When Kubernetes asks the job to stop, it finishes the current step, saves, checks the save and
leaves. Restarting it carries on from the newest good save, with the random numbers where they were.
"""

from __future__ import annotations

import io
import logging
import random
import signal
import sys
import time
from collections.abc import Callable, Iterator

import numpy as np
import torch

from .saves import OutOfTime, SaveStore, Superseded

log = logging.getLogger("gpushare")

# Kubernetes reports a container ended by SIGTERM as 143, so use the same code for a planned stop.
STOPPED = 143


class SafeTraining:
    def __init__(
        self,
        folder: str,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        save_every_s: float = 600,
        stop_limit_s: float = 30,
        on_event: Callable[[str, int], None] = lambda name, step: None,
    ):
        self.store = SaveStore(folder)
        self.model, self.optimizer = model, optimizer
        self.save_every_s, self.stop_limit_s = save_every_s, stop_limit_s
        self.on_event = on_event
        self._stop_by: float | None = None
        signal.signal(signal.SIGTERM, self._asked_to_stop)
        # Claim first, then read: any save finished after this point belongs to an older copy.
        self.run = self.store.claim()
        self.step = self._restore()
        self._last_save = time.monotonic()

    def steps(self, total: int) -> Iterator[int]:
        self.on_event("start", self.step)
        log.info("start %d of this job, from step %d", self.run, self.step)
        try:
            while self.step < total:
                self._stop_if_asked()
                yield self.step
                self.step += 1
                self.on_event("step", self.step)
                if time.monotonic() - self._last_save >= self.save_every_s:
                    self.save()
            self.save()
        except Superseded as e:
            log.warning("%s", e)
            self.on_event("superseded", self.step)
            sys.exit(0)

    def save(self, deadline: float | None = None) -> None:
        out = io.BytesIO()
        torch.save(
            {
                "step": self.step,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "random": {
                    "python": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                },
            },
            out,
        )
        self.store.write(self.run, self.step, out.getbuffer(), deadline)
        self._last_save = time.monotonic()
        self.on_event("saved", self.step)
        log.info("saved step %d, read back and checked", self.step)

    def _restore(self) -> int:
        save = self.store.newest_good()
        if save is None:
            return 0
        # weights_only is off because the saved random state isn't a tensor. The file comes from
        # this job's own folder and has just matched its checksum.
        state = torch.load(save.path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        random.setstate(state["random"]["python"])
        np.random.set_state(state["random"]["numpy"])
        torch.set_rng_state(state["random"]["torch"])
        if state["random"]["cuda"]:
            torch.cuda.set_rng_state_all(state["random"]["cuda"])
        return state["step"]

    def _asked_to_stop(self, *_) -> None:
        if self._stop_by is None:
            self._stop_by = time.monotonic() + self.stop_limit_s

    def _stop_if_asked(self) -> None:
        if self._stop_by is None:
            return
        self.on_event("asked_to_stop", self.step)
        log.info("asked to stop at step %d, saving first", self.step)
        try:
            self.save(self._stop_by)
        except OutOfTime:
            log.warning("no time to finish this save, the previous one stands")
            self.on_event("out_of_time", self.step)
        sys.exit(STOPPED)
