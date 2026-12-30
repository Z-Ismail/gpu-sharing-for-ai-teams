"""The usual way to save: one file, overwritten each time. Here only to compare against."""

import os
import signal
import sys
import time

import torch


class PlainTraining:
    def __init__(self, folder, model, optimizer, *, save_every_s, stop_limit_s, on_event):
        self.path = f"{folder}/checkpoint.pt"
        self.model, self.optimizer, self.on_event = model, optimizer, on_event
        self.save_every_s, self.step, self.stop = save_every_s, 0, False
        if os.path.exists(self.path):
            state = torch.load(self.path)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["random"])
            self.step = state["step"]
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "stop", True))
        self.last = time.monotonic()

    def steps(self, total):
        self.on_event("start", self.step)
        while self.step < total:
            if self.stop:
                self.save()
                sys.exit(143)
            yield self.step
            self.step += 1
            self.on_event("step", self.step)
            if time.monotonic() - self.last >= self.save_every_s:
                self.save()
        self.save()

    def save(self):
        state = {
            "step": self.step,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "random": torch.get_rng_state(),
        }
        marker = self.path + ".writing"  # only so the test can tell when a save is under way
        open(marker, "w").close()
        torch.save(state, self.path)
        os.unlink(marker)
        self.last = time.monotonic()
        self.on_event("saved", self.step)
