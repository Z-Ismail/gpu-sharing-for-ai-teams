"""A small language model that learns to add, trained on the CPU.

Small enough to run dozens at once, but a real PyTorch job: a transformer with dropout, so the
result depends on every random number being restored correctly after an interruption.
"""

import hashlib
import json
import logging
import os
import time

import torch
from plain import PlainTraining
from torch import nn

from gpushare.training import SafeTraining

E = os.environ
NAME, FOLDER = E.get("JOB_NAME", "demo"), E.get("SAVES", "/saves")
STEPS = int(E.get("STEPS", "400"))
PAUSE = float(E.get("PAUSE", "0"))  # stands in for the bigger model's slower steps
EXTRA_MB = float(E.get("EXTRA_MB", "0"))  # stands in for the bigger model's larger saves
DIGITS, LETTERS = 2, "0123456789+="

logging.basicConfig(format="%(message)s", level=logging.INFO)
os.makedirs(f"{FOLDER}/{NAME}", exist_ok=True)
events = open(f"{FOLDER}/{NAME}/events.jsonl", "a", buffering=1)  # noqa: SIM115


def record(event: str, step: int, **more) -> None:
    line = {"t": time.time(), "job": NAME, "pid": E.get("HOSTNAME", os.getpid())}
    events.write(json.dumps({**line, "event": event, "step": step, **more}) + "\n")


class Adder(nn.Module):
    def __init__(self, width=48, length=3 * DIGITS + 3):
        super().__init__()
        self.letters = nn.Embedding(len(LETTERS), width)
        self.places = nn.Embedding(length, width)
        layer = nn.TransformerEncoderLayer(width, 4, width * 4, dropout=0.1, batch_first=True)
        self.layers = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out = nn.Linear(width, len(LETTERS))
        self.register_buffer("mask", nn.Transformer.generate_square_subsequent_mask(length))
        self.register_buffer("ballast", torch.zeros(int(EXTRA_MB * 2**20 / 4)))

    def forward(self, x):
        n = x.shape[1]
        h = self.letters(x) + self.places(torch.arange(n))
        return self.out(self.layers(h, mask=self.mask[:n, :n], is_causal=True))


def batch(size=64):
    a, b = torch.randint(0, 10**DIGITS, (2, size))
    text = [
        f"{x:0{DIGITS}}+{y:0{DIGITS}}={x + y:0{DIGITS + 1}}"
        for x, y in zip(a.tolist(), b.tolist(), strict=True)
    ]
    t = torch.tensor([[LETTERS.index(c) for c in s] for s in text])
    return t[:, :-1], t[:, 1:]


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(7)
    model = Adder()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    training = PlainTraining if E.get("SAVER") == "plain" else SafeTraining
    run = training(
        f"{FOLDER}/{NAME}",
        model,
        optimizer,
        save_every_s=float(E.get("SAVE_EVERY", "600")),
        stop_limit_s=float(E.get("STOP_LIMIT", "25")),
        on_event=record,
    )
    loss = None
    for _ in run.steps(STEPS):
        x, y = batch()
        loss = nn.functional.cross_entropy(
            model(x)[:, 2 * DIGITS + 1 :].flatten(0, 1), y[:, 2 * DIGITS + 1 :].flatten()
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        time.sleep(PAUSE)
    digest = hashlib.sha256()
    for value in model.state_dict().values():
        digest.update(value.numpy().tobytes())
    record("done", run.step, model=digest.hexdigest()[:16], loss=loss and round(loss.item(), 4))


if __name__ == "__main__":
    main()
