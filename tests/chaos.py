"""Kill real training runs at random moments and check they still finish with the right model.

    python tests/chaos.py --kills 300 --workers 4 --out results/chaos.json
    python tests/chaos.py --kills 300 --saver plain      # the usual way, for comparison

Each job is killed over and over: sometimes politely (SIGTERM, with too little or enough time to
save), sometimes instantly (SIGKILL), sometimes instantly while it is in the middle of a save, and
sometimes left running, unreachable, while a second copy starts. At the end every job must have
exactly the same model as one that was never touched.
"""

import argparse
import collections
import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
WAYS = ["polite", "too_slow", "instant", "mid_save", "cut_off"]


def start(folder, name, steps, saver="safe"):
    env = {
        **os.environ,
        "PYTHONPATH": str(HERE / "src"),
        "SAVES": folder,
        "JOB_NAME": name,
        "STEPS": str(steps),
        "SAVE_EVERY": "0.4",
        "PAUSE": "0.004",
        "EXTRA_MB": "24",
        "SAVER": saver,
    }
    return subprocess.Popen(
        [sys.executable, str(HERE / "examples/train.py")], env=env, stderr=subprocess.DEVNULL
    )


def events(folder, name):
    path = Path(folder, name, "events.jsonl")
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.endswith("}")]


def wait_for(check, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        if check():
            return True
        time.sleep(0.003)
    return False


def interrupt(folder, name, steps, rng, strays, saver):
    """Start one copy, interrupt it one way, and say which way it was. None if it had finished."""
    before = sum(e["event"] == "start" for e in events(folder, name))
    p = start(folder, name, steps, saver)

    def over():
        return p.poll() is not None

    def started():
        return sum(e["event"] == "start" for e in events(folder, name)) > before

    wait_for(lambda: started() or over())
    time.sleep(rng.uniform(0, 1.2))
    way = rng.choice(WAYS)
    saving = Path(folder, name)
    if way == "mid_save" and not wait_for(
        lambda: any(saving.glob("**/*.part")) or any(saving.glob("*.writing")) or over(), 5
    ):
        way = "instant"
    if over():
        return None
    if way == "cut_off":
        p.send_signal(signal.SIGSTOP)  # frozen now, wakes up once its replacement is running
        strays.append((time.time() + rng.uniform(1.5, 4), p))
    elif way in ("polite", "too_slow"):
        p.send_signal(signal.SIGTERM)
        try:
            p.wait(10 if way == "polite" else rng.uniform(0.005, 0.06))
        except subprocess.TimeoutExpired:
            p.kill()
    else:
        p.kill()
    return way


def torture(folder, name, steps, kills, seed, saver):
    rng = random.Random(seed)
    done, strays, log = collections.Counter(), [], []
    for _ in range(kills):
        way = interrupt(folder, name, steps, rng, strays, saver)
        if way is None:
            break
        done[way] += 1
        log.append([time.time(), way])
        for item in [s for s in strays if s[0] < time.time()]:
            item[1].send_signal(signal.SIGCONT)
            strays.remove(item)
    for _, stray in strays:
        stray.send_signal(signal.SIGCONT)
    for _ in range(3):  # a job that can't restart after three goes is counted as stuck
        start(folder, name, steps, saver).wait()
        if any(e["event"] == "done" for e in events(folder, name)):
            break
    return done, log


def timeline(folder, name, log, right):
    """One job's whole life, small enough to draw: when each start began, how far it got, and
    when it was killed. Times are seconds since the job first started."""
    ev = events(folder, name)
    if not ev:
        return {"points": [], "kills": [], "end": "stuck"}
    zero, points = ev[0]["t"], []
    for e in ev:
        t = round(e["t"] - zero, 2)
        if e["event"] != "step" or not points or t - points[-1][0] >= 0.25:
            points.append([t, e["step"]])
    done = [e["model"] for e in ev if e["event"] == "done"]
    end = "stuck" if not done else "right" if set(done) == {right} else "wrong"
    return {"points": points, "kills": [[round(t - zero, 2), w] for t, w in log], "end": end}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--kills", type=int, default=60)
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--per-job", type=int, default=12)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--steps", type=int, default=900)
    a.add_argument("--saver", choices=["safe", "plain"], default="safe")
    a.add_argument("--out")
    a.add_argument("--record", help="also write each job's timeline here, for the page")
    a = a.parse_args()
    folder = tempfile.mkdtemp(prefix="chaos-")
    start(folder, "untouched", a.steps).wait()
    right = events(folder, "untouched")[-1]["model"]
    jobs = [f"job-{i}" for i in range(-(-a.kills // a.per_job))]
    with ThreadPoolExecutor(a.workers) as pool:
        done, logs = zip(
            *pool.map(
                lambda i: torture(folder, jobs[i], a.steps, a.per_job, a.seed * 1000 + i, a.saver),
                range(len(jobs)),
            ),
            strict=True,
        )
    kinds, wrong, seen = sum(done, collections.Counter()), [], collections.Counter()
    backwards, stuck = 0, []
    for name in jobs:
        ev = events(folder, name)
        seen.update(e["event"] for e in ev)
        models = {e["model"] for e in ev if e["event"] == "done"}
        if not models:
            stuck.append(name)
        elif models != {right}:
            wrong.append(name)
        starts = [e["step"] for e in ev if e["event"] == "start"]
        backwards += sum(b < x for x, b in zip(starts, starts[1:], strict=False))
    result = {
        "jobs": len(jobs),
        "kills": sum(kinds.values()),
        "by_kind": dict(kinds),
        "saver": a.saver,
        "wrong_models": wrong,
        "could_not_restart": stuck,
        "restarts_that_went_backwards": backwards,
        "old_copies_that_stopped_themselves": seen["superseded"],
        "saves": seen["saved"],
    }
    print(json.dumps(result, indent=2))
    if a.out:
        Path(a.out).parent.mkdir(exist_ok=True)
        Path(a.out).write_text(json.dumps(result, indent=2) + "\n")
    if a.record:
        lives = [timeline(folder, n, log, right) for n, log in zip(jobs, logs, strict=True)]
        Path(a.record).write_text(json.dumps(lives, separators=(",", ":")) + "\n")
    sys.exit(bool(wrong or stuck or backwards))


if __name__ == "__main__":
    main()
