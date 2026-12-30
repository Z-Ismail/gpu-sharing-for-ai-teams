"""Replays weeks of a real company's GPU jobs under different ways of sharing.

    python sim/replay.py --data data --out results/replay.json

The jobs, their sizes, lengths, teams and each team's share are real: SenseTime's Helios record
(https://github.com/S-Lab-System-Group/HeliosData, CC BY 4.0). What's assumed is how jobs save,
because the record doesn't say: see Assumptions. The machines are simulated, so a job needs enough
free GPUs but not on any particular machine.

The three ways:

- fixed:    each team uses its own share and nothing else.
- lending:  idle GPUs are lent. A job that's stopped goes back to its last regular save, and
            Kueue's usual rule picks who stops (newest first).
- this:     as lending, but a stopped job saves first, and the one with least to lose is picked.
"""

import argparse
import csv
import heapq
import itertools
import json
import random
import statistics
import sys
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from gpushare.fairness import Policy, nudge  # noqa: E402


@dataclass(frozen=True)
class Assumptions:
    save_every_s: int = 3600  # regular saves while training
    save_takes_s: int = 60  # how long a stopping job needs to save
    save_fails: float = 0.05  # how often that save doesn't finish in time
    stop_limit_s: int = 120  # the longest an owner waits when it doesn't
    restart_s: int = 180  # loading the job and its save again
    seed: int = 1


@dataclass(frozen=True)
class Way:
    lend: bool = True
    save_on_stop: bool = True
    least_to_lose: bool = True


WAYS = {
    "fixed": Way(lend=False),
    "lending": Way(save_on_stop=False, least_to_lose=False),
    "lending, choice only": Way(save_on_stop=False),
    "lending, save only": Way(least_to_lose=False),
    "this": Way(),
}


@dataclass(eq=False)
class Job:
    team: str
    gpus: int
    work: float
    arrives: float
    saved: float = 0.0
    began: float = 0.0  # when useful work started in this attempt
    placed: float = 0.0
    first_start: float | None = None
    stops: list[float] = field(default_factory=list)
    attempt: int = 0
    borrowed: bool = False
    queued: bool = False
    ended: float | None = None

    def done_by(self, now: float) -> float:
        return self.saved + max(now - self.began, 0)

    def last_regular_save(self, now: float, every: float) -> float:
        return self.saved + max(now - self.began, 0) // every * every


def replay(
    jobs: list[Job],
    share: dict[str, int],
    way: Way,
    a: Assumptions,
    end: float,
    watch: list | None = None,
) -> dict:
    jobs = [replace(j, stops=[]) for j in jobs]
    rng = random.Random(a.seed)
    total = free = sum(share.values())
    own_use = defaultdict(int)
    waiting: dict[str, list[Job]] = defaultdict(list)
    order: deque = deque()  # everything waiting, oldest first, for borrowing
    lent: set[Job] = set()
    owed: list[tuple[Job, float]] = []  # owners whose GPUs are on their way back
    coming = 0
    tick = itertools.count()
    events = [(j.arrives, next(tick), "arrive", j, 0) for j in jobs]
    heapq.heapify(events)
    policy = Policy(protect_up_to_s=2 * a.save_every_s)
    useful = redone = overhead = 0.0
    handovers = []

    def begin(j: Job, now: float, borrowed: bool) -> None:
        nonlocal free
        free -= j.gpus
        j.attempt += 1
        j.borrowed, j.placed = borrowed, now
        if borrowed:
            lent.add(j)
        else:
            own_use[j.team] += j.gpus
        j.began = now + (a.restart_s if j.first_start is not None else 0)
        if j.first_start is None:
            j.first_start = now
        heapq.heappush(events, (j.began + j.work - j.saved, next(tick), "finish", j, j.attempt))

    def rank(j: Job, now: float):
        if not way.least_to_lose:
            return -j.placed
        since = now - max(j.began + (now - j.began) // a.save_every_s * a.save_every_s, j.placed)
        return (nudge(since, sum(s > now - 86400 for s in j.stops), policy), -j.placed)

    def take_back(need: int, now: float) -> bool:
        """Pick borrowers the way Kueue does: down the list until there's enough, then let off
        any that turned out not to be needed."""
        nonlocal coming, redone, overhead
        picked, got = [], 0
        for j in sorted(lent, key=lambda j: rank(j, now)):
            if got >= need:
                break
            picked.append(j)
            got += j.gpus
        if got < need:
            return False
        for j in reversed(picked[:-1]):
            if got - j.gpus >= need:
                picked.remove(j)
                got -= j.gpus
        for j in picked:
            lent.discard(j)
            j.attempt += 1
            done, kept = j.done_by(now), j.last_regular_save(now, a.save_every_s)
            leaves = now
            if way.save_on_stop:
                if a.save_takes_s <= a.stop_limit_s and rng.random() >= a.save_fails:
                    kept, leaves = done, now + a.save_takes_s
                else:
                    leaves = now + a.stop_limit_s
            redone += (done - kept) * j.gpus
            overhead += (leaves - now + a.restart_s) * j.gpus
            j.saved = kept
            j.stops.append(now)
            coming += j.gpus
            heapq.heappush(events, (leaves, next(tick), "left", j, j.gpus))
        return True

    def schedule(now: float) -> None:
        nonlocal free, coming
        # 1. Owners first: anything that fits its own team's share gets GPUs, back from borrowers
        #    if need be.
        for item in list(owed):
            if free >= item[0].gpus:
                owed.remove(item)
                own_use[item[0].team] -= item[0].gpus  # begin() counts it again
                begin(item[0], now, borrowed=False)
                handovers.append(now - item[1])
        held = sum(j.gpus for j, _ in owed)
        for team, queue in waiting.items():
            if not queue or own_use[team] >= share[team]:
                continue
            for j in list(queue):
                if own_use[team] + j.gpus > share[team]:
                    continue
                spare = free - held
                if spare >= j.gpus:
                    leave_queue(j)
                    begin(j, now, borrowed=False)
                    continue
                short = j.gpus - max(free + coming - held, 0)
                if short <= 0 or take_back(short, now):
                    leave_queue(j)
                    own_use[team] += j.gpus
                    owed.append((j, now))
                    held += j.gpus
        # 2. What's left is lent, oldest job first, letting smaller jobs past ones that don't fit.
        spare = free - held
        if not way.lend or spare <= 0:
            return
        still = deque()
        while order and spare > 0:
            j = order.popleft()
            if not j.queued:
                continue
            if j.gpus <= spare:
                spare -= j.gpus
                leave_queue(j)
                begin(j, now, borrowed=True)
            else:
                still.append(j)
        order.extendleft(reversed(still))

    def join_queue(j: Job, front: bool = False) -> None:
        j.queued = True
        if front:
            waiting[j.team].insert(0, j)
            order.appendleft(j)
        else:
            waiting[j.team].append(j)
            order.append(j)

    def leave_queue(j: Job) -> None:
        j.queued = False
        waiting[j.team].remove(j)

    while events:
        now, _, kind, j, n = heapq.heappop(events)
        while watch is not None and len(watch) * 3600 <= min(now, end):
            watch.append(sum(len(q) for q in waiting.values()))
        if now > end:
            break
        if kind == "arrive":
            join_queue(j)
        elif kind == "left":
            free += n
            coming -= n
            join_queue(j, front=True)
        elif j.attempt != n:
            continue
        else:
            free += j.gpus
            j.ended = now
            if j.borrowed:
                lent.discard(j)
            else:
                own_use[j.team] -= j.gpus
        if events and events[0][0] == now:
            continue
        schedule(now)
        assert free >= 0

    for j in jobs:
        useful += j.gpus * (j.work if j.ended else (j.done_by(end) if j.first_start else 0))
    waits = [((j.first_start if j.first_start is not None else end) - j.arrives) / 3600
             for j in jobs]  # fmt: skip
    turned = [(j.ended - j.arrives) / 3600 for j in jobs if j.ended]
    return {
        "gpus_doing_useful_work": round(useful / (total * end), 4),
        "average_wait_h": round(statistics.mean(waits), 2),
        "wait_h_1_in_10_longer": round(statistics.quantiles(waits, n=10)[-1], 2),
        "average_time_to_finish_h": round(statistics.mean(turned), 2),
        "jobs_finished": len(turned),
        "interruptions": sum(len(j.stops) for j in jobs),
        "gpu_hours_redone": round(redone / 3600),
        "gpu_hours_saving_and_restarting": round(overhead / 3600),
        "owner_wait_s_1_in_20_longer": round(statistics.quantiles(handovers, n=20)[-1])
        if len(handovers) > 20
        else None,
    }


def steady_stretch(rows: list[dict]) -> list[dict]:
    """The longest run of days when no team's share changed, so 'fixed' is a fair comparison."""
    best, now = [], []
    for r in rows:
        if now and {**r, "date": ""} != {**now[-1], "date": ""}:
            now = []
        now = [*now, r]
        best = max(best, now, key=len)
    return best


def load(folder: Path) -> tuple[list[Job], dict[str, int], float, dict]:
    with open(folder / "cluster_gpu_number.csv") as f:
        days = steady_stretch(list(csv.DictReader(f)))
    start = datetime.fromisoformat(days[0]["date"])
    stop = datetime.fromisoformat(days[-1]["date"]) + timedelta(days=1)
    share = {k: int(float(v)) for k, v in days[0].items() if k.startswith("vc") and float(v or 0)}
    jobs, left_out, real_waits = [], 0, []
    with open(folder / "cluster_log.csv") as f:
        for r in csv.DictReader(f):
            at = datetime.fromisoformat(r["submit_time"])
            n = int(float(r["gpu_num"] or 0))
            if not (start <= at < stop) or n == 0 or float(r["duration"] or 0) <= 0:
                continue
            if n > share.get(r["vc"], 0):
                left_out += 1
                continue
            jobs.append(Job(r["vc"], n, float(r["duration"]), (at - start).total_seconds()))
            real_waits.append(float(r["queue"] or 0) / 3600)
    about = {
        "days": f"{days[0]['date']} to {days[-1]['date']}",
        "gpus": sum(share.values()),
        "teams": len(share),
        "jobs": len(jobs),
        "left_out_bigger_than_the_teams_share": left_out,
        "real_average_wait_h": round(statistics.mean(real_waits), 2),
    }
    return jobs, share, (stop - start).total_seconds(), about


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True, help="the unzipped Helios data folder")
    p.add_argument("--clusters", default="Earth,Saturn,Uranus,Venus")
    p.add_argument("--out", type=Path)
    p.add_argument("--record", type=Path, help="also write jobs waiting by hour, for the page")
    a = p.parse_args()
    base = Assumptions()
    tries = {
        "saves every 15 min": replace(base, save_every_s=900),
        "saves every 4 h": replace(base, save_every_s=14400),
        "half of the last-minute saves fail": replace(base, save_fails=0.5),
        "every last-minute save fails": replace(base, save_fails=1.0),
    }
    result = {"assumed": vars(base), "clusters": {}}
    for name in a.clusters.split(","):
        jobs, share, end, about = load(a.data / name)
        result["clusters"][name] = {
            "about": about,
            "ways": {n: replay(jobs, share, w, base, end) for n, w in WAYS.items()},
            "other assumptions": {
                t: {n: replay(jobs, share, WAYS[n], x, end) for n in ("lending", "this")}
                for t, x in tries.items()
            },
        }
        print(name, about)
        for n, r in result["clusters"][name]["ways"].items():
            print(f"  {n:22}", *r.values())
        for t, r in result["clusters"][name]["other assumptions"].items():
            print(f"  {t:36}", {n: v["gpu_hours_redone"] for n, v in r.items()})
    if a.record:
        # jobs waiting, hour by hour, on the cluster whose waits match the record best
        jobs, share, end, about = load(a.data / "Uranus")
        waiting = {"fixed": [], "this": []}
        for way, watch in waiting.items():
            replay(jobs, share, WAYS[way], base, end, watch)
        a.record.write_text(json.dumps({"about": about, "waiting": waiting}) + "\n")
    if a.out:
        a.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
