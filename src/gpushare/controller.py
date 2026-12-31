"""Watches the cluster and keeps lending safe.

Every couple of seconds, for each borrowing job:

- find its newest save, open it and check it's whole. The job's own word isn't used.
- set the job's priority nudge in Kueue, so the one with least to lose is stopped first.
- after a job has been stopped, record how much work it lost and how long the handover took.

It keeps no state of its own that matters. If it dies, Kueue carries on with the last nudges, and
the next copy works everything out again from the cluster and the saves.
"""

from __future__ import annotations

import argparse
import logging
import re
import signal
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from kubernetes import client, config
from kubernetes.client.rest import ApiException
from prometheus_client import Counter, Gauge, Histogram, start_http_server

from .fairness import Policy, nudge
from .saves import Save, SaveStore

log = logging.getLogger("gpushare")
OWNER = re.compile(r"UID: ([0-9a-f-]+), JobUID")
GROUP, VERSION = "kueue.x-k8s.io", "v1beta2"
SAVES = "gpushare.dev/saves"  # job annotation: the folder its saves are in
STOPS = "gpushare.dev/stopped-at"  # workload annotation: recent interruptions, newest last

LOST = Counter("gpushare_lost_gpu_seconds_total", "GPU time that had to be redone", ["queue"])
STOPPED = Counter("gpushare_interruptions_total", "Borrowing jobs stopped", ["queue", "saved"])
UNSAVED = Gauge("gpushare_unsaved_seconds", "Time since the last good save", ["job"])
HANDOVER = Histogram(
    "gpushare_handover_seconds",
    "From the owner's job arriving to its cards being free",
    buckets=[5, 10, 20, 30, 45, 60, 90, 120, 300, 600, 1800],
)
IN_USE = Gauge("gpushare_gpus_in_use", "GPUs handed out, by Kueue queue", ["queue"])
LOOP = Gauge("gpushare_last_loop_timestamp_seconds", "When the controller last finished a round")


def when(text: str | None) -> float | None:
    if not text:
        return None
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def condition(workload: dict, kind: str) -> dict | None:
    for c in workload.get("status", {}).get("conditions", []):
        if c["type"] == kind:
            return c
    return None


def is_true(workload: dict, kind: str) -> bool:
    return (condition(workload, kind) or {}).get("status") == "True"


def gpus(workload: dict, resource: str) -> int:
    total = 0
    for pods in workload.get("status", {}).get("admission", {}).get("podSetAssignments", []):
        total += int(pods.get("resourceUsage", {}).get(resource, 0))
    return total


class CheckedSaves:
    """Checks each save once. Reading a big file back every two seconds would be wasteful."""

    def __init__(self):
        self._seen: dict[tuple[str, int, int], bool] = {}

    def newest(self, folder: Path) -> Save | None:
        def is_whole(save: Save) -> bool:
            key = (str(save.path), save.size, int(save.saved_at * 1000))
            if key not in self._seen:
                self._seen[key] = save.is_whole()
            return self._seen[key]

        return SaveStore(folder).newest_good(is_whole)


class Controller:
    def __init__(self, saves_root: Path, policy: Policy, resource: str, window_s: int = 86400):
        self.root, self.policy, self.resource, self.window_s = (
            saves_root,
            policy,
            resource,
            window_s,
        )
        self.crd, self.batch = client.CustomObjectsApi(), client.BatchV1Api()
        self.core = client.CoreV1Api()
        self.checked = CheckedSaves()
        self.nudged: set[str] = set()
        self.queues: set[str] = set()
        self.owed: set[str] = set()  # owners' jobs that cards were taken back for
        self.timed: set[str] = set()
        self.began = int(time.time())

    def round(self) -> None:
        workloads = self.crd.list_cluster_custom_object(GROUP, VERSION, "workloads")["items"]
        self.count_gpus(workloads)
        folders = self.save_folders()
        alive = set()
        for w in workloads:
            self.note_owner(w)
        for w in workloads:
            meta = w["metadata"]
            owner = next((o["name"] for o in meta.get("ownerReferences", [])), None)
            folder = folders.get((meta["namespace"], owner))
            if folder is None:
                self.time_handover(w)
                continue
            if is_true(w, "Finished"):
                continue
            alive.add(owner)
            try:
                self.look_at(w, owner, folder)
            except ApiException as e:
                # Someone else changed or deleted it in the meantime. The next round will see that.
                if e.status not in (404, 409):
                    raise
        for gone in self.nudged - alive:
            self.forget(gone)
        LOOP.set_to_current_time()

    def count_gpus(self, workloads: list[dict]) -> None:
        used = dict.fromkeys(self.queues, 0)
        for w in workloads:
            if is_true(w, "Admitted") and not is_true(w, "Finished"):
                queue = w["status"]["admission"]["clusterQueue"]
                used[queue] = used.get(queue, 0) + gpus(w, self.resource)
        self.queues = set(used)
        for queue, n in used.items():
            IN_USE.labels(queue).set(n)

    def save_folders(self) -> dict[tuple[str, str], Path]:
        """Only jobs that opted in. A folder outside the shared one is refused."""
        found = {}
        for job in self.batch.list_job_for_all_namespaces(label_selector="gpushare.dev/lend").items:
            name = (job.metadata.annotations or {}).get(SAVES, "")
            folder = (self.root / name).resolve()
            if name and folder != self.root and folder.is_relative_to(self.root):
                found[job.metadata.namespace, job.metadata.name] = folder
        return found

    def note_owner(self, w: dict) -> None:
        """Kueue writes on a stopped borrower which job it made room for. That stays there for the
        whole handover and after, so even one that's over between two of our rounds is timed."""
        stopped = condition(w, "Preempted") or {}
        found = OWNER.search(stopped.get("message", ""))
        if stopped.get("status") == "True" and found and found[1] not in self.timed:
            self.owed.add(found[1])

    def time_handover(self, w: dict) -> None:
        """For an owner's job that needed cards back: how long until it was running?"""
        uid = w["metadata"].get("uid")
        if uid in self.owed and is_true(w, "PodsReady") and not is_true(w, "Finished"):
            ready = when(condition(w, "PodsReady")["lastTransitionTime"])
            self.owed.discard(uid)
            self.timed.add(uid)
            if ready >= self.began:  # else the last copy of this controller has counted it
                HANDOVER.observe(ready - when(w["metadata"]["creationTimestamp"]))

    def look_at(self, w: dict, job: str, folder: Path) -> None:
        admitted = condition(w, "Admitted")
        running = is_true(w, "Admitted") and not is_true(w, "Evicted")
        stops = [float(t) for t in w["metadata"].get("annotations", {}).get(STOPS, "").split()]
        if running:
            save = self.checked.newest(folder)
            safe_since = max(when(admitted["lastTransitionTime"]), save.saved_at if save else 0)
            unsaved = max(time.time() - safe_since, 0)
            UNSAVED.labels(job).set(unsaved)
            recent = sum(t > time.time() - self.window_s for t in stops)
            self.set_nudge(w, job, nudge(unsaved, recent, self.policy))
            return
        evicted = condition(w, "Evicted")
        if not evicted or evicted["status"] != "True":
            return
        at = when(evicted["lastTransitionTime"])
        if at in stops or self.pods_left(w, job):
            return  # already counted, or it may still be saving
        self.count_stop(w, job, folder, at, stops)

    def set_nudge(self, w: dict, job: str, value: int) -> None:
        # Every write wakes Kueue up. Unsaved work grows at the same speed for every job, so the
        # order only really changes when one of them saves. Write that at once, growth now and then.
        now = w["spec"].get("priorityBoost")
        if now is not None and now <= value < now + 30:
            return
        self.patch(w, {"spec": {"priorityBoost": value}})
        self.nudged.add(job)

    def forget(self, job: str) -> None:
        if job in self.nudged:
            self.nudged.discard(job)
            UNSAVED.remove(job)

    def pods_left(self, w: dict, job: str) -> bool:
        pods = self.core.list_namespaced_pod(
            w["metadata"]["namespace"], label_selector=f"job-name={job}"
        ).items
        return any(p.status.phase in ("Pending", "Running") for p in pods)

    def count_stop(self, w: dict, job: str, folder: Path, at: float, stops: list[float]) -> None:
        save = self.checked.newest(folder)
        saved_after = bool(save and save.saved_at >= at)
        began = self.last_start(folder) or at
        lost = 0.0 if saved_after else at - max(save.saved_at if save else 0, min(began, at))
        queue = w["spec"].get("queueName", "")
        size = w["spec"]["podSets"][0]
        limits = size["template"]["spec"]["containers"][0]["resources"].get("limits", {})
        cards = int(limits.get(self.resource, 0)) * size.get("count", 1)
        # Mark it counted first. If we die in between, a stop goes uncounted, never counted twice.
        keep = [t for t in stops if t > at - self.window_s] + [at]
        self.patch(
            w,
            {
                "metadata": {"annotations": {STOPS: " ".join(f"{t:.0f}" for t in keep)}},
                "spec": {"priorityBoost": None},
            },
        )
        self.forget(job)
        LOST.labels(queue).inc(lost * cards)
        STOPPED.labels(queue, "yes" if saved_after else "no").inc()
        log.info(
            "%s stopped: %s, %.0f s of work to redo on %d cards",
            job,
            f"saved at step {save.step}" if saved_after else "no new save",
            lost,
            cards,
        )

    @staticmethod
    def last_start(folder: Path) -> float | None:
        runs = SaveStore(folder).runs()
        if not runs:
            return None
        try:
            return (folder / f"run-{runs[-1]:06d}" / "started").stat().st_mtime
        except OSError:
            return None

    def patch(self, w: dict, body: dict) -> None:
        m = w["metadata"]
        self.crd.patch_namespaced_custom_object(
            GROUP, VERSION, m["namespace"], "workloads", m["name"], body
        )


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--saves", type=Path, default=Path("/saves"))
    a.add_argument("--gpu-resource", default="nvidia.com/gpu")
    a.add_argument("--every", type=float, default=2.0)
    a.add_argument("--protect-up-to", type=int, default=Policy.protect_up_to_s)
    a.add_argument("--per-interruption", type=int, default=Policy.per_interruption_s)
    a.add_argument("--port", type=int, default=8080)
    a = a.parse_args()
    logging.basicConfig(format="%(asctime)s %(message)s", level=logging.INFO)
    try:
        config.load_incluster_config()
    except config.ConfigException:
        config.load_kube_config()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    start_http_server(a.port)
    policy = Policy(a.protect_up_to, a.per_interruption)
    controller = Controller(a.saves.resolve(), policy, a.gpu_resource)
    log.info("started at %s with %s", datetime.now(UTC).isoformat(timespec="seconds"), policy)
    while not stop.is_set():
        try:
            controller.round()
        except Exception:
            log.exception("this round failed, trying again")
        stop.wait(a.every)


if __name__ == "__main__":
    main()
