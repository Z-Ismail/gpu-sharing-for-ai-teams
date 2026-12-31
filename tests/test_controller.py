import time
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("kubernetes")
from gpushare import controller as c  # noqa: E402
from gpushare.fairness import Policy  # noqa: E402
from gpushare.saves import SaveStore  # noqa: E402


def stamp(t):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def workload(conditions, spec=None, notes=None):
    return {
        "metadata": {"namespace": "a", "name": "w", "annotations": notes or {}},
        "spec": {"podSets": [{"count": 1, "template": {"spec": {"containers": [
            {"resources": {"limits": {"gpu": "4"}}}]}}}], "queueName": "borrow", **(spec or {})},
        "status": {"conditions": [
            {"type": k, "status": str(v), "lastTransitionTime": stamp(t)}
            for k, v, t in conditions]},
    }  # fmt: skip


@pytest.fixture
def ctl(tmp_path, monkeypatch):
    for api in ("CustomObjectsApi", "BatchV1Api", "CoreV1Api"):
        monkeypatch.setattr(c.client, api, lambda: NS())
    ctl = c.Controller(tmp_path, Policy(protect_up_to_s=1800), "gpu")
    ctl.sent = []
    ctl.patch = lambda w, body: ctl.sent.append(body)
    ctl.pods = []
    ctl.core.list_namespaced_pod = lambda *a, **k: NS(items=ctl.pods)
    return ctl


def test_a_running_job_is_scored_by_its_last_checked_save(ctl, tmp_path):
    store = SaveStore(tmp_path / "j")
    store.write(store.claim(), 5, b"x")
    ctl.look_at(workload([("Admitted", True, time.time() - 900)]), "j", tmp_path / "j")
    assert ctl.sent[0]["spec"]["priorityBoost"] == pytest.approx(-1800, abs=3)


@pytest.mark.parametrize("before, writes", [(-900, 0), (-890, 1), (-950, 1)])
def test_writes_only_when_the_order_could_change(ctl, tmp_path, before, writes):
    ctl.nudged.add("j")
    running = [("Admitted", True, time.time() - 902)]
    ctl.look_at(workload(running, {"priorityBoost": before}), "j", tmp_path / "j")
    assert len(ctl.sent) == writes


def test_a_damaged_save_is_not_believed(ctl, tmp_path):
    store = SaveStore(tmp_path / "j")
    store.write(store.claim(), 5, b"x").path.write_bytes(b"y")
    ctl.look_at(workload([("Admitted", True, time.time() - 900)]), "j", tmp_path / "j")
    assert ctl.sent[0]["spec"]["priorityBoost"] == pytest.approx(-900, abs=3)


def test_a_stop_is_not_counted_while_the_job_may_still_be_saving(ctl, tmp_path):
    ctl.pods = [NS(status=NS(phase="Running"))]
    ctl.look_at(workload([("Evicted", True, time.time())]), "j", tmp_path / "j")
    assert ctl.sent == []


def test_a_stop_is_counted_once(ctl, tmp_path):
    at = time.time()
    ctl.look_at(workload([("Evicted", True, at)]), "j", tmp_path / "j")
    notes = ctl.sent[0]["metadata"]["annotations"]
    ctl.look_at(workload([("Evicted", True, at)], notes=notes), "j", tmp_path / "j")
    assert len(ctl.sent) == 1
    assert ctl.sent[0]["spec"]["priorityBoost"] is None


def test_folders_outside_the_shared_one_are_refused(ctl):
    def job(name, folder):
        return NS(metadata=NS(namespace="a", name=name, annotations={c.SAVES: folder}))

    jobs = [job("ok", "team/x"), job("up", "../etc"), job("abs", "/etc"), job("none", "")]
    ctl.batch.list_job_for_all_namespaces = lambda **k: NS(items=jobs)
    assert ctl.save_folders() == {("a", "ok"): Path(ctl.root / "team/x").resolve()}


def test_counts_gpus_and_drops_back_to_zero(ctl):
    w = workload([("Admitted", True, time.time())])
    w["status"]["admission"] = {
        "clusterQueue": "borrow",
        "podSetAssignments": [{"resourceUsage": {"gpu": "8"}}],
    }
    ctl.count_gpus([w])
    assert c.IN_USE.labels("borrow")._value.get() == 8
    ctl.count_gpus([])
    assert c.IN_USE.labels("borrow")._value.get() == 0


def test_a_handover_that_is_over_before_we_look_is_still_timed(ctl, monkeypatch):
    now, times = int(time.time()), []
    monkeypatch.setattr(c, "HANDOVER", NS(observe=times.append))
    borrower = workload([("Preempted", True, now)])
    borrower["status"]["conditions"][0]["message"] = (
        "Preempted to accommodate a workload (UID: 0a-1b, JobUID: 2c-3d) due to reclamation"
    )
    owner = workload([("PodsReady", True, now + 3)])
    owner["metadata"] |= {"uid": "0a-1b", "creationTimestamp": stamp(now)}
    for _ in range(2):  # twice, to check it's counted once
        ctl.note_owner(borrower)
        ctl.time_handover(owner)
    assert times == [3]
