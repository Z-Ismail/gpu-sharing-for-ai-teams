"""Checks the whole thing on a real cluster: lending, taking back, and things going wrong.

    python tests/cluster.py --saves /path/on/this/computer --out results/cluster.json

Needs the cluster from scripts/cluster.sh: 3 machines with 8 pretend GPUs each, and no spare.
"""

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent.parent
KUBECTL = os.environ.get("KUBECTL", "kubectl")
BORROW = yaml.safe_load((HERE / "examples/borrow.yaml").read_text())


def kubectl(*args, stdin=None, check=True):
    p = subprocess.run([KUBECTL, *args], input=stdin, capture_output=True, text=True)
    if check and p.returncode:
        raise RuntimeError(p.stderr)
    return p


def get(kind, *args):
    return json.loads(kubectl("get", kind, "-o", "json", *args).stdout)["items"]


def borrower(name, team, **env):
    job = copy.deepcopy(BORROW)
    job["metadata"].update(name=name, namespace=team, annotations={"gpushare.dev/saves": name})
    box = job["spec"]["template"]["spec"]["containers"][0]
    values = {e["name"]: e["value"] for e in box["env"]} | {"JOB_NAME": name}
    values |= {k: str(v) for k, v in env.items()}
    box["env"] = [{"name": k, "value": v} for k, v in values.items()]
    return job


def owner(name, team, pods, steps=300):
    job = borrower(name, team, STEPS=steps)
    job["metadata"]["labels"] = {"kueue.x-k8s.io/queue-name": "guaranteed"}
    job["spec"].update(parallelism=pods, completions=pods, completionMode="Indexed")
    box = job["spec"]["template"]["spec"]["containers"][0]
    box["command"] = ["sleep", "12"]
    return job


def submit(*jobs):
    """Create first, queue two seconds later. Kueue 0.21 can admit a job so fast that Kubernetes
    hasn't marked it suspended yet, and the start is then refused for good."""
    kubectl("apply", "-f", "-", stdin=json.dumps({"apiVersion": "v1", "kind": "List", "items": [
        {**j, "metadata": {**j["metadata"], "labels": {
            k: v for k, v in j["metadata"]["labels"].items() if "queue-name" not in k}}}
        for j in jobs]}))  # fmt: skip
    time.sleep(2)
    queued = time.time()
    kubectl("apply", "-f", "-", stdin=json.dumps(
        {"apiVersion": "v1", "kind": "List", "items": list(jobs)}))  # fmt: skip
    return queued


class Watch:
    def __init__(self, saves):
        self.saves = Path(saves)

    def events(self, name):
        try:
            lines = (self.saves / name / "events.jsonl").read_text().splitlines()
        except FileNotFoundError:
            return []
        return [json.loads(line) for line in lines if line.endswith("}")]

    def last(self, name, event):
        return next((e for e in reversed(self.events(name)) if e["event"] == event), None)

    def until(self, check, what, timeout=180):
        end = time.time() + timeout
        while time.time() < end:
            if value := check():
                return value
            time.sleep(0.5)
        raise TimeoutError(what)

    def all_started(self, names):
        self.until(lambda: all(self.last(n, "step") for n in names), f"{names} to start")

    def finish(self, names, right, timeout=400):
        self.until(lambda: all(self.last(n, "done") for n in names), f"{names} to finish", timeout)
        return all(self.last(n, "done")["model"] == right for n in names)

    def redone(self, name):
        """Steps that were done, thrown away and done again, over all restarts."""
        total, last = 0, 0
        for e in self.events(name):
            if e["event"] == "start":
                total += max(last - e["step"], 0)
            if e["event"] in ("step", "start"):
                last = e["step"]
        return total


def owner_ready(name, team, pods):
    """The time when both of the owner's pods were first seen ready. Kubernetes' own times are
    rounded down to a second, which would make the wait look shorter than it was."""
    ready = [
        p
        for p in get("pods", "-n", team, "-l", f"job-name={name}")
        for c in p["status"].get("conditions", [])
        if c["type"] == "Ready" and c["status"] == "True"
    ]
    return time.time() if len(ready) >= pods else None


def take_back(w, prefix, right, during=lambda: None, **env):
    names = [f"{prefix}-{i}" for i in range(6)]
    submit(*[borrower(n, ["fraud", "search"][i % 2], **env) for i, n in enumerate(names)])
    w.all_started(names)
    time.sleep(12)
    asked = submit(owner(f"{prefix}-owner", "fraud", 2))
    during()
    ready = w.until(lambda: owner_ready(f"{prefix}-owner", "fraud", 2), "the owner to start")
    ok = w.finish(names, right)
    stopped = [n for n in names if len([e for e in w.events(n) if e["event"] == "start"]) > 1]
    kubectl("delete", "jobs", "--all", "-n", "fraud", "--wait=false")
    kubectl("delete", "jobs", "--all", "-n", "search", "--wait=false")
    return {
        "asked_at": round(asked, 2),
        "owner_waited_s": round(ready - asked, 1),
        "jobs_stopped": len(stopped),
        "steps_redone": sum(w.redone(n) for n in names),
        "all_models_right": ok,
    }


def lose_a_machine(w, right, name="lost-0"):
    submit(borrower(name, "search", STEPS=5000))
    w.all_started([name])
    time.sleep(10)
    node = get("pods", "-n", "search", "-l", f"job-name={name}")[0]["spec"]["nodeName"]
    subprocess.run(["docker", "exec", node, "systemctl", "stop", "kubelet"], check=True)
    cut = time.time()
    try:
        again = w.until(
            lambda: [e for e in w.events(name) if e["event"] == "start"][1:], "a restart", 420
        )[0]
        w.until(lambda: w.last(name, "superseded"), "the old copy to stop itself", 90)
        ok = w.finish([name], right)
    finally:
        subprocess.run(["docker", "exec", node, "systemctl", "start", "kubelet"], check=True)
    late = w.last(name, "superseded")
    return {
        "running_again_after_s": round(again["t"] - cut, 1),
        "old_copy_stopped_itself_after_s": round(late["t"] - cut, 1),
        "model_right": ok,
    }


def refuse_unsafe():
    cases = {}
    for what, change in {
        "no saves folder": lambda j: j["metadata"].pop("annotations"),
        "stop time too long": lambda j: j["spec"]["template"]["spec"].update(
            terminationGracePeriodSeconds=600
        ),
        "slow to notice a lost machine": lambda j: j["spec"]["template"]["spec"].pop("tolerations"),
    }.items():
        job = borrower("unsafe", "search")
        change(job)
        p = kubectl("create", "--dry-run=server", "-f", "-", stdin=json.dumps(job), check=False)
        cases[what] = p.returncode != 0 and "gpushare" in p.stderr
    good = kubectl("create", "--dry-run=server", "-f", "-",
                   stdin=json.dumps(borrower("safe", "search")), check=False)  # fmt: skip
    return {"refused": cases, "safe_job_accepted": good.returncode == 0}


def kill_controller():
    kubectl("-n", "gpushare", "delete", "pod", "-l", "app=gpushare-controller", "--force",
            "--grace-period=0", "--wait=false")  # fmt: skip


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--saves", required=True)
    a.add_argument("--only", default="refuse,back,controller,slow,machine")
    a.add_argument("--out")
    a = a.parse_args()
    w, only, result = Watch(a.saves), a.only.split(","), {}
    submit(borrower("ref-3000", "search", PAUSE=0), borrower("ref-5000", "search", PAUSE=0,
                                                              STEPS=5000))  # fmt: skip
    w.until(lambda: w.last("ref-3000", "done") and w.last("ref-5000", "done"), "references", 300)
    right = {n: w.last(f"ref-{n}", "done")["model"] for n in (3000, 5000)}
    model = right[3000]
    tests = {
        "refuse": ("unsafe jobs", 1, lambda i: refuse_unsafe()),
        "back": ("owner takes cards back", 6, lambda i: take_back(w, f"back{i}", model)),
        "controller": (
            "controller killed during a handover",
            3,
            lambda i: take_back(w, f"ctl{i}", model, kill_controller),
        ),
        "slow": (
            "no time to finish saving",
            2,
            lambda i: take_back(w, f"slow{i}", model, STOP_LIMIT=0, SAVE_EVERY=8),
        ),
        "machine": (
            "machine drops off the network",
            2,
            lambda i: lose_a_machine(w, right[5000], f"lost{i}"),
        ),
    }
    for key in only:
        name, times, test = tests[key]
        result[name] = []
        for i in range(times):
            result[name].append(test(i))
            print(name, json.dumps(result[name][-1]), flush=True)
    if a.out:
        Path(a.out).parent.mkdir(exist_ok=True)
        Path(a.out).write_text(json.dumps(result, indent=2) + "\n")
    text = json.dumps(result)
    sys.exit("false" in text)


if __name__ == "__main__":
    main()
