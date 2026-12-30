"""Watches pods during tests/cluster.py, then turns one round into a small recording for the page.

python page/record.py watch pods.jsonl            # leave running during the tests
python page/record.py make pods.jsonl saves back1 results/recordings/handover.json
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path


def watch(out):
    seen = None
    cmd = [
        os.environ.get("KUBECTL", "kubectl"),
        "get",
        "pods",
        "-A",
        "-l",
        "job-name",
        "-o",
        "json",
    ]
    with open(out, "a", buffering=1) as f:
        while True:
            p = subprocess.run(cmd, capture_output=True, text=True)
            if p.returncode == 0:
                now = sorted(
                    [
                        d["metadata"]["name"],
                        d["metadata"]["labels"]["job-name"],
                        d["metadata"]["namespace"],
                        d["spec"].get("nodeName"),
                        d["status"]["phase"],
                        bool(d["metadata"].get("deletionTimestamp")),
                        any(
                            c["type"] == "Ready" and c["status"] == "True"
                            for c in d["status"].get("conditions", [])
                        ),
                    ]
                    for d in json.loads(p.stdout)["items"]
                )
                if now != seen:
                    f.write(json.dumps([time.time(), now]) + "\n")
                    seen = now
            time.sleep(0.5)


def make(pods, saves, prefix, out):
    looks = [json.loads(line) for line in open(pods)]  # noqa: SIM115
    runs = {}
    for t, now in looks:
        for name, job, team, node, phase, _, ready in now:
            if not job.startswith(prefix):
                continue
            r = runs.setdefault(name, {"job": job, "team": team, "seen": t, "ready": None})
            r["node"] = node or r.get("node")
            if ready and r["ready"] is None:
                r["ready"] = t
            if phase in ("Succeeded", "Failed") and "ended" not in r:
                r["ended"] = t
    copies = []
    for name, r in runs.items():
        path = Path(saves, r["job"], "events.jsonl")
        ev = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
        ev = [e for e in ev if e["pid"] == name]
        copy = {"job": r["job"], "team": r["team"], "machine": r["node"], "asked": r["seen"]}
        if ev:
            steps = [(e["t"], e["step"]) for e in ev if e["event"] in ("start", "step")]
            copy |= {"start": ev[0]["t"], "end": ev[-1]["t"], "steps": steps[::20] + steps[-1:]}
            copy["marks"] = [
                {k: e[k] for k in ("t", "event", "step", "model") if k in e}
                for e in ev
                if e["event"] != "step"
            ]
        else:
            copy |= {"start": r["ready"], "end": r.get("ended")}
        copies.append(copy)
    zero = min(c["start"] for c in copies if c["start"])

    def shift(x):
        return None if x is None else round(x - zero, 2)

    for c in copies:
        c["machine"] = {"kind-worker": 1, "kind-worker2": 2, "kind-worker3": 3}.get(
            (c["machine"] or "").replace("gpushare-", "kind-"), 0
        )
        c["asked"], c["start"], c["end"] = shift(c["asked"]), shift(c["start"]), shift(c["end"])
        c["steps"] = [[shift(t), s] for t, s in c.get("steps", [])]
        c["marks"] = [{**m, "t": shift(m["t"])} for m in c.get("marks", [])]
    copies.sort(key=lambda c: c["start"] or 0)
    Path(out).write_text(json.dumps(copies, separators=(",", ":")) + "\n")
    for c in copies:
        saves_made = sum(m["event"] == "saved" for m in c["marks"])
        print(c["job"], c["team"], c["machine"], c["asked"], c["start"], c["end"], saves_made)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
