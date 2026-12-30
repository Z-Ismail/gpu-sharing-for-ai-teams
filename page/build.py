"""Builds page/index.html from the recordings and results. Run: python page/build.py"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
ROUND = 1  # recordings/handover.json is round back1


def read(name):
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else None


def place(copies):
    """Give each job half a machine: 4 of its 8 cards. Two jobs never share a half."""
    for c in copies:
        taken = {
            o["half"]
            for o in copies
            if "half" in o
            and o["machine"] == c["machine"]
            and o["start"] < c["end"]
            and c["start"] < o["end"]
        }
        c["half"] = min({0, 1} - taken)
    return copies


def name(copies):
    letters, names = iter("ABCDEFGH"), {}
    for c in copies:
        if "owner" in c["job"]:
            c["name"] = "Fraud, own cards"
            continue
        if c["job"] not in names:
            names[c["job"]] = next(letters)
        c["name"] = f"{c['team'].title()} {names[c['job']]}"
    return copies


def mark(c, event):
    return next((m for m in c["marks"] if m["event"] == event), None)


def handover(recording, result):
    copies, waited = recording["copies"], result["owner_waited_s"]
    copies = name(place([c for c in copies if c["start"] is not None and c["end"] is not None]))
    owners = [c for c in copies if "owner" in c["job"]]
    stopped = [c for c in copies if mark(c, "asked_to_stop")]
    back = [c for c in copies if c["steps"] and c["steps"][0][1] > 0]
    ready = max(c["start"] for c in owners)
    asked = round(result["asked_at"] - recording["zero"], 2)
    saves = [f"{c['name']} at step {mark(c, 'asked_to_stop')['step']}" for c in stopped]
    end = max(c["end"] for c in copies)
    story = [
        {
            "t": 0,
            "say": "All 24 cards are lent out, to six training jobs.",
            "more": "Fraud and search each own 12 cards. Neither has a job of its own to run yet.",
        },
        {
            "t": asked,
            "say": "The fraud team wants 8 of its cards back.",
            "more": "Every card is in use, so two borrowing jobs have to stop.",
        },
        {
            "t": min(mark(c, "asked_to_stop")["t"] for c in stopped) - 0.25,
            "slow": True,
            "say": "Two jobs save, and each save is checked.",
            "more": " and ".join(saves) + ".",
        },
        {
            "t": ready,
            "say": "The fraud team’s job is running.",
            "more": f"It started {waited:.1f} seconds after asking.",
        },
        {
            "t": min(c["start"] for c in back),
            "say": "The two stopped jobs carry on from the step they’d reached.",
            "more": "Nothing had to be done again. One has moved to a different machine."
            if any(
                b["machine"] != s["machine"] for b in back for s in stopped if s["job"] == b["job"]
            )
            else "Nothing had to be done again.",
        },
        {
            "t": end - 0.1,
            "say": "All six jobs finish with exactly the right model.",
            "more": "Each one matches a job that was never interrupted.",
        },
    ]
    return {"title": "Cards handed back", "speed": 3, "end": end + 1, "copies": copies,
            "story": story}  # fmt: skip


def machine(copies, restart_after):
    copies = name(place(copies))
    old, new = copies[0], copies[1]
    cut, late, done = new["start"] - restart_after, mark(old, "superseded"), mark(new, "done")
    first = new["steps"][0][1]
    old["name"], new["name"] = "First copy", "Second copy"
    story = [
        {"t": 0, "say": "One job is training on borrowed cards.", "more": ""},
        {
            "t": cut,
            "say": f"Machine {old['machine']} drops off the network.",
            "more": "The job on it is still running, but Kubernetes can’t tell.",
        },
        {
            "t": new["start"],
            "slow": True,
            "say": f"After {restart_after:.0f} seconds, a second copy starts on another machine.",
            "more": f"It carries on from step {first:,}, the last good save. "
            "Now two copies of the same job are running.",
        },
        {
            "t": late["t"],
            "slow": True,
            "say": "The first copy sees it has been replaced, and stops itself.",
            "more": f"It had reached step {late['step']:,}. It could never have overwritten the "
            "second copy’s saves.",
        },
        {
            "t": done["t"] - 0.1,
            "say": "The job finishes with exactly the right model.",
            "more": "With Kubernetes’ usual settings, the restart took almost 6 minutes in an "
            "earlier test, and both copies kept writing to the same file.",
        },
    ]
    return {"title": "A machine drops off the network", "speed": 8, "end": done["t"] + 1,
            "copies": copies, "story": story,
            "cut": {"machine": old["machine"], "t": cut}}  # fmt: skip


def main():
    clusters = read("replay.json")["clusters"].values()
    jobs = sum(c["about"]["jobs"] for c in clusters)

    def wait(way):
        h = sum(c["ways"][way]["average_wait_h"] * c["about"]["jobs"] for c in clusters) / jobs
        return [round(h * 60, 1), f"{h * 60:.0f} min"]

    def redone(way):
        h = sum(c["ways"][way]["gpu_hours_redone"] for c in clusters)
        return [h, f"{h:,} GPU hours"]

    kills = {}
    for way in ("safe", "plain"):
        r = read(f"chaos-{way}.json")
        bad = len(r["wrong_models"]) + len(r["could_not_restart"])
        kills[way] = {"jobs": r["jobs"], "kills": r["kills"], "right": r["jobs"] - bad}
    data = {
        "recordings": [
            handover(
                read("recordings/handover.json"),
                read("cluster.json")["owner takes cards back"][ROUND],
            )
        ],
        "kills": kills,
        "wait": [
            ["Fixed shares", *wait("fixed")],
            ["Lending", *wait("lending")],
            ["With this project", *wait("this"), 1],
        ],
        "redone": [
            ["Fixed shares", 0, "None"],
            ["Lending", *redone("lending")],
            ["With this project", *redone("this"), 1],
        ],
    }
    if cut := read("recordings/machine.json"):
        after = read("cluster.json")["machine drops off the network"][0]["running_again_after_s"]
        data["recordings"].append(machine(cut["copies"], after))
    html = (HERE / "template.html").read_text()
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    (HERE / "index.html").write_text(html.replace("/*DATA*/null", text))
    print("wrote page/index.html", len(html) + len(text))


if __name__ == "__main__":
    main()
