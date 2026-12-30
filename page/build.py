"""Builds page/index.html from the recordings and results. Run: python page/build.py"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
ROUND = 1  # recordings/handover.json is round back1


def read(name):
    return json.loads((RESULTS / name).read_text())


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
            c |= {"name": "Fraud’s own job", "owner": True}
            continue
        if c["job"] not in names:
            names[c["job"]] = next(letters)
        c["name"] = f"{c['team'].title()} {names[c['job']]}"
    return copies


def mark(c, event):
    return next((m for m in c["marks"] if m["event"] == event), None)


def beat(t, play, say, more="", **extra):
    """One step of the demo: starts at recorded time t and takes `play` seconds on screen."""
    return {"t": round(t, 2), "play": play, "say": say, "more": more, **extra}


def handover(recording, result):
    copies = [c for c in recording["copies"] if c["start"] is not None and c["end"] is not None]
    copies = name(place(copies))
    owners = [c for c in copies if c.get("owner")]
    stopped = [c for c in copies if mark(c, "asked_to_stop")]
    back = [c for c in copies if c["steps"] and c["steps"][0][1] > 0]
    ready = max(c["start"] for c in owners)
    asked = result["asked_at"] - recording["zero"]
    stop = min(mark(c, "asked_to_stop")["t"] for c in stopped)
    assert result["steps_redone"] == 0 and result["all_models_right"]
    assert asked < stop < ready and len(stopped) == len(back) == 2
    for c in back:  # each carried on from the step it had saved
        was = next(o for o in stopped if o["job"] == c["job"])
        assert c["steps"][0][1] == mark(was, "asked_to_stop")["step"]
    end = max(c["end"] for c in copies)
    first = max(c["start"] for c in copies if c["start"] < asked)
    story = [
        beat(
            first + 0.1,
            5,
            "Nobody needs their own cards right now, so all 24 are lent out.",
            "Six training jobs, four cards each.",
        ),
        beat(
            asked,
            2,
            "The fraud team wants 8 of its cards back.",
            "Every card is busy, so two of the borrowers have to stop.",
        ),
        beat(
            stop,
            4,
            "Both borrowers save first, and each save is read back to check it.",
            "Only then do they let go of the cards.",
        ),
        beat(
            ready,
            4,
            f"The fraud team has its cards {result['owner_waited_s']:.1f} seconds after asking.",
            "The two stopped jobs wait their turn.",
        ),
        beat(
            min(c["start"] for c in back),
            8,
            "When cards are free again, both carry on from the exact step they’d reached.",
            "Nothing had to be repeated.",
        ),
        beat(
            end - 0.2,
            1,
            "All six finish with exactly the right model.",
            "Each one matches a job that was never interrupted.",
        ),
    ]
    return {
        "title": "Hand cards back",
        "end": round(end + 0.5, 2),
        "asked": round(asked, 2),
        "copies": copies,
        "story": story,
    }


def machine(recording, result):
    copies = name(place(recording["copies"]))
    old, new = copies
    cut = new["start"] - result["running_again_after_s"]
    late, done = mark(old, "superseded"), mark(new, "done")
    assert result["model_right"] and late["t"] > new["start"]
    old |= {"name": "First copy", "end": late["t"]}
    new["name"] = "Second copy"
    story = [
        beat(
            max(cut - 8, 0.1), 4, "One job is training on borrowed cards.", "It saves as it goes."
        ),
        beat(
            cut,
            7,
            f"Machine {old['machine']} drops off the network.",
            "The job on it is still running, but Kubernetes can’t tell.",
        ),
        beat(
            new["start"],
            6,
            f"After {result['running_again_after_s']:.0f} seconds, a second copy starts "
            "somewhere else.",
            f"It carries on from step {new['steps'][0][1]:,}. Two copies are now running, which "
            "is how saves can get ruined.",
        ),
        beat(
            late["t"],
            6,
            "The first copy sees it’s been replaced, and stops itself.",
            "Each start gets its own numbered folder, so it could never touch the new saves.",
        ),
        beat(
            done["t"] - 0.1,
            1,
            "The job finishes with exactly the right model.",
            "With Kubernetes’ usual settings, the restart alone took almost 6 minutes in an "
            "earlier test.",
        ),
    ]
    return {
        "title": "Lose a machine",
        "end": round(done["t"] + 0.5, 2),
        "copies": copies,
        "story": story,
        "cut": {"machine": old["machine"], "t": round(cut, 2)},
    }


def main():
    cluster, replay = read("cluster.json"), read("replay.json")["clusters"].values()
    safe, plain, company = (
        read(f"recordings/{n}.json") for n in ("kills-safe", "kills-plain", "company")
    )

    def redone(way):
        return sum(c["ways"][way]["gpu_hours_redone"] for c in replay)

    def right(lives):
        return sum(j["end"] == "right" for j in lives)

    def kills(lives):
        return sum(len(j["kills"]) for j in lives)

    end = max(j["points"][-1][0] for j in safe + plain) + 0.5
    average = {k: sum(v) / len(v) for k, v in company["waiting"].items()}
    days = round(len(company["waiting"]["fixed"]) / 24)
    stuck = sum(j["end"] == "stuck" for j in plain)
    data = {
        "recordings": [
            handover(read("recordings/handover.json"), cluster["owner takes cards back"][ROUND]),
            machine(read("recordings/machine.json"), cluster["machine drops off the network"][0]),
        ],
        "lives": {"safe": safe, "plain": plain, "end": end, "steps": 900},
        "killStory": [
            beat(
                0,
                16,
                "The same training jobs, killed over and over. Every orange line is a kill.",
                "Halfway through a save, without warning, or frozen while a second copy starts.",
            ),
            beat(
                end,
                1,
                f"With checked saves, {right(safe)} of {len(safe)} finish exactly right. "
                f"The usual way, {right(plain)} of {len(plain)}.",
                f"The other {stuck} can never start again: their only save is broken. It’s a harsh test, "
                "with a save more than once a second.",
            ),
        ],
        "company": {"waiting": company["waiting"], "average": average},
        "companyStory": [
            beat(
                0,
                6,
                f"{company['about']['jobs']:,} real jobs over {days} days, each team using only "
                "its own cards.",
                f"One of SenseTime’s clusters, replayed on {company['about']['gpus']:,} simulated "
                "cards.",
            ),
            beat(
                1,
                6,
                "The same jobs, with idle cards lent out.",
                f"On average {average['this']:.0f} jobs are waiting instead of "
                f"{average['fixed']:.0f}.",
            ),
            beat(
                2.02,
                1,
                "Lending cuts the wait. Saving first stops the borrowers paying for it.",
                f"Work repeated falls from {redone('lending'):,} GPU hours to {redone('this')}.",
            ),
        ],
        "redone": {"lending": redone("lending"), "this": redone("this")},
    }
    html = (HERE / "template.html").read_text()
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    (HERE / "index.html").write_text(html.replace("/*DATA*/null", text))
    print("wrote page/index.html", len(html) + len(text))


if __name__ == "__main__":
    main()
