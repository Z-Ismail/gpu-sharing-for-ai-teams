# How it works, and why

## What was already there

[Kueue](https://kueue.sigs.k8s.io) handles queues, team shares and borrowing, and tells borrowing jobs to stop when the owner needs its GPUs. This project doesn't replace any of that. It adds what Kueue can't see: whether a job's work was safely saved.

There are three parts:

| Part | Runs | Job |
| --- | --- | --- |
| `saves.py`, `training.py` | inside each training job | save safely, stop cleanly, carry on later |
| `controller.py` | once per cluster | check the saves, steer Kueue towards the job with least to lose, measure what was lost |
| `deploy/chart` | once per cluster | the queues, and rules that refuse a borrowing job that couldn't be stopped safely |

## Saving

**A save counts only once it has been read back.** The data is written first, read back and compared. A small note with its checksum is written last. If the job is killed at any point before that, the note is missing and the previous save is used.

**Each start of a job gets a higher number and its own folder.** Creating a folder is something only one process can win, so two copies can never share a number. Readers always prefer the highest number.

This matters when a machine drops off the network. Kubernetes can't tell a dead machine from one it can't reach, so it starts a second copy while the first may still be running. The first copy can only write to its old folder, which no longer counts, and it stops when it next tries to save. Engineers call this a fencing token.

*Instead of:* a lock with a time limit. A frozen process can wake up after its lock has run out and write anyway.

*The cost:* the storage has to be a shared file system where creating a folder is atomic, such as NFS. Object storage such as S3 would need a different way to claim a number.

## Handing cards back

1. An owner's job arrives and there aren't enough free GPUs.
2. Kueue picks borrowers to stop, lowest priority first. The controller has already lowered the priority of jobs that have just saved.
3. Kubernetes asks those jobs to stop. Each finishes its current step, saves, reads the save back and exits. If it runs out of time, the previous save stands.
4. The GPUs are free when the job's container exits, so the owner can't start before the borrower has finished saving.
5. Kueue puts the stopped job back in the queue. It carries on when there's room.

The owner's longest wait is the stop limit, 60 seconds by default, plus start-up time. A job asking for longer is refused when it's submitted.

**Kueue still makes the decision.** The controller only nudges priorities. If it crashes, lending carries on with the last nudges, and a new copy works everything out again from the cluster and the saves. It can read saves but not write them.

## Who stops first

The job with the least unsaved work, with two rules that keep it fair:

- **Never saving doesn't help.** Unsaved work protects a job for up to two hours by default. After that the protection is gone.
- **Saving often isn't punished for ever.** Each time a job is stopped, it's treated as having five more minutes to lose, for a day.

Two settings turned out to matter:

- **The borrowing queue mustn't let borrowers push each other out.** With Kueue's `withinClusterQueue: LowerPriority`, the nudges made waiting borrowers stop running ones. The chart sets `Never`.
- **The protection limit has to be longer than the gap between saves.** At 30 minutes, with jobs saving hourly, jobs were stopped in the half hour before their next save. In the replay, one cluster's lost work more than doubled compared with Kueue's own rule. It's now about twice the expected gap.

## Finding a lost machine sooner

Kubernetes waits about 6 minutes before it restarts a job from a machine it can't reach. That's cautious, because restarting too soon can leave two copies running. Two copies are harmless here, so borrowing jobs wait 10 seconds after Kubernetes notices instead of 300.

## The replay

`sim/replay.py` replays real jobs against simulated GPUs, using the same fairness code as the controller. The jobs, sizes, lengths, teams and shares are real. How often jobs save, how long a save takes and how often it fails are assumptions, and the results include runs with other values.

It's a model of Kueue's rules, not Kueue itself. As a check, its waits under fixed shares can be compared with the waits in the record, which came from a different scheduler:

| Cluster | Average wait in the record | In the replay, fixed shares |
| --- | --- | --- |
| Earth | 0.08 h | 0.08 h |
| Saturn | 0.12 h | 0.22 h |
| Uranus | 0.95 h | 0.94 h |
| Venus | 0.33 h | 1.08 h |

Two match closely. Saturn waits about twice as long in the replay and Venus three times, so the replay overstates how bad fixed shares were there.
