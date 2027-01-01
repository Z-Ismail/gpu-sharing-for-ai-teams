# GPU Sharing for AI Teams

Teams lend out graphics cards (GPUs) they aren't using, and get them back in seconds without anyone losing training work. Built with Kubernetes, Kueue, Python, PyTorch, Helm, Prometheus and Grafana.

**The problem.** The fraud team has 12 GPUs and isn't using them this week. The search team could borrow them for a three-day training job. But when the fraud team wants them back, the search job is stopped and goes back to its last save, or finds that save broken. After that happens twice nobody wants to borrow, and expensive GPUs sit idle.

**What this does.** It asks the borrowing job to save, reads the save back to check it, and only then hands over the GPUs. The job carries on later, and ends with exactly the model it would have had if nothing had happened.

It's built on Kubernetes and [Kueue](https://kueue.sigs.k8s.io), which already handles queues and borrowing. This adds the part Kueue can't see: whether the work was safely saved.

![A terminal beside a Grafana dashboard. Two borrowing jobs have saved and stopped with no work to redo, and the owner's urgent jobs are running on their GPUs.](docs/handover.jpg)

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/architecture-dark.png">
  <img src="docs/architecture-light.png" alt="The fraud team asks Kueue for 8 GPUs. Kueue stops a borrowing job, which saves to shared storage. Kueue then starts the fraud team's job. The controller reads the saves, tells Kueue which job has least to lose, and sends measurements to Prometheus and Grafana.">
</picture>

1. The fraud team asks for 8 of its GPUs back.
2. Kueue picks borrowers to stop. The controller has already told it which have the least unsaved work.
3. Each borrower finishes its current step, saves, and reads the save back to check it.
4. The fraud team's job starts as soon as the borrowers have left. They get 60 seconds at most by default.
5. When GPUs are free again, the borrowers carry on from the step they saved.

[docs/design.md](docs/design.md) explains each decision, what else was considered and what it costs.

## Results

### Breaking it on purpose

25 real PyTorch jobs were killed over and over: politely, instantly, in the middle of a save, and by freezing one copy while a second started. The same was done to the usual way of saving, one file overwritten each time.

| | This project | Usual way |
| --- | --- | --- |
| Times killed | 300 | 71 |
| Jobs that finished with exactly the right model | **25 of 25** | 6 of 25 |
| Jobs that could never start again | 0 | 19 |

The whole test was run three times. All 25 jobs came out right every time, and these are the figures from the last run. The usual way was killed fewer times because most of its jobs broke early on. The test is deliberately harsh: jobs save more than once a second, so kills often land in the middle of a save.

### On a real cluster

A Kubernetes test cluster of 3 machines, each with 8 simulated GPUs. All 24 were lent to six training jobs when each test began, except the last, which used one job.

| Test | Rounds | What happened |
| --- | --- | --- |
| The owner wants 8 GPUs back | 6 | It had them in 2.6 to 2.7 seconds. Nothing was repeated |
| The controller is killed during a handover | 3 | 2.7 to 2.8 seconds. Nothing was repeated |
| Borrowers are given no time to save | 2 | They went back to their last regular save and repeated 317 and 335 steps of training |
| A machine drops off the network | 2 | The job was running elsewhere after 60 and 63 seconds. The cut-off copy stopped itself 7 to 9 seconds later |
| A borrowing job that can't be stopped safely | 3 kinds | All refused when submitted |

Every job in every round ended with exactly the right model. These are small models that save in a moment. A real job would take as long as its save takes, up to the limit.

With Kubernetes' usual settings, an earlier test took almost 6 minutes to restart a job from a lost machine.

### Replaying 417,314 real jobs

[SenseTime's public record](https://github.com/S-Lab-System-Group/HeliosData) lists every GPU job on four of its clusters in 2020, 6,272 GPUs in all. The replay runs those jobs again with each way of sharing.

| | Fixed shares | Lending | Lending with this project |
| --- | --- | --- | --- |
| Average wait to start | 29 min | 1 min | 1 min |
| Average time to finish | 2 h 15 min | 1 h 47 min | 1 h 47 min |
| Work that had to be redone | none | 1,652 GPU hours | **67 GPU hours** |

- **Lending is what cuts the waiting. This project is what makes lending safe.** Most of the saving comes from saving before stopping. Choosing the job with least to lose helps much less: it takes 83 hours down to 67.
- **The lost hours are small next to the total.** Even with plain lending they're about 0.03% of all the work, because jobs are assumed to save every hour and every save is assumed to be good. The breaking test above shows what happens when it isn't.
- **It depends on saves finishing in time.** If every last-minute save failed, the replay loses 1,081 GPU hours, against 1,652 for plain lending.

## Try it

You need Docker, [kind](https://kind.sigs.k8s.io), kubectl and Helm. No GPUs: the cluster pretends to have 24.

```bash
scripts/cluster.sh                                    # 3 machines, Kueue and this project
kubectl apply -f examples/borrow.yaml                 # a job on borrowed GPUs
kubectl -n gpushare logs deploy/gpushare-controller -f
pip install pyyaml && python tests/cluster.py --saves data/saves   # the cluster tests, about 40 minutes
```

To make your own training loop safe to stop:

```python
from gpushare.training import SafeTraining

run = SafeTraining("/saves/my-job", model, optimizer, save_every_s=600, stop_limit_s=25)
for step in run.steps(total=10_000):
    train_one_step(step)
```

The other tests:

```bash
pip install -e ".[train,controller,dev]"
pytest
python tests/chaos.py --kills 300
python sim/replay.py --data data        # unzip HeliosData's data.zip here first
```

## Where things are

| Folder | What's in it |
| --- | --- |
| `src/gpushare` | Safe saves, the training loop helper, the controller and the fairness rules |
| `deploy/chart` | Helm chart: team queues, the controller, and rules that refuse unsafe jobs |
| `deploy/monitoring` | Prometheus and a Grafana dashboard for the test cluster |
| `tests` | Unit tests, the kill test and the cluster tests |
| `sim` | The replay of SenseTime's record |
| `page` | A step-through demo that replays the recorded runs. `python page/build.py` makes it |
| `results` | The numbers above, as the tests wrote them |

## Limits

- **The GPUs are simulated.** The training is real PyTorch, but it runs on ordinary processors with a very small model. Getting exactly the same model back may need extra settings on real GPUs.
- **One machine per job.** A job spread over several machines has to save on all of them together, and that isn't built.
- **Shared file storage only**, such as NFS. Object storage such as S3 isn't supported.
- **Very large models may not save in 60 seconds.** They fall back to their last regular save unless the limit is raised, and then owners wait longer.
- **Borrowers are first come, first served.** Nothing stops one team borrowing everything that's idle.
- **It relies on an early Kueue feature**, priority boost, which is off by default and could change.
- **The replay ignores which machine a GPU is in**, so real waits would be somewhat longer. How jobs save is assumed, because the record doesn't say.

## Data

SenseTime Helios traces, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): Hu et al., *Characterization and Prediction of Deep Learning Workloads in Large-Scale GPU Datacenters*, SC '21. The data isn't included here. `results/replay.json` is derived from it.

## Licence

The code is under the [MIT licence](LICENSE). `results/replay.json` comes from the SenseTime data above and keeps its CC BY 4.0 credit.
