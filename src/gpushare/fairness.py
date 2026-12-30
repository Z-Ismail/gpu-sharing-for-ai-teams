"""Which borrowing job should stop first? Pure rules, no Kubernetes, so they're easy to test.

Kueue already picks who to stop: lowest priority first, then the newest. This adds one thing it
can't see, which is how much work each job would lose, by nudging priorities within a small range.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Policy:
    # Unsaved work counts up to here. A job that goes longer without saving loses its protection,
    # so nobody gains by never saving. Set it to about twice how often jobs are expected to save:
    # any lower and well-behaved jobs are stopped just before their next save, the worst moment.
    protect_up_to_s: int = 7200
    # Starting again isn't free, and a job that saves often shouldn't be picked every time.
    # Each recent interruption counts as this much extra work.
    per_interruption_s: int = 300


def nudge(unsaved_s: float, recent_interruptions: int, policy: Policy) -> int:
    """How much to add to the job's priority: from -protect_up_to_s (stop first) up to 0.

    Time, not time multiplied by GPUs. To free 8 GPUs, stopping one 8-GPU job that is a minute
    past its save loses the same as stopping two 4-GPU jobs that are, so size mustn't matter.
    """
    worth = 0.0 if unsaved_s > policy.protect_up_to_s else max(unsaved_s, 0)
    worth += recent_interruptions * policy.per_interruption_s
    return -policy.protect_up_to_s + int(min(worth, policy.protect_up_to_s))
