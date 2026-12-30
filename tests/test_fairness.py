from gpushare.fairness import Policy, nudge

P = Policy(protect_up_to_s=1800, per_interruption_s=300)


def test_least_to_lose_goes_first():
    assert nudge(30, 0, P) < nudge(900, 0, P)


def test_never_saving_does_not_help():
    assert nudge(1801, 0, P) == nudge(0, 0, P)


def test_the_same_job_is_not_picked_every_time():
    assert nudge(30, 2, P) > nudge(300, 0, P)


def test_stays_inside_its_range():
    values = [nudge(u, n, P) for u in (-5, 0, 1800, 1e9) for n in (0, 3, 500)]
    assert min(values) == -1800 and max(values) == 0
