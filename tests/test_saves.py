import json
import random
import threading
import time

import pytest

from gpushare.saves import OutOfTime, SaveStore, Superseded


def test_restart_finds_the_newest_save(tmp_path):
    store = SaveStore(tmp_path)
    run = store.claim()
    store.write(run, 10, b"ten")
    store.write(run, 20, b"twenty")
    assert store.newest_good().step == 20


def test_a_save_cut_off_halfway_is_ignored(tmp_path):
    store = SaveStore(tmp_path)
    run = store.claim()
    store.write(run, 10, b"good")
    (tmp_path / "run-000001" / "step-000000020.pt").write_bytes(b"half of a sa")
    assert store.newest_good().step == 10


@pytest.mark.parametrize("damage", [b"gooX", b"goo", b""])
def test_a_damaged_save_falls_back_to_the_one_before(tmp_path, damage):
    store = SaveStore(tmp_path)
    run = store.claim()
    store.write(run, 10, b"older")
    store.write(run, 20, b"good").path.write_bytes(damage)
    assert store.newest_good().step == 10


def test_a_damaged_note_falls_back_to_the_one_before(tmp_path):
    store = SaveStore(tmp_path)
    run = store.claim()
    store.write(run, 10, b"older")
    store.write(run, 20, b"newer").path.with_suffix(".json").write_text("{")
    assert store.newest_good().step == 10


def test_running_out_of_time_keeps_the_old_save(tmp_path):
    store = SaveStore(tmp_path)
    run = store.claim()
    store.write(run, 10, b"older")
    with pytest.raises(OutOfTime):
        store.write(run, 20, b"newer", deadline=time.monotonic() - 1)
    assert store.newest_good().step == 10


def test_an_old_copy_cannot_save_once_a_new_one_has_started(tmp_path):
    store = SaveStore(tmp_path)
    old = store.claim()
    store.write(old, 10, b"ten")
    store.claim()
    with pytest.raises(Superseded):
        store.write(old, 99, b"late")


def test_an_old_copy_already_past_the_check_still_cannot_win(tmp_path, monkeypatch):
    """The nasty order: the old copy passes its check, freezes, and wakes up after the restart."""
    store = SaveStore(tmp_path)
    old = store.claim()
    store.write(old, 10, b"ten")
    new = store.claim()
    store.write(new, 15, b"new work")
    monkeypatch.setattr(store, "check_current", lambda run: None)
    store.write(old, 99, b"late")
    assert (store.newest_good().run, store.newest_good().step) == (new, 15)


def test_an_old_copy_whose_folder_was_tidied_stops(tmp_path, monkeypatch):
    store = SaveStore(tmp_path)
    old = store.claim()
    new = store.claim()
    store.write(new, 1, b"a")
    store.write(new, 2, b"b")
    monkeypatch.setattr(store, "check_current", lambda run: None)
    with pytest.raises(Superseded):
        store.write(old, 99, b"late")
    assert store.newest_good().step == 2


def test_only_one_process_gets_each_number(tmp_path):
    got = []
    threads = [
        threading.Thread(target=lambda: got.append(SaveStore(tmp_path).claim())) for _ in range(40)
    ]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(got) == list(range(1, 41))


def test_tidying_never_leaves_nothing_to_restart_from(tmp_path):
    rng = random.Random(3)
    store = SaveStore(tmp_path)
    best = 0
    for _ in range(60):
        run = store.claim()
        start = store.newest_good()
        assert (start.step if start else 0) >= best
        step = start.step if start else 0
        for _ in range(rng.randint(0, 4)):
            step += 1
            store.write(run, step, json.dumps(step).encode())
            assert store.newest_good().step == step
        best = step
