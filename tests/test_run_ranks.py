"""run_ranks reports ranks that fail or hang, instead of passing or waiting forever.

It also never hides that a check on GPUs did not run on them. No test here needs a GPU.
"""
import runpy
import time
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from tests import sharded


def fail_on_rank_1(rank):
    if rank == 1:
        raise ValueError("rank 1 failed")
    time.sleep(60)  # as a rank does that waits for the failed one


def hang(rank):
    time.sleep(60)


def test_a_failed_rank_fails_the_test():
    with pytest.raises(Exception, match="rank 1 failed"):
        sharded.run_ranks(fail_on_rank_1, 2, 2)


def test_ranks_that_hang_fail_the_test(monkeypatch):
    monkeypatch.setattr(sharded, "TIME_LIMIT", 3)
    with pytest.raises(pytest.fail.Exception, match="not done after 3 seconds"):
        sharded.run_ranks(hang, 2, 2)


def rank_function(rank):
    raise AssertionError("no rank should have been started")


@contextmanager
def expect_failure(match):
    """Expect pytest.fail. With pytest.raises alone, a skip would skip the test instead."""
    try:
        with pytest.raises(pytest.fail.Exception, match=match):
            yield
    except pytest.skip.Exception as skipped:
        pytest.fail(f"skipped instead of failing: {skipped}")


def test_gpus_are_asked_for_but_missing(monkeypatch):
    monkeypatch.setattr(sharded, "DEVICE", "cuda")
    for n_gpus in (0, 1):
        monkeypatch.setattr(torch.cuda, "device_count", lambda: n_gpus)
        with expect_failure(f"has {n_gpus}"):
            sharded.run_ranks(rank_function, 2, 2)


def test_torchrec_that_does_not_load_fails_with_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(sharded, "examples", lambda: pytest.skip("no TorchRec"))
    monkeypatch.setattr(sharded, "DEVICE", "cuda")
    with expect_failure("no TorchRec"):
        sharded.run_ranks(rank_function, 2, 2)
    # Also for a test that would be skipped for its number of ranks
    with expect_failure("no TorchRec"):
        sharded.run_ranks(rank_function, 4, 2)
    monkeypatch.setattr(sharded, "DEVICE", "cpu")
    with pytest.raises(pytest.skip.Exception, match="no TorchRec"):
        sharded.run_ranks(rank_function, 2, 2)


def test_more_ranks_than_gpus_is_skipped(monkeypatch):
    monkeypatch.setattr(sharded, "DEVICE", "cuda")
    monkeypatch.setattr(sharded, "examples", lambda: None)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(pytest.skip.Exception, match="4 ranks.* 2 GPUs"):
        sharded.run_ranks(rank_function, 4, 2)


def test_two_hosts_are_skipped_on_gpus(monkeypatch):
    started = []

    def spawn(fn, args, nprocs, join):
        started.append(nprocs)
        return SimpleNamespace(join=lambda timeout: True, processes=[])

    monkeypatch.setattr(sharded.mp, "spawn", spawn)
    monkeypatch.setattr(sharded, "examples", lambda: None)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(sharded, "DEVICE", "cuda")
    with pytest.raises(pytest.skip.Exception, match="2 hosts"):
        sharded.run_ranks(rank_function, 4, 2)
    assert started == []
    sharded.run_ranks(rank_function, 4, 4)
    assert started == [4]
    sharded.run_ranks(rank_function, 4, 2, device="cpu")
    assert started == [4, 4]


def test_unknown_device_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="'gpu'.*'cpu' or 'cuda'"):
        sharded.run_ranks(rank_function, 2, 2, device="gpu")
    # The variable is refused as soon as a test file imports the helpers
    monkeypatch.setenv("EMBEDGUARD_TEST_DEVICE", "gpu")
    with pytest.raises(ValueError, match="EMBEDGUARD_TEST_DEVICE.*'cpu' or 'cuda'"):
        runpy.run_path(sharded.__file__)


@pytest.mark.parametrize("device, expected", [
    ("cuda", [("set_device", torch.device("cuda", 3)), ("init", "nccl", 3, 4)]),
    ("cpu", [("init", "gloo", 3, 4)]),
])
def test_ranks_start_on_the_device(monkeypatch, device, expected):
    # Rank 3 is the second one of its host, so its GPU must not follow LOCAL_RANK
    calls = []
    monkeypatch.setattr(torch.cuda, "set_device", lambda gpu: calls.append(("set_device", gpu)))
    monkeypatch.setattr(
        dist, "init_process_group",
        lambda backend, init_method, rank, world_size: calls.append(
            ("init", backend, rank, world_size)
        ),
    )
    monkeypatch.setattr(sharded, "DEVICE", "cuda")  # the parameter wins
    for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE"):
        monkeypatch.setenv(name, "unset")  # so that they are restored
    sharded._join_group(3, 4, 2, "store", device)
    assert calls == expected
    assert sharded.rank_device() == torch.device(*(("cuda", 3) if device == "cuda" else ("cpu",)))
