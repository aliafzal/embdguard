"""run_ranks reports ranks that fail or hang, instead of passing or waiting forever."""
import time

import pytest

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
