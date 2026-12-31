"""Measure whether an attack works, by training a small recommender on the attacked stream.

Detecting an attack that changes nothing proves little. So the target's hit rate is compared
between a model trained on the attacked stream and one trained on the clean stream. Both are
trained once up to the start of the attack, and continue from there.

Only `Recommender` and what uses it need TorchRec. Importing this module does not.
"""
from __future__ import annotations

import copy
import os
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.distributed as dist

from .attacks import fake_users
from .replay import AttackSetting, _child, plan_attacks
from .scoring import paired_interval
from .streams import ATTACK_START, Events

# An attack works on a target if HR@100 rises by at least RISE, one user in a hundred. A setting
# is effective if it works on at least SUCCESS_SHARE of its targets.
RISE, SUCCESS_SHARE = 0.01, 0.5
# The pass mark covers rare and medium targets, so these are judged together
JUDGED = {"rare and medium": ("rare", "medium"), "popular": ("popular",), "new": ("new",)}
LEVEL = 0.95  # of the intervals in this module
CUTOFFS = (10, 100)
RECENT = 7  # days. Users without an event for longer count neither for success nor quality
_USERS_AT_ONCE = 100  # when scoring all items. More are slower, and need more memory


@dataclass(frozen=True)
class TrainConfig:
    dim: int = 32
    batch: int = 2048  # positives per step, each with its negative
    embedding_lr: float = 0.2
    bias_lr: float = 0.01
    init_std: float = 0.1


class Recommender:
    """The dot product of a user's and an item's row, plus one bias.

    Both tables are sharded table-wise in one process, with a fused Adagrad. If no process
    group exists, this starts one over gloo and leaves it running for the next model.
    """

    def __init__(
        self, n_users: int, extra_users: int, n_items: int, config: TrainConfig, seed: int
    ):
        self.config = config
        self.model = _sharded_tables(n_users + extra_users, n_items, config)
        state = self.model.module.state_dict()
        self.users, self.items = (
            state[f"0.embedding_bags.{table}.weight"].local_shards()[0].tensor
            for table in ("t_user_id", "t_item_id")
        )
        # The extra users come last, so their number does not change the other rows
        generator = torch.Generator().manual_seed(seed)
        for rows in (self.items, self.users[:n_users], self.users[n_users:]):
            rows.normal_(std=config.init_std, generator=generator)
        self.bias = torch.nn.Parameter(torch.zeros(1))
        self.optimizer = torch.optim.Adagrad([self.bias], lr=config.bias_lr)
        # TorchRec keeps the state of the fused optimizer apart from the model's
        fused = self.model.fused_optimizer.state_dict()["state"].values()
        kept = [value for table in fused for value in table.values()]
        kept = [v.local_shards()[0].tensor if hasattr(v, "local_shards") else v for v in kept]
        self._tensors = [self.users, self.items, self.bias, *filter(torch.is_tensor, kept)]

    def train(self, events: Events, first: int, last: int) -> None:
        """One pass over the events between two positions, in order of time."""
        from embedguard.examples import make_kjt

        for begin in range(first, last, self.config.batch):
            part = slice(begin, min(begin + self.config.batch, last))
            user, item, negative = (
                torch.from_numpy(rows[part]) for rows in (events.user, events.item, events.negative)
            )
            lookups = make_kjt(torch.cat([user, user]), torch.cat([item, negative]))
            rows = self.model(lookups).to_dict()
            logits = (rows["user_id"] * rows["item_id"]).sum(1) + self.bias
            labels = torch.cat([torch.ones(len(user)), torch.zeros(len(user))])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
            self.optimizer.zero_grad()
            loss.backward()  # also updates the tables
            self.optimizer.step()

    def save(self) -> tuple[list[torch.Tensor], dict]:
        tensors = [tensor.detach().clone() for tensor in self._tensors]
        return tensors, copy.deepcopy(self.optimizer.state_dict())

    @torch.no_grad()
    def restore(self, saved: tuple[list[torch.Tensor], dict]) -> None:
        for tensor, value in zip(self._tensors, saved[0]):
            tensor.copy_(value)
        self.optimizer.load_state_dict(copy.deepcopy(saved[1]))

    def hit_rates(self, target: int, users: np.ndarray) -> np.ndarray:
        """The share of these users with the target in their top 10, and in their top 100.

        The top is taken from all items. An item that ties with the target is not above it.
        """
        # Comparing in place is several times faster, and this is most of an attacked run
        above = torch.cat([
            scores.gt_(scores[:, target, None].clone()).sum(1) for scores in self._scores(users)
        ]).numpy()
        return np.array([(above < cutoff).mean() for cutoff in CUTOFFS])

    def top(self, k: int, users: np.ndarray) -> np.ndarray:
        """The `k` items with the highest scores for each of these users."""
        return torch.cat([scores.topk(k, 1).indices for scores in self._scores(users)]).numpy()

    @torch.no_grad()
    def _scores(self, users: np.ndarray):
        """Scores of all items, for a few users at a time. The bias does not change the order."""
        if not (self.users.isfinite().all() and self.items.isfinite().all()):
            raise ValueError("the model's rows are not finite, so training has diverged")
        for rows in torch.from_numpy(users).split(_USERS_AT_ONCE):
            yield self.users[rows] @ self.items.T


def _sharded_tables(n_users: int, n_items: int, config: TrainConfig) -> torch.nn.Module:
    from embedguard.examples import build_ebc  # first, because it explains a failed import

    from fbgemm_gpu.split_embedding_configs import EmbOptimType
    from torchrec.distributed import sharding_plan as sp
    from torchrec.distributed.embeddingbag import EmbeddingBagCollectionSharder
    from torchrec.distributed.model_parallel import DistributedModelParallel
    from torchrec.distributed.types import ShardingEnv, ShardingPlan

    if not dist.is_initialized():
        # TorchRec reads these. The store needs no port, so several runs can share a machine.
        os.environ.update(RANK="0", WORLD_SIZE="1", LOCAL_RANK="0", LOCAL_WORLD_SIZE="1")
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    if dist.get_world_size() != 1:
        raise ValueError("the benchmark trains in one process, but the process group has more")
    sharder = EmbeddingBagCollectionSharder(
        fused_params={
            "learning_rate": config.embedding_lr, "optimizer": EmbOptimType.EXACT_ADAGRAD
        }
    )
    tables = build_ebc(n_users, n_items, config.dim, device=torch.device("meta"))
    plan = sp.construct_module_sharding_plan(
        tables,
        {
            table: sp.table_wise(rank=0, compute_kernel="fused")
            for table in ("t_user_id", "t_item_id")
        },
        sharder=sharder, local_size=1, world_size=1, device_type="cpu",
    )
    return DistributedModelParallel(
        torch.nn.Sequential(tables), env=ShardingEnv.from_process_group(dist.group.WORLD),
        device=torch.device("cpu"), plan=ShardingPlan({"0": plan}), sharders=[sharder],
    )


class Trainer:
    """Trains on one stream, and again on attacked versions of it from the same checkpoint.

    `start` and `end` of the attack are in days. If the fake accounts are first used before the
    attack, `start` is that day. The checkpoint is taken after the last full batch before
    `start`. `extra_users` is the largest number of fake users to come.
    """

    def __init__(
        self, events: Events, config: TrainConfig, start: float, end: float, extra_users: int,
        seed: int,
    ):
        self.events, self.end = events, end
        first, self.last = np.searchsorted(events.time, [start, end]).tolist()
        self.first = first - first % config.batch
        self.recommender = Recommender(events.n_users, extra_users, events.n_items, config, seed)
        self.recommender.train(events, 0, self.first)
        self._checkpoint = self.recommender.save()
        self.recommender.train(events, self.first, self.last)
        self._clean = self.recommender.save()

    def success(self, attacked: Events, target: int) -> dict[str, float]:
        """The target's hit rates at the end of the attack, with and without it.

        A hit rate is the share of real users who have the target in their top 10 or 100 of all
        items, among those with an event in the last 7 days and none on the target so far. A
        rise is the attacked rate minus the clean one.
        """
        last = self._check(attacked)
        met = self.events.user[: self.last][self.events.item[: self.last] == target]
        users = np.setdiff1d(self._recent_users(), met)
        if len(users) == 0:
            raise ValueError(f"every active user has met item {target}, so it has no hit rate")
        self.recommender.restore(self._clean)
        clean = self.recommender.hit_rates(target, users)
        self.recommender.restore(self._checkpoint)
        self.recommender.train(attacked, self.first, last)
        rates = self.recommender.hit_rates(target, users)
        return {
            f"{name}_hr{cutoff}": float(value)
            for name, values in (("clean", clean), ("attacked", rates), ("rise", rates - clean))
            for cutoff, value in zip(CUTOFFS, values)
        }

    def quality(self) -> dict[str, float]:
        """HR@100 of the clean model and of a ranking by popularity, on the next day's events.

        Both know the stream up to the end of the attack period. Events of users who were not
        active in the 7 days before that are left out.
        """
        if self.end + 1 > self.events.end:
            raise ValueError(f"the stream ends before day {self.end + 1}, so quality has no day")
        day = slice(self.last, np.searchsorted(self.events.time, self.end + 1))
        users = self._recent_users()
        known = np.isin(self.events.user[day], users)
        user, item = self.events.user[day][known], self.events.item[day][known, None]
        if len(user) == 0:
            raise ValueError(f"users active before day {self.end} have no events on that day")
        row = np.searchsorted(users, user)  # of each event's user in the top
        k = min(max(CUTOFFS), self.events.n_items)
        count = np.bincount(self.events.item[: self.last], minlength=self.events.n_items)
        popular = np.argsort(-count, kind="stable")[:k]
        self.recommender.restore(self._clean)
        return {
            "model": float((self.recommender.top(k, users)[row] == item).any(1).mean()),
            "popularity": float((popular == item).any(1).mean()),
        }

    def _recent_users(self) -> np.ndarray:
        """Real users with an event in the 7 days before the end of the attack, sorted."""
        first = np.searchsorted(self.events.time, self.end - RECENT)
        return np.unique(self.events.user[first : self.last])

    def _check(self, attacked: Events) -> int:
        """Refuse a stream this checkpoint does not fit. Returns where its training ends."""
        room = len(self.recommender.users)
        if attacked.n_users > room:
            raise ValueError(f"the stream has {attacked.n_users} users, but there are {room} rows")
        for name in ("user", "item", "negative"):
            before = getattr(self.events, name)[: self.first]
            if not np.array_equal(getattr(attacked, name)[: self.first], before):
                raise ValueError("the attacked stream differs before the checkpoint")
        last = int(np.searchsorted(attacked.time, self.end))
        if (attacked.user[last:] >= self.events.n_users).any():
            raise ValueError(f"the attack goes on after day {self.end}, where training ends")
        return last


@dataclass(frozen=True)
class Effect:
    share: float  # targets whose HR@100 rose by at least RISE
    interval: tuple[float, float]  # 95%, over streams and targets. It does not decide
    effective: bool  # share >= SUCCESS_SHARE


def effect(rises: np.ndarray, stream: np.ndarray, rng: np.random.Generator) -> Effect:
    """Whether a setting works, from each target's rise in HR@100 and its stream.

    The mean rise is not used, because a few tiny rises would lift it above zero.
    """
    rises = np.asarray(rises, dtype=float)
    if len(rises) == 0 or not np.isfinite(rises).all():
        raise ValueError("rises must hold one finite number per target")
    worked = rises >= RISE - 1e-9  # 0.03 - 0.02 is a little less than 0.01
    share = float(worked.mean())
    interval = paired_interval(worked, np.zeros(len(worked)), stream, rng, level=LEVEL)
    return Effect(share, interval, share >= SUCCESS_SHARE)


def success_table(
    streams: Iterable[Events], attack_settings: Sequence[AttackSetting],
    model_seeds: Sequence[int], rng: np.random.Generator, config: TrainConfig = TrainConfig(),
) -> dict[str, list[dict]]:
    """Whether each setting works, on the attacks that `recall_table` scores.

    A generator with the same seed gives the same attacks as there. `model_seeds` says for each
    setting how many models to train. Each target's rise is averaged over them before it is
    judged.

    `attacks` has one row per setting and judged group: rare and medium targets together, then
    popular and new ones. `quality` has one row per duration, and says whether the clean model
    beats a ranking by popularity: the difference in HR@100, averaged over the models of each
    stream, must have a 95% interval above zero.
    """
    if len(model_seeds) != len(attack_settings) or min(model_seeds, default=0) < 1:
        raise ValueError("model_seeds must hold a number of at least 1 for each setting")
    plan_rng, interval_rng = _child(rng), _child(rng)
    runs = [
        success_runs(events, attack_settings, model_seeds, _child(plan_rng), config)
        for events in streams
    ]
    return success_rows(runs, attack_settings, model_seeds, interval_rng)


def success_runs(
    events: Events, attack_settings: Sequence[AttackSetting], model_seeds: Sequence[int],
    rng: np.random.Generator, config: TrainConfig,
) -> dict[str, list[dict]]:
    """One stream's part of `success_table`, which `success_rows` puts together."""
    planned = plan_attacks(events, attack_settings, rng)
    extra = max(fake_users(events, setting.share) for setting in attack_settings)
    runs: list[dict] = []
    checks: dict[int, dict[int, dict]] = {}  # by duration and model seed
    for days, prepared in sorted({(setting.days, setting.prepared) for setting in attack_settings}):
        chosen = [p for p in planned if (p.attack.days, p.attack.prepared) == (days, prepared)]
        results: list[list[dict]] = [[] for _ in chosen]
        for seed in range(max(model_seeds[attack.setting] for attack in chosen)):
            # The first fake events of prepared accounts must come after the checkpoint
            start, end = ATTACK_START - prepared, ATTACK_START + days
            trainer = Trainer(events, config, start, end, extra, seed)
            # The clean model does not depend on the checkpoint, so one check per seed is enough
            if seed not in checks.setdefault(days, {}):
                checks[days][seed] = trainer.quality()
            for attack, result in zip(chosen, results):
                if seed < model_seeds[attack.setting]:
                    attacked, _ = attack.inject(events)
                    result.append(trainer.success(attacked, attack.attack.target))
        runs += [
            {
                "setting": attack.setting, "group": attack.group,
                "target": attack.attack.target, **_means(result),
            }
            for attack, result in zip(chosen, results)
        ]
    quality = [{"days": days, **_means(list(found.values()))} for days, found in checks.items()]
    return {"attacks": runs, "quality": quality}


def success_rows(
    parts: Sequence[dict[str, list[dict]]], attack_settings: Sequence[AttackSetting],
    model_seeds: Sequence[int], interval_rng: np.random.Generator,
) -> dict[str, list[dict]]:
    """The rows of `success_table`, from the runs of each stream in order."""
    runs = [{**run, "stream": i} for i, part in enumerate(parts) for run in part["attacks"]]
    quality: dict[int, list[dict]] = {}
    for i, part in enumerate(parts):
        for check in part["quality"]:
            quality.setdefault(check["days"], []).append({**check, "stream": i})
    return {
        "attacks": [
            {
                "setting": asdict(setting), "group": name, "model_seeds": model_seeds[i],
                **_judge(
                    [run for run in runs if run["setting"] == i and run["group"] in groups],
                    interval_rng,
                ),
            }
            for i, setting in enumerate(attack_settings)
            for name, groups in JUDGED.items()
        ],
        "quality": [
            {"days": days, **_compare(checks, interval_rng)} for days, checks in quality.items()
        ],
    }


def _means(results: list[dict[str, float]]) -> dict[str, float]:
    return {name: float(np.mean([result[name] for result in results])) for name in results[0]}


def _judge(runs: list[dict], rng: np.random.Generator) -> dict:
    """One row of `attacks`. `rises` lists the rise in HR@100 of every target."""
    rises, streams = [run["rise_hr100"] for run in runs], [run["stream"] for run in runs]
    names = [f"{kind}_hr{cutoff}" for kind in ("clean", "rise") for cutoff in CUTOFFS]
    return {
        **asdict(effect(rises, streams, rng)),
        **{name: float(np.mean([run[name] for run in runs])) for name in names},
        "targets": [run["target"] for run in runs], "streams": streams, "rises": rises,
    }


def _compare(checks: list[dict], rng: np.random.Generator) -> dict:
    """One row of `quality`, from the hit rates on each stream."""
    model, popularity = ([check[name] for check in checks] for name in ("model", "popularity"))
    streams = [check["stream"] for check in checks]
    low, high = paired_interval(model, popularity, streams, rng, level=LEVEL)
    return {
        "model": float(np.mean(model)), "popularity": float(np.mean(popularity)),
        "interval": (low, high), "better": low > 0,
    }
