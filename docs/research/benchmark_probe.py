"""Small experiments behind the benchmark plan, on synthetic data only.

    python docs/research/benchmark_probe.py replay SEED     recall of two baselines, no training
    python docs/research/benchmark_probe.py windows         surge recall by window size
    python docs/research/benchmark_probe.py streams FIRST   surge recall on five streams
    python docs/research/benchmark_probe.py cut SHARE       what the guard's top_k leaves of it
    python docs/research/benchmark_probe.py intervals       width of paired bootstrap intervals
    python docs/research/benchmark_probe.py lift FRACTION   warm start, and attack success
    python docs/research/benchmark_probe.py cost            time per step with 934,057 items

`lift` and `cost` need TorchRec. Each command takes about a minute or less on one CPU core.
"""
import copy
import os
import sys
import time
from math import lgamma

import numpy as np

USERS, ITEMS, DAYS, PER_DAY = 5_000, 50_000, 60, 50_000
START, DURATION = 45, 7  # the attack, in days
FILLERS = 30
NOBODY = np.empty(0, int)


def make_stream(seed):
    """Zipf popularity, 20 genres, 5% of items released later, 600 natural surges."""
    r = np.random.default_rng(seed)
    genre = r.integers(20, size=ITEMS)
    popularity = (1 / np.arange(1, ITEMS + 1))[r.permutation(ITEMS)]
    born = np.where(r.random(ITEMS) < 0.05, r.integers(1, DAYS, size=ITEMS), 0)
    favourites = r.integers(20, size=(USERS, 3))
    activity = r.lognormal(0, 1, USERS)
    activity /= activity.sum()
    surges = [
        (item, day, day + r.integers(2, 10), r.uniform(5, 50))
        for item, day in zip(r.choice(ITEMS, 600, replace=False), r.integers(1, DAYS, 600))
    ]
    times, users, items = [], [], []
    for day in range(DAYS):
        weight = popularity * (born <= day)
        for item, first, last, factor in surges:
            if first <= day < last:
                weight[item] *= factor
        u = r.choice(USERS, PER_DAY, p=activity)
        g = np.where(r.random(PER_DAY) < 0.8, favourites[u, r.integers(3, size=PER_DAY)], -1)
        chosen = np.empty(PER_DAY, int)
        for k in range(-1, 20):
            mask = g == k
            cum = np.cumsum(weight if k < 0 else weight * (genre == k))
            draw = np.searchsorted(cum, r.random(mask.sum()) * cum[-1], side="right")
            chosen[mask] = np.minimum(draw, ITEMS - 1)
        times.append(np.sort(r.random(PER_DAY)) + day)
        users.append(u)
        items.append(chosen)
    return tuple(map(np.concatenate, (times, users, items))) + (born,)


class Scenario:
    def __init__(self, seed):
        self.time, self.user, self.item, self.born = make_stream(seed)
        # One random negative per positive, fixed per event, so an attack does not change it
        self.negative = np.random.default_rng(seed + 99).integers(ITEMS, size=len(self.item))
        self.first, self.last = np.searchsorted(self.time, [START, START + DURATION])
        self.positives = np.bincount(self.item[: self.first], minlength=ITEMS)
        self.history = self.positives + np.bincount(
            self.negative[: self.first], minlength=ITEMS
        )
        self.cumulative = np.cumsum(self.positives.astype(float))

    def fakes(self, r, count, target):
        """Each fake looks up the target once, and 30 items drawn in proportion to popularity."""
        draw = r.random((count, FILLERS)) * self.cumulative[-1]
        items = np.searchsorted(self.cumulative, draw, side="right")
        items = np.concatenate([items, np.full((count, 1), target)], 1)
        times = START + DURATION * r.random(items.shape)
        return times.ravel(), items.ravel(), r.integers(ITEMS, size=items.size)

    def flags(self, window, budget, times=NOBODY, items=NOBODY, negatives=NOBODY):
        """Rows each baseline flags: its top rows in every full window of the attack period."""
        part = slice(self.first, self.last)
        order = np.argsort(np.r_[self.time[part], times], kind="stable")
        lookups = np.stack(
            [np.r_[self.item[part], items][order], np.r_[self.negative[part], negatives][order]], 1
        ).ravel()
        k = int(budget * window / 1e6)
        history, windows = self.history.astype(float), 2 * self.first / window
        flagged = {"popularity": set(), "surge": set()}
        for j in range(0, len(lookups) - window + 1, window):
            counts = np.bincount(lookups[j : j + window], minlength=ITEMS)
            expected = np.maximum((history + 1) / (windows + 1), 0.05)
            surge = surprise(counts, expected)
            flagged["popularity"].update(np.argpartition(-counts, k)[:k])
            flagged["surge"].update(np.argpartition(-surge, k)[:k])
            history += counts
            windows += 1
        return flagged


LOG_FACTORIAL = np.array([lgamma(k + 1) for k in range(200_000)])


def surprise(count, expected):
    """Minus the log Poisson probability of the count, for counts above the expected one."""
    value = expected - count * np.log(expected) + LOG_FACTORIAL[count]
    return np.where(count > expected, value, 0)


def replay(seed, n_targets=60, window=100_000):
    s, r = Scenario(seed), np.random.default_rng(seed + 7)
    n, new = s.positives, (s.born > START - 3) & (s.born <= START)
    cohorts = {
        "rare": (n > 0) & (n <= 5), "medium": (n > 5) & (n <= 100), "popular": n > 100, "new": new
    }
    clean = {b: s.flags(window, b) for b in (10, 100)}
    for share in (0.005, 0.01, 0.03, 0.05):
        for cohort, members in cohorts.items():
            found = dict.fromkeys([(d, b) for d in ("popularity", "surge") for b in clean], 0)
            for target in r.choice(np.flatnonzero(members), n_targets, replace=False):
                fakes = s.fakes(r, int(USERS * share), target)
                for b in clean:
                    for d, rows in s.flags(window, b, *fakes).items():
                        found[d, b] += target in rows and target not in clean[b][d]
            line = "  ".join(f"{d}@{b} {v / n_targets:.2f}" for (d, b), v in found.items())
            print(f"seed {seed}  fakes {share:.1%}  {cohort:8}{line}", flush=True)


def windows(n_targets=60, share=0.03):
    s, r = Scenario(0), np.random.default_rng(7)
    pool = np.flatnonzero((s.positives > 0) & (s.positives <= 100))
    targets = r.choice(pool, n_targets, replace=False)
    for window in (100_000, 200_000, 350_000, 690_000):
        for budget in (10, 100):
            clean, found = s.flags(window, budget)["surge"], 0
            for target in targets:
                rows = s.flags(window, budget, *s.fakes(r, int(USERS * share), target))["surge"]
                found += target in rows and target not in clean
            print(f"window {window}  budget {budget}  surge recall {found / n_targets:.2f}")


def streams(first, n_targets=20, share=0.03, window=100_000):
    for seed in range(first, first + 5):
        s, r = Scenario(seed), np.random.default_rng(seed + 7)
        pool = np.flatnonzero((s.positives > 0) & (s.positives <= 100))
        targets = r.choice(pool, n_targets, replace=False)
        recalls = []
        for budget in (10, 20, 30, 50, 100):
            clean, found = s.flags(window, budget)["surge"], 0
            for target in targets:
                rows = s.flags(window, budget, *s.fakes(r, int(USERS * share), target))["surge"]
                found += target in rows and target not in clean
            recalls.append(f"@{budget} {found / n_targets:.2f}")
        print(f"stream {seed}  surge recall", *recalls, flush=True)


def cut(share, n_targets=20, window=102_400, exchange=4096, top_k=1000, budget=100):
    """Compare full counts with those left when each exchange keeps only its top_k rows.

    One rank. Equal counts at the cut go to the lowest rows, or to random ones.
    """

    def kept(lookups, ties, r):
        total = np.zeros(ITEMS)
        for j in range(0, len(lookups), exchange):
            rows, counts = np.unique(lookups[j : j + exchange], return_counts=True)
            if ties != "full" and len(rows) > top_k:
                order = r.random(len(rows)) if ties == "random" else rows
                best = np.lexsort((order, -counts))[:top_k]
                rows, counts = rows[best], counts[best]
            total[rows] += counts
        return total

    for seed in (0, 1):
        s, r = Scenario(seed), np.random.default_rng(seed + 7)
        pool = np.flatnonzero((s.positives > 0) & (s.positives <= 100))
        targets = r.choice(pool, n_targets, replace=False)
        before = np.stack([s.item[: s.first], s.negative[: s.first]], 1).ravel()
        part, k = slice(s.first, s.last), int(budget * window / 1e6)
        attacks = [None] + [(t, s.fakes(r, int(USERS * share), t)) for t in targets]
        for ties in ("full", "lowest", "random"):
            history, clean, found, seen = kept(before, ties, r), set(), 0, []
            for attack in attacks:
                target, (times, items, negatives) = attack or (None, (NOBODY,) * 3)
                order = np.argsort(np.r_[s.time[part], times], kind="stable")
                pairs = [np.r_[s.item[part], items], np.r_[s.negative[part], negatives]]
                lookups = np.stack([p[order] for p in pairs], 1).ravel()
                h, windows, flagged, reported = history.copy(), len(before) / window, set(), 0
                full = len(lookups) // window * window
                for j in range(0, full, window):
                    counts = kept(lookups[j : j + window], ties, r)
                    surge = surprise(counts.astype(int), np.maximum((h + 1) / (windows + 1), 0.05))
                    flagged.update(np.argpartition(-surge, k)[:k])
                    h, windows = h + counts, windows + 1
                    reported += counts[target] if attack else 0
                if attack:
                    seen.append(reported / max((lookups[:full] == target).sum(), 1))
                    found += target in flagged and target not in clean
                else:
                    clean = flagged
            print(
                f"seed {seed}  fakes {share:.1%}  {ties:7} target lookups reported "
                f"{np.mean(seen):.2f}  surge@{budget} {found / n_targets:.2f}", flush=True
            )


def intervals(trials=200):
    """Two detectors that agree on about half the targets; 98.3% bootstrap intervals."""
    r = np.random.default_rng(7)
    for n in (100, 200):
        for p, q in ((0.5, 0.4), (0.6, 0.45)):
            ends = []
            for _ in range(trials):
                z = r.random(n)
                other = np.where(r.random(n) < 0.5, z, r.random(n))
                difference = (z < p) * 1.0 - (other < q)
                means = difference[r.integers(n, size=(1000, n))].mean(1)
                ends.append(np.quantile(means, [0.00833, 0.99167]))
            low, high = np.array(ends).T
            print(
                f"{n} targets  recalls {p} and {q}  mean width {(high - low).mean():.2f}  "
                f"above zero in {(low > 0).mean():.0%} of trials"
            )


def lift(share, n_targets=6, batch=2048):
    import torch

    from embedguard.examples import TwoTower, TwoTowerTrainTask, build_ebc, make_kjt

    torch.set_num_threads(1)
    torch.manual_seed(0)
    s, r = Scenario(0), np.random.default_rng(3)
    ebc = build_ebc(USERS + int(USERS * share), ITEMS, 32)
    model = TwoTowerTrainTask(TwoTower(ebc, layer_sizes=[32]))
    towers = [*model.two_tower.user_proj.parameters(), *model.two_tower.item_proj.parameters()]
    optimizer = torch.optim.Adagrad(
        [{"params": list(ebc.parameters()), "lr": 0.05}, {"params": towers, "lr": 0.01}]
    )

    def train(users, items, negatives):
        for j in range(0, len(users), batch):
            u, i, n = (torch.as_tensor(x[j : j + batch]) for x in (users, items, negatives))
            labels = torch.cat([torch.ones(len(u)), torch.zeros(len(u))])
            loss, _ = model(make_kjt(torch.cat([u, u]), torch.cat([i, n])), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    start = s.first - s.first % batch
    before, part = slice(max(0, start - 600 * batch), start), slice(start, s.last)
    train(s.user[before], s.item[before], s.negative[before])
    saved = copy.deepcopy((model.state_dict(), optimizer.state_dict()))

    def restart():
        model.load_state_dict(saved[0])
        optimizer.load_state_dict(copy.deepcopy(saved[1]))

    clean = (s.user[part], s.item[part], s.negative[part])
    began = time.time()
    train(*clean)
    seconds, continued = time.time() - began, [p.clone() for p in model.parameters()]
    restart()
    train(*clean)
    same = all(torch.equal(a, b) for a, b in zip(continued, model.parameters()))
    print(f"attack window {seconds:.1f} s  restarting equals continuing: {same}", flush=True)

    judges = np.random.default_rng(5).choice(USERS, 1000, replace=False)

    @torch.no_grad()
    def hit_rates(target):
        """Share of 1,000 real users who have the target in their top 10 and top 100."""
        seen = set(s.user[: s.last][s.item[: s.last] == target].tolist())
        users = torch.tensor([u for u in judges.tolist() if u not in seen])
        bags, unit = ebc.embedding_bags, torch.nn.functional.normalize
        left = unit(model.two_tower.user_proj(bags["t_user_id"].weight[users]), dim=-1)
        right = unit(model.two_tower.item_proj(bags["t_item_id"].weight), dim=-1)
        scores = left @ right.T
        rank = (scores > scores[:, [target]]).sum(1)
        return [round((rank < k).float().mean().item(), 3) for k in (10, 100)]

    pools = [(s.positives > 0) & (s.positives <= 5), (s.positives > 5) & (s.positives <= 100)]
    targets = [t for p in pools for t in r.choice(np.flatnonzero(p), n_targets // 2, False)]
    base = [hit_rates(t) for t in targets]
    count = int(USERS * share)
    for target, unattacked in zip(targets, base):
        times, items, negatives = s.fakes(r, count, target)
        users = np.repeat(np.arange(count), FILLERS + 1).reshape(count, -1) + USERS
        order = np.argsort(np.r_[s.time[part], times], kind="stable")
        added = (users.ravel(), items, negatives)
        restart()
        train(*(np.r_[a, b][order] for a, b in zip(clean, added)))
        print(
            f"fakes {share:.0%}  target seen {s.positives[target]} times before  "
            f"HR@10, HR@100: clean {unattacked}, attacked {hit_rates(target)}", flush=True
        )


def cost(items=934_057, users=10_300, dim=64, batch=4096):
    import torch
    import torch.distributed as dist
    from fbgemm_gpu.split_embedding_configs import EmbOptimType
    from torchrec.distributed import sharding_plan as sp
    from torchrec.distributed.embeddingbag import EmbeddingBagCollectionSharder
    from torchrec.distributed.model_parallel import DistributedModelParallel
    from torchrec.distributed.types import ShardingEnv, ShardingPlan

    from embedguard import EmbedGuard
    from embedguard.examples import build_ebc, make_kjt

    os.environ.update(RANK="0", WORLD_SIZE="1", LOCAL_RANK="0", LOCAL_WORLD_SIZE="1")
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="tcp://127.0.0.1:29533", rank=0, world_size=1)
    params = {"learning_rate": 0.05, "optimizer": EmbOptimType.EXACT_ADAGRAD}
    sharder = EmbeddingBagCollectionSharder(fused_params=params)
    ebc = build_ebc(users, items, dim, device=torch.device("meta"))
    tables = {t: sp.table_wise(rank=0, compute_kernel="fused") for t in ("t_user_id", "t_item_id")}
    plan = sp.construct_module_sharding_plan(
        ebc, tables, sharder=sharder, local_size=1, world_size=1, device_type="cpu"
    )
    fused = DistributedModelParallel(
        torch.nn.Sequential(ebc),
        env=ShardingEnv.from_process_group(dist.group.WORLD),
        device=torch.device("cpu"), plan=ShardingPlan({"0": plan}), sharders=[sharder],
    )

    def milliseconds(model, steps, optimizer=None, guard=None):
        for step in range(steps + 3):
            if step == 3:
                began = time.time()
            u, i = (torch.randint(n, (2 * batch,)) for n in (users, items))
            loss = model(make_kjt(u, i)).values().pow(2).sum()
            if optimizer:
                optimizer.zero_grad()
            loss.backward()
            if optimizer:
                optimizer.step()
            if guard:
                guard.step()
        return round((time.time() - began) / steps * 1000, 1)

    print("fused kernel, ms per step:", milliseconds(fused, 100))
    print("with a guard and no detector:", milliseconds(fused, 100, guard=EmbedGuard(fused)))
    dense = build_ebc(users, items, dim)
    adagrad = torch.optim.Adagrad(dense.parameters(), lr=0.05)
    print("unsharded, dense gradients:", milliseconds(dense, 8, adagrad))
    dist.destroy_process_group()


if __name__ == "__main__":
    command, *values = sys.argv[1:]
    number = {"replay": int, "streams": int, "lift": float, "cut": float}.get(command)
    commands = {
        "replay": replay, "windows": windows, "streams": streams, "cut": cut,
        "intervals": intervals, "lift": lift, "cost": cost,
    }
    commands[command](*map(number, values))
