"""Small experiments behind the benchmark plan, on synthetic data only.

    python docs/research/benchmark_probe.py replay SEED     recall of two baselines, no training
    python docs/research/benchmark_probe.py windows         surge recall by window size
    python docs/research/benchmark_probe.py streams FIRST   surge recall on five streams
    python docs/research/benchmark_probe.py cut SHARE       what the guard's top_k leaves of it
    python docs/research/benchmark_probe.py zeros SEED      flags for rows that scored 0
    python docs/research/benchmark_probe.py groups          which items count as new
    python docs/research/benchmark_probe.py intervals       width of paired bootstrap intervals
    python docs/research/benchmark_probe.py quality STREAM  models against a popularity ranking
    python docs/research/benchmark_probe.py lift STREAM     warm start, and attack success
    python docs/research/benchmark_probe.py cost            time per step with 934,057 items

`quality`, `lift` and `cost` need TorchRec. `zeros` needs the package at commit b32ac31,
and `groups` at 46fdba4. Each command takes about a minute or less on one CPU core,
except `lift`, which takes a few.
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


def zeros(seed, tuning_start=31, exchange=4096, per_window=24):
    """How often a threshold is 0, and how many rows that scored 0 are flagged because of it.

    Scores the guard's view of one rank with `embedguard.benchmark.scoring`, for no attack and
    for 0.5% and 3% fake users who share one rare or medium target.
    """
    import torch

    from embedguard.benchmark.scoring import Scores, choose_threshold, flag
    from embedguard.sync import _LocalCounts

    s, r = Scenario(seed), np.random.default_rng(seed + 7)
    target = r.choice(np.flatnonzero((s.positives > 0) & (s.positives <= 100)))
    size = exchange * per_window

    def reported(rows, first, last, n_rows):
        """What the guard passes on between two lookups, one exchange at a time."""
        total = np.zeros(n_rows, int)
        for j in range(first, last - exchange + 1, exchange):
            part = torch.from_numpy(rows[j : j + exchange])
            local = _LocalCounts.of(part, 1000, j // exchange + 1)
            total[local.rows[local.top].numpy()] += local.counts[local.top].numpy()
        return total

    def score(day, rows, first, last, n_rows):
        """The scores of each detector in the full windows between two days."""
        begin, end = 2 * np.searchsorted(day, [first, last])
        history, n_history = reported(rows, 0, begin, n_rows), begin
        found = {"popularity": [], "surge": [], "first seen": []}
        full = (end - begin) // size
        for j in range(begin, begin + full * size, size):
            counts = reported(rows, j, j + size, n_rows)
            expected = np.maximum((history + 1) * size / (n_history + size), 0.05)
            found["popularity"].append(counts)
            found["surge"].append(surprise(counts, expected))
            found["first seen"].append(np.where(history == 0, counts, 0))
            history, n_history = history + counts, n_history + size
        window, row = np.repeat(np.arange(full), n_rows), np.tile(np.arange(n_rows), full)
        return {d: Scores(window, row, np.concatenate(v), full * size) for d, v in found.items()}

    for table in ("item", "user"):
        for share in (0, 0.005, 0.03):
            fakes = int(USERS * share)
            times, items, negatives = s.fakes(r, fakes, target)
            users = np.repeat(np.arange(fakes) + USERS, FILLERS + 1)
            pairs = ((s.item, s.negative), (items, negatives))
            if table == "user":
                pairs = ((s.user, s.user), (users, users))
            n_rows = ITEMS if table == "item" else USERS + fakes
            order = np.argsort(np.r_[s.time, times], kind="stable")
            real = np.stack(pairs[0], 1).ravel()
            attacked = np.concatenate([np.stack(p, 1) for p in pairs])[order].ravel()
            tuning = score(s.time, real, tuning_start, START, n_rows)
            test = score(np.r_[s.time, times][order], attacked, START, START + DURATION, n_rows)
            for name, scores in test.items():
                line = f"seed {seed}  {table}  fakes {share:.1%}  {name:10}"
                best = np.zeros(n_rows)
                np.maximum.at(best, scores.row, scores.score)
                for budget in (10, 100):
                    threshold = choose_threshold(tuning[name], budget)
                    rows = np.array(sorted(flag(scores, threshold, budget)), int)
                    line += (
                        f"  @{budget} threshold {threshold:.1f}, {len(rows)} flagged, "
                        f"{(best[rows] == 0).sum()} at 0"
                    )
                print(line, flush=True)


def groups(n_streams=20, before=45, new_for=3):
    """How many "new" items are new releases, on the default streams of the benchmark.

    Compares "first seen in the last three days" with "released in the last three days, and seen".
    """
    from embedguard.benchmark.streams import SyntheticConfig, item_groups, synthetic

    rows = []
    for seed in range(n_streams):
        e = synthetic(SyntheticConfig(), seed)
        count = np.bincount(e.item[e.time < before], minlength=e.n_items)
        first_seen = np.zeros(e.n_items, bool)
        first_seen[item_groups(e, before)["new"]] = True
        recent = (e.released >= before - new_for) & (e.released < before)
        released = recent & (count > 0)
        moved = first_seen & ~released
        rows.append([
            first_seen.sum(), released.sum(), moved.sum() / first_seen.sum(),
            (moved & (count <= 5)).sum(), (moved & (count > 5)).sum(),
            (released & ~first_seen).sum(), (recent & (count == 0)).sum(),
        ])
    names = [
        "first seen lately", "released lately and seen", "share of the first released earlier",
        "of those, with 1 to 5 events", "of those, with more", "only in the second",
        "released lately, never seen",
    ]
    for name, column in zip(names, np.array(rows).T):
        print(f"{name}: {column.min():.2f} to {column.max():.2f}, mean {column.mean():.2f}")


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


def sharded_tables(users, items, dim, learning_rate):
    """A user and an item table with fused Adagrad, sharded table-wise in one process."""
    import torch
    import torch.distributed as dist
    from fbgemm_gpu.split_embedding_configs import EmbOptimType
    from torchrec.distributed import sharding_plan as sp
    from torchrec.distributed.embeddingbag import EmbeddingBagCollectionSharder
    from torchrec.distributed.model_parallel import DistributedModelParallel
    from torchrec.distributed.types import ShardingEnv, ShardingPlan

    from embedguard.examples import build_ebc

    os.environ.update(RANK="0", WORLD_SIZE="1", LOCAL_RANK="0", LOCAL_WORLD_SIZE="1")
    torch.set_num_threads(1)
    store = dist.HashStore()  # no port, so several probes can run at once
    dist.init_process_group("gloo", store=store, rank=0, world_size=1)
    params = {"learning_rate": learning_rate, "optimizer": EmbOptimType.EXACT_ADAGRAD}
    sharder = EmbeddingBagCollectionSharder(fused_params=params)
    ebc = build_ebc(users, items, dim, device=torch.device("meta"))
    tables = {t: sp.table_wise(rank=0, compute_kernel="fused") for t in ("t_user_id", "t_item_id")}
    plan = sp.construct_module_sharding_plan(
        ebc, tables, sharder=sharder, local_size=1, world_size=1, device_type="cpu"
    )
    return DistributedModelParallel(
        torch.nn.Sequential(ebc),
        env=ShardingEnv.from_process_group(dist.group.WORLD),
        device=torch.device("cpu"), plan=ShardingPlan({"0": plan}), sharders=[sharder],
    )


class Recommender:
    """Dot product of a user and an item row, plus one bias.

    With `towers`, each row first goes through the example two-tower model's Linear, ReLU
    and normalisation, and the score is multiplied by 10. It has no bias then.
    """

    def __init__(self, extra_users, towers=False, dim=32, learning_rate=0.2, batch=2048):
        import torch

        torch.manual_seed(0)
        self.batch = batch
        self.tables = sharded_tables(USERS + extra_users, ITEMS, dim, learning_rate)
        state = self.tables.module.state_dict()
        names = [f"0.embedding_bags.{t}.weight" for t in ("t_user_id", "t_item_id")]
        self.weights = [state[n].local_shards()[0].tensor for n in names]
        for weight in self.weights:
            torch.nn.init.normal_(weight, std=0.1)
        self.bias = torch.nn.Parameter(torch.zeros(1))
        self.towers = [torch.nn.Linear(dim, dim) for _ in range(2)] if towers else None
        dense = [p for tower in self.towers for p in tower.parameters()] if towers else [self.bias]
        self.optimizer = torch.optim.Adagrad(dense, lr=0.01)
        fused = self.tables.fused_optimizer.state_dict()["state"].values()
        kept = [v for row in fused for v in row.values()]
        kept = [v.local_shards()[0].tensor if hasattr(v, "local_shards") else v for v in kept]
        self.saved_tensors = [*self.weights, *dense, *(v for v in kept if torch.is_tensor(v))]

    def project(self, rows, side):
        import torch

        if not self.towers:
            return rows
        return torch.nn.functional.normalize(self.towers[side](rows).relu(), dim=-1) * 10**0.5

    def train(self, users, items, negatives):
        import torch

        from embedguard.examples import make_kjt

        loss_of = torch.nn.functional.binary_cross_entropy_with_logits
        for j in range(0, len(users), self.batch):
            u, i, n = (torch.as_tensor(x[j : j + self.batch]) for x in (users, items, negatives))
            out = self.tables(make_kjt(torch.cat([u, u]), torch.cat([i, n]))).to_dict()
            left, right = self.project(out["user_id"], 0), self.project(out["item_id"], 1)
            logits = (left * right).sum(1) + (0 if self.towers else self.bias)
            loss = loss_of(logits, torch.cat([torch.ones(len(u)), torch.zeros(len(u))]))
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

    def save(self):
        state = copy.deepcopy(self.optimizer.state_dict())
        return [t.detach().clone() for t in self.saved_tensors], state

    def restore(self, saved):
        import torch

        with torch.no_grad():
            for tensor, value in zip(self.saved_tensors, saved[0]):
                tensor.copy_(value)
        self.optimizer.load_state_dict(copy.deepcopy(saved[1]))

    def scores(self):
        """Every real user's score for every item, and the 10th and 100th best of each user."""
        import torch

        with torch.no_grad():
            left = self.project(self.weights[0][:USERS], 0)
            scores = left @ self.project(self.weights[1], 1).T
            best = scores.topk(100, 1)
        return scores, best.values[:, [9, 99]], best.indices.numpy()


def day_after(s, top):
    """HR@100 on the real events of the day after the attack. `top` has 100 items per user."""
    day = slice(*np.searchsorted(s.time, [START + DURATION, START + DURATION + 1]))
    return (top[s.user[day]] == s.item[day, None]).any(1).mean()


def quality(seed):
    s = Scenario(seed)
    order = np.argsort(-np.bincount(s.item[: s.last], minlength=ITEMS))
    popular = day_after(s, np.broadcast_to(order[:100], (USERS, 100)))
    line = [f"popularity {popular:.3f}"]
    import torch.distributed as dist

    for name, towers, rate in (("two-tower", True, 0.05), ("dot product", False, 0.2)):
        model = Recommender(0, towers, learning_rate=rate)
        model.train(s.user[: s.last], s.item[: s.last], s.negative[: s.last])
        line.append(f"{name} {day_after(s, model.scores()[2]):.3f}")
        dist.destroy_process_group()
    print(f"stream {seed}  HR@100 on the next day:", *line, sep="  ", flush=True)


def lift(seed, n_targets=8):
    import torch

    s, r = Scenario(seed), np.random.default_rng(seed + 3)
    model = Recommender(int(USERS * 0.05))
    start = s.first - s.first % model.batch
    part = slice(start, s.last)
    clean = (s.user[part], s.item[part], s.negative[part])
    model.train(s.user[:start], s.item[:start], s.negative[:start])
    saved = model.save()
    model.train(*clean)
    continued = model.save()[0]
    model.restore(saved)
    model.train(*clean)
    same = all(torch.equal(a, b) for a, b in zip(continued, model.save()[0]))
    print(f"stream {seed}  restarting equals continuing: {same}", flush=True)

    def hit_rates(result, target):
        """Share of the real users who never met the target that have it in their top 10, 100."""
        scores, cutoffs, _ = result
        met = s.user[: s.last][s.item[: s.last] == target]
        others = np.setdiff1d(np.arange(USERS), met)
        hits = scores[others, target][:, None] >= cutoffs[others]
        return hits.float().mean(0).numpy()

    base = model.scores()
    pools = {
        "rare": (s.positives > 0) & (s.positives <= 5),
        "medium": (s.positives > 5) & (s.positives <= 100),
    }
    for group, members in pools.items():
        targets = r.choice(np.flatnonzero(members), n_targets, replace=False)
        for share in (0.01, 0.03, 0.05):
            count, rises = int(USERS * share), []
            for target in targets:
                times, items, negatives = s.fakes(r, count, target)
                users = np.repeat(np.arange(count) + USERS, FILLERS + 1)
                order = np.argsort(np.r_[s.time[part], times], kind="stable")
                model.restore(saved)
                fakes = (users, items, negatives)
                model.train(*(np.r_[a, b][order] for a, b in zip(clean, fakes)))
                rises.append(hit_rates(model.scores(), target) - hit_rates(base, target))
            ten, hundred = np.array(rises).T
            print(
                f"stream {seed}  fakes {share:.0%}  {group:6}  largest rise HR@10 {ten.max():.4f}  "
                f"rises HR@100", *(f"{x:.3f}" for x in hundred), flush=True
            )


def cost(items=934_057, users=10_300, dim=64, batch=4096):
    import torch
    import torch.distributed as dist

    from embedguard import EmbedGuard
    from embedguard.examples import build_ebc, make_kjt

    fused = sharded_tables(users, items, dim, 0.05)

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
    number = {
        "replay": int, "streams": int, "cut": float, "zeros": int, "quality": int, "lift": int
    }.get(command)
    commands = {
        "replay": replay, "windows": windows, "streams": streams, "cut": cut,
        "zeros": zeros, "groups": groups,
        "intervals": intervals, "quality": quality, "lift": lift, "cost": cost,
    }
    commands[command](*map(number, values))
