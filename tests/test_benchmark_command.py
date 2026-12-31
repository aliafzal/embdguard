"""The benchmark command, and what its report may put in the headline."""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace

import numpy as np
import pytest

from embedguard.benchmark import run as run_module
from embedguard.benchmark.__main__ import main
from embedguard.benchmark.replay import AttackSetting
from embedguard.benchmark.report import HEADLINE, ONE_EACH, headline, limits, passes, render
from embedguard.benchmark.run import DEFAULT, QUICK
from embedguard.benchmark.scoring import BUDGETS

from tests.helpers import examples

STREAMS = np.repeat(np.arange(20), 5).tolist()  # of the 100 targets in each item group
WEAK = AttackSetting(share=0.005, targets=1)
PREPARED = AttackSetting(prepared=21, targets=1)
AGES = {"new": 688_128}  # what a detector that reads pairs does not see


def item_rows(setting, recalls, view="guard"):
    """Rows as in `recall_table`. In each stream, a detector finds this share of the targets."""
    rows = []
    for detector, recall in recalls.items():
        for g, group in enumerate(("rare", "medium", "popular", "new")):
            found = (np.arange(100) % 5 < 5 * recall).astype(int).tolist()
            for budget in BUDGETS:
                rows.append({
                    "view": view, "detector": detector, "age_pairs": AGES.get(detector),
                    "setting": asdict(setting),
                    "group": group, "budget": budget, "measurable": budget > 1,
                    "recall": recall if budget > 1 else None,
                    "found": found if budget > 1 else None,
                    "targets": list(range(1000 * g, 1000 * g + 100)), "streams": STREAMS,
                    "interval": (0, 1), "f1": 0.1, "median_rank": 3.0, "false_new": 1.0,
                    "false_existing": 2.0, "fillers_flagged": 0.5, "clean_flags_per_million": 9.0,
                    "reported_share": 0.7,
                })
    return rows


def attack_rows(setting, effective):
    """Rows as in `success_table`. `effective` holds the judged groups whose attacks worked."""
    rows = []
    for name, groups in {"rare and medium": (0, 1), "popular": (2,), "new": (3,)}.items():
        works = name in effective
        targets = [1000 * g + i for g in groups for i in range(100)]
        # Where the attack works, it does so on the first three targets of each stream
        rises = [0.05 if works and target % 5 < 3 else 0.0 for target in targets]
        rows.append({
            "setting": asdict(setting), "group": name, "share": 0.6 if works else 0.0,
            "interval": (0.5, 0.7) if works else (0.0, 0.0), "effective": works,
            "rise_hr10": 0.0, "rise_hr100": 0.03 if works else 0.0, "rises": rises,
            "targets": targets, "streams": STREAMS * len(groups), "model_seeds": 1,
        })
    return rows


ALL = ("rare and medium", "popular", "new")


def results(effective=ALL, better=True, recalls=None):
    recalls = recalls or {"popularity": 0.2, "surge": 0.4}
    return {
        "data": "synthetic", "quick": False, "seed": 0, "versions": {"embedguard": "0"},
        "configuration": asdict(DEFAULT),
        "item": item_rows(HEADLINE, recalls) + item_rows(WEAK, recalls)
        + item_rows(PREPARED, {**recalls, "new": 0.0} if "new" in recalls else recalls),
        "campaigns": [{"campaigns": 200, **row} for row in item_rows(ONE_EACH, recalls)],
        "item_full_counts": item_rows(HEADLINE, recalls, "full counts")
        + item_rows(WEAK, recalls, "full counts") + item_rows(PREPARED, recalls, "full counts"),
        "user": [],
        "attacks": attack_rows(HEADLINE, effective) + attack_rows(WEAK, ())
        + attack_rows(PREPARED, effective),
        "quality": [
            {"days": 7, "model": 0.4, "popularity": 0.3, "interval": (0.1, 0.1), "better": better}
        ],
    }


def with_headline(**changes):
    made = results(**changes)
    rng = np.random.default_rng(0)
    return {**made, "headline": headline(made, rng), "limits": limits(made, rng)}


def headline_text(report):
    return report.split("## Headline")[1].split("\n## ")[0]


def test_default_run_is_the_planned_one():
    assert DEFAULT.stream_seeds == tuple(range(20))
    assert DEFAULT.settings[0] == HEADLINE == AttackSetting(0.03, 7, 30, "proportional", 5)
    assert DEFAULT.model_seeds == (3,) + (1,) * 11
    changed = []
    for setting in DEFAULT.settings[1:]:
        assert setting.targets == 1
        usual = asdict(HEADLINE)
        changed += [
            (k, v) for k, v in asdict(setting).items() if k != "targets" and v != usual[k]
        ]
    assert len(changed) == 11  # one factor at a time
    assert set(changed) == {
        ("share", 0.005), ("share", 0.01), ("share", 0.05), ("days", 1), ("days", 30),
        ("fillers", None), ("filler_kind", "random"), ("filler_kind", "bandwagon"),
        ("filler_kind", "copied"), ("prepared", 7), ("prepared", 21),
    }
    assert DEFAULT.campaigns == (40, 200)
    assert ONE_EACH == replace(HEADLINE, targets=1)
    assert len(QUICK.stream_seeds) == 2 and QUICK.settings[0].targets == 5


def test_headline_pools_rare_and_medium_targets():
    made = results()
    for row in made["item"]:
        if row["group"] in ("popular", "new") and row["found"]:
            row["found"] = [1] * 100  # must not lift the headline
    found = headline(made, np.random.default_rng(0))
    assert found["withheld"] == []
    assert (found["attack"]["share"], found["attack"]["interval"]) == (0.6, (0.5, 0.7))
    rows = {(r["detector"], r["view"], r["budget"]): r for r in found["detectors"]}
    surge = rows["surge", "guard", 10]
    assert surge["recall"] == pytest.approx(0.4)
    assert surge["interval"][0] <= 0.4 <= surge["interval"][1]
    assert surge["targets"] == 200
    # It finds two targets per five, and the attack worked on these and one more
    assert surge["worked_targets"] == 120
    assert surge["worked_recall"] == pytest.approx(2 / 3)
    assert rows["surge", "guard", 1]["recall"] is None
    assert ("surge", "full counts", 10) in rows


def test_ineffective_setting_is_not_in_the_headline():
    made = with_headline()
    report = render(made)
    assert "0.5% fake users" not in headline_text(report)
    row = next(l for l in report.splitlines() if l.startswith("| 0.5% fake users"))
    assert "not effective" in row


def test_headline_is_withheld_if_only_popular_and_new_targets_rise():
    made = with_headline(effective=("popular", "new"))
    assert len(made["headline"]["withheld"]) == 1
    assert made["headline"]["detectors"] == [] and made["headline"]["passes"] == {}
    text = headline_text(render(made))
    assert "No detector can be judged against the pass mark" in text
    assert "surge" not in text


def test_headline_is_withheld_if_the_model_does_not_beat_popularity():
    made = with_headline(better=False)
    assert "popularity" in made["headline"]["withheld"][0]
    assert made["headline"]["detectors"] == []
    assert "No detector can be judged" in render(made)


def verdict(recalls, detector="new", change=None):
    rows = item_rows(HEADLINE, recalls)
    if change:
        change(rows)
    return passes(detector, rows, np.random.default_rng(0))


def test_a_detector_passes_only_by_the_whole_rule():
    assert verdict({"popularity": 0.0, "surge": 0.2, "new": 0.6}) is True
    assert verdict({"popularity": 0.0, "surge": 0.0, "new": 0.4}) is False  # below one half
    assert verdict({"popularity": 0.0, "surge": 0.6, "new": 0.6}) is False  # no better
    assert verdict({"popularity": 0.6, "surge": 0.0, "new": 0.6}) is False


def test_a_lead_that_may_be_chance_does_not_pass():
    def one_lucky_stream(rows):
        for row in rows:
            if row["detector"] == "surge" and row["found"]:
                row["found"] = [int(f and s > 0) for f, s in zip(row["found"], row["streams"])]

    recalls = {"popularity": 0.0, "surge": 0.6, "new": 0.6}
    assert verdict(recalls, change=one_lucky_stream) is False


def test_only_the_budget_of_the_pass_mark_counts():
    def only_at(budget):
        def change(rows):
            for row in rows:
                if row["detector"] == "new" and row["budget"] not in (1, budget):
                    row.update(found=[0] * 100, recall=0.0)
        return change

    recalls = {"popularity": 0.0, "surge": 0.0, "new": 1.0}
    assert verdict(recalls, change=only_at(100)) is False
    assert verdict(recalls, change=only_at(10)) is True


def test_only_the_guards_view_counts_for_the_pass_mark():
    nothing = {"popularity": 0.0, "surge": 0.0, "new": 0.0}
    everything = {**nothing, "new": 1.0}
    for guard, full, passed in ((nothing, everything, False), (everything, nothing, True)):
        made = results(recalls=guard)
        made["item_full_counts"] = results(recalls=full)["item_full_counts"]
        assert headline(made, np.random.default_rng(0))["passes"]["new"] is passed


def test_baselines_never_pass():
    recalls = {"popularity": 1.0, "surge": 0.0}
    assert verdict(recalls, "popularity") is False
    assert verdict({"popularity": 0.0, "surge": 1.0}, "surge") is False


def test_a_budget_that_is_not_measurable_gives_no_verdict():
    def too_short(rows):
        for row in rows:
            row.update(found=None, recall=None, measurable=False)

    recalls = {"popularity": 0.0, "surge": 0.0, "new": 1.0}
    assert verdict(recalls, change=too_short) is None


def test_report_shows_a_pass_and_what_is_not_measurable():
    text = headline_text(render(with_headline(
        recalls={"popularity": 0.0, "surge": 0.2, "new": 0.6}
    )))
    assert "`new`: passes" in text
    assert "not measurable" in text


def test_a_pass_states_what_is_not_seen():
    recalls = {"popularity": 0.0, "surge": 0.2, "new": 0.6}
    text = headline_text(render(with_headline(recalls=recalls)))
    assert (
        "`new`: passes on synthetic data, for accounts first used less than 688,128 pairs, "
        "14 days of this stream, before"
    ) in text
    assert "`new` reads all pairs of user and item, which the guard gets in full" in text
    failed = headline_text(render(with_headline(recalls={**recalls, "new": 0.4})))
    assert "`new`: does not pass\n" in failed


def limits_text(report):
    return report.split("## Where this detector fails")[1].split("\n## ")[0]


@pytest.mark.parametrize("effective", [ALL, ()])
def test_limits_are_in_the_report(effective):
    recalls = {"popularity": 0.0, "surge": 0.2, "new": 0.6}
    made = with_headline(recalls=recalls, effective=effective)
    assert bool(made["headline"]["withheld"]) == (not effective)
    report = render(made)
    # Beside the headline, and also if that is withheld
    assert report.index("## Headline") < report.index("## Where this detector") < report.index(
        "## Is the model"
    )
    rows = [line for line in limits_text(report).splitlines() if "| new |" in line]
    assert len(rows) == 3
    usual, prepared, campaigns = rows
    assert "| 0 |" in usual and usual.count("60% (") == 2 + bool(effective)
    assert "accounts first used 21 days before | 0 |" in prepared
    assert prepared.count("| 0% (0% to 0%)") == 2 + (not effective)
    assert "| 200 | not measured | new | not measurable | 60% (" in campaigns
    for row in rows[:2]:
        assert ("not effective" in row) == (not effective)
    assert "| surge |" in limits_text(report)


def test_limits_come_from_the_right_rows():
    made = results(recalls={"popularity": 0.0, "surge": 0.2, "new": 0.6})
    for row in made["campaigns"]:
        if row["found"] and row["detector"] == "new":
            # Popular and new targets must not lift it
            row["found"] = [int(row["group"] in ("popular", "new"))] * 100
    # Another number of campaigns, with a result of its own
    made["campaigns"] += [
        {"campaigns": 40, **row} for row in item_rows(ONE_EACH, {"surge": 0.0, "new": 0.8})
    ]
    rows = {
        (r["setting"]["prepared"], r["campaigns"], r["budget"]): r
        for r in limits(made, np.random.default_rng(0)) if r["detector"] == "new"
    }
    recalls = {(0, 0): 0.6, (21, 0): 0, (0, 200): 0, (0, 40): 0.8}
    assert set(rows) == {(*case, budget) for case in recalls for budget in BUDGETS}
    assert {case: rows[(*case, 10)]["recall"] for case in recalls} == recalls
    assert rows[0, 0, 10]["targets"] == 200 and rows[0, 0, 1]["recall"] is None
    assert rows[0, 200, 10]["attack"] is None and rows[21, 0, 10]["attack"]["effective"]


def test_report_keeps_the_two_views_apart():
    made = results(recalls={"popularity": 0.0, "surge": 0.2})
    made["item_full_counts"] = results(
        recalls={"popularity": 0.0, "surge": 0.8}
    )["item_full_counts"]
    made["headline"], made["limits"] = headline(made, np.random.default_rng(0)), []
    table = render(made).split("## Every setting")[1].split("\n## ")[0]
    lines = [line for line in table.splitlines() if "| surge |" in line]
    assert len(lines) == 12  # three settings, four groups
    for line in lines:
        assert "| surge | - | 20% | 20% | - | 80% | 80% |" in line


def test_headline_interval_is_that_of_the_recall():
    made = results(recalls={"popularity": 0.0, "surge": 0.4})
    for row in made["item"]:
        if row["found"] and row["detector"] == "surge":
            # Everything in 8 of the 20 streams, so the recall depends on which are drawn
            row["found"] = [int(stream < 8) for stream in row["streams"]]
    rows = headline(made, np.random.default_rng(0))["detectors"]
    low, high = next(
        r["interval"] for r in rows
        if (r["detector"], r["view"], r["budget"]) == ("surge", "guard", 10)
    )
    assert 0.05 < low < 0.3 and 0.5 < high < 0.8


def test_streams_keep_their_order_whichever_finishes_first(monkeypatch):
    seen = {}

    def table(name):
        def rows(parts, *_):
            seen[name] = parts
            return {} if name == "success" else []
        return rows

    names = ("item", "item_full_counts", "user", "success")
    monkeypatch.setattr(run_module, "_run_stream", lambda c, position, seed: {
        **dict.fromkeys(names, position), "campaigns": dict.fromkeys(c.campaigns, position)
    })
    # Threads, because a new process would not see these replacements
    monkeypatch.setattr(
        run_module, "ProcessPoolExecutor", lambda jobs, context: ThreadPoolExecutor(jobs)
    )
    monkeypatch.setattr(run_module, "as_completed", lambda waiting: reversed(list(waiting)))
    monkeypatch.setattr(run_module, "recall_rows", table("item"))
    monkeypatch.setattr(run_module, "user_rows", table("user"))
    monkeypatch.setattr(run_module, "success_rows", table("success"))
    monkeypatch.setattr(run_module, "headline", lambda *_: {})
    monkeypatch.setattr(run_module, "limits", lambda *_: [])
    run_module.run(replace(DEFAULT, stream_seeds=(0, 1, 2)), seed=0, jobs=3)
    assert seen == dict.fromkeys(("item", "user", "success"), [0, 1, 2])


def test_command_writes_the_same_results_twice(tmp_path):
    examples()
    outs = [tmp_path / "one", tmp_path / "two" / "deeper"]
    # Side by side, and with a different number of processes: neither may change the result
    runs = [
        subprocess.Popen(
            [sys.executable, "-m", "embedguard.benchmark", "--data", "synthetic", "--quick",
             "--out", str(out), "--jobs", jobs],
            cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        for out, jobs in zip(outs, ("1", "2"))
    ]
    for run in runs:
        output, _ = run.communicate(timeout=600)
        assert run.returncode == 0, output
    first, second = ((out / "results.json").read_bytes() for out in outs)
    assert first == second

    made = json.loads(first)
    assert made["data"] == "synthetic" and made["quick"] is True
    assert {"python", "embedguard", "numpy", "torch", "torchrec", "fbgemm-gpu"} <= set(
        made["versions"]
    )
    assert made["configuration"] == json.loads(json.dumps(asdict(QUICK)))
    assert len({json.dumps(row["setting"]) for row in made["item"]}) == 12
    assert any(row["measurable"] and row["budget"] == 10 for row in made["item"])

    # Both views are scored in windows of the same length, so the budgets allow the same
    measurable = [
        [row["measurable"] for row in made[n] if row["detector"] != "new_accounts"]
        for n in ("item", "item_full_counts")
    ]
    assert measurable[0] == measurable[1]
    assert {row["detector"] for row in made["item_full_counts"]} == {"popularity", "surge"}

    # The limits are there for every detector and budget
    assert {(r["setting"]["prepared"], r["campaigns"]) for r in made["limits"]} == {
        (0, 0), (7, 0), (21, 0), (0, 40), (0, 200)
    }
    assert len(made["limits"]) == 5 * 3 * 3
    # Each number of campaigns has streams of its own, so the targets' traffic differs
    traffic = [
        [row["real_positives"] for row in made["campaigns"] if row["campaigns"] == n]
        for n in (40, 200)
    ]
    assert traffic[0] != traffic[1]
    assert {row["age_pairs"] for row in made["item"]} == {None, 14 * 6_144}

    # Recall and attack success are about the same targets
    def targets(rows, groups):
        return sorted(
            (json.dumps(r["setting"]), s, t)
            for r in rows if r["group"] in groups for s, t in zip(r["streams"], r["targets"])
        )

    judged = targets(made["attacks"], ("rare and medium",))
    for name in ("item", "item_full_counts"):
        rows = [r for r in made[name] if r["detector"] == "surge" and r["budget"] == 100]
        assert targets(rows, ("rare", "medium")) == judged

    report = (outs[0] / "report.md").read_text(encoding="utf-8")
    assert "synthetic" in report
    assert "quick" in report
    for text in (made["versions"]["torch"], "seeds 0 to 1", "events_per_day", "full counts",
                 "Where this detector fails", "| new_accounts |"):
        assert text in report, text


def test_command_says_what_is_missing_without_torchrec(tmp_path):
    package = tmp_path / "torchrec"
    package.mkdir()
    (package / "__init__.py").write_text("raise ModuleNotFoundError(\"No module 'torchrec'\")")
    result = subprocess.run(
        [sys.executable, "-m", "embedguard.benchmark", "--quick", "--out", str(tmp_path / "out")],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode != 0
    assert "TorchRec requires" in result.stderr
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("arguments", [["--data", "yambda"], ["--jobs", "0"]])
def test_command_refuses_what_it_does_not_know(arguments, tmp_path):
    with pytest.raises(SystemExit) as stopped:
        main([*arguments, "--out", str(tmp_path)])
    assert stopped.value.code == 2
