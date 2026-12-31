"""The benchmark's headline and its report in Markdown, from the tables of one run."""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, replace

import numpy as np

from .replay import PAIRS_VIEW, AttackSetting, NewAccountScorer, Popularity, Surge
from .scoring import BUDGETS, PASS_BUDGET, PASS_RECALL, paired_interval
from .training import JUDGED, RISE, SUCCESS_SHARE

HEADLINE = AttackSetting()  # 3% fake users, 7 days, 30 proportional fillers
ONE_EACH = replace(HEADLINE, targets=1)  # the same attack, on fewer targets
BASELINES = (Popularity.name, Surge.name)
_JUDGED_GROUPS = "rare and medium"  # the pass mark covers these targets
_NOT_MEASURABLE = "not measurable"


def passes(detector: str, rows: Sequence[dict], rng: np.random.Generator) -> bool | None:
    """Whether a detector meets the design's pass mark in the headline setting.

    `rows` come from `recall_table` on the guard's view. On rare and medium targets, the detector
    must find at least half at 10 flags per million lookups, and beat both baselines with the
    98.3% interval of each difference above zero. A baseline cannot pass. None means that this
    budget is not measurable on these streams.

    This does not ask whether the attacks worked. `headline` does.
    """
    if detector in BASELINES:
        return False
    found = {name: _pooled(rows, name, PASS_BUDGET) for name in (detector, *BASELINES)}
    if any(runs is None for runs in found.values()):
        return None
    own, streams = found[detector]["found"], found[detector]["streams"]
    leads = [paired_interval(own, found[name]["found"], streams, rng)[0] for name in BASELINES]
    return bool(np.mean(own) >= PASS_RECALL and min(leads) > 0)


def headline(results: dict, rng: np.random.Generator) -> dict:
    """Recall on rare and medium targets in the headline setting, and who passes.

    `results` holds the tables `item`, `item_full_counts`, `attacks` and `quality`. If the
    attacks did not work, or the model they were tried on is no better than a popularity
    ranking, `withheld` says so and no detector is listed.
    """
    attack = _attack(results, asdict(HEADLINE), _JUDGED_GROUPS)
    quality = next(row for row in results["quality"] if row["days"] == HEADLINE.days)
    withheld = []
    if not attack["effective"]:
        withheld.append(
            f"The attack worked on {attack['share']:.0%} of the rare and medium targets, and "
            f"{SUCCESS_SHARE:.0%} are needed."
        )
    if not quality["better"]:
        withheld.append(
            "The model that the attacks were tried on does not reliably beat a popularity ranking."
        )
    kept = ("share", "interval", "effective", "rise_hr10", "rise_hr100", "model_seeds")
    result = {
        "setting": asdict(HEADLINE), "groups": list(JUDGED[_JUDGED_GROUPS]),
        "attack": {name: attack[name] for name in kept},
        "withheld": withheld, "detectors": [], "passes": {},
        "age_pairs": {row["detector"]: row["age_pairs"] for row in results["item"]},
    }
    if withheld:
        return result

    worked = {
        (stream, target)
        for stream, target, rise in zip(attack["streams"], attack["targets"], attack["rises"])
        if rise >= RISE - 1e-9  # as in `effect`
    }
    for table in ("item", "item_full_counts"):
        for detector, view in {row["detector"]: row["view"] for row in results[table]}.items():
            for budget in BUDGETS:
                result["detectors"].append({
                    "detector": detector, "view": view, "budget": budget,
                    **_recall(_pooled(results[table], detector, budget), worked, rng),
                })
    item = results["item"]
    result["passes"] = {name: passes(name, item, rng) for name in _names(item)}
    return result


def _overall(runs: dict, rng: np.random.Generator) -> dict:
    found = runs["found"]
    return {
        "recall": float(np.mean(found)),
        "interval": paired_interval(found, np.zeros(len(found)), runs["streams"], rng),
        "targets": len(found),
    }


def _recall(runs: dict | None, worked: set, rng: np.random.Generator) -> dict:
    """Recall on all targets, and on those whose attack worked."""
    if runs is None:
        names = ("recall", "interval", "targets", "worked_recall", "worked_targets")
        return dict.fromkeys(names)
    found, streams = runs["found"], runs["streams"]
    chosen = [f for f, *key in zip(found, streams, runs["targets"]) if tuple(key) in worked]
    return {
        **_overall(runs, rng), "worked_recall": float(np.mean(chosen)),
        "worked_targets": len(chosen),
    }


def limits(results: dict, rng: np.random.Generator) -> list[dict]:
    """Recall on rare and medium targets where the new-account detector is expected to fail.

    The headline setting comes first, to compare with. Then the settings with accounts that
    were prepared, and the headline setting on streams with harmless campaigns, from the table
    `campaigns`. All detectors are there, and nothing is left out for being ineffective.
    """
    settings = {json.dumps(row["setting"]): row["setting"] for row in results["item"]}.values()
    usual = asdict(HEADLINE)
    cases = [(results["item"], usual, 0)]
    cases += [(results["item"], setting, 0) for setting in settings if setting["prepared"]]
    for n in dict.fromkeys(row["campaigns"] for row in results["campaigns"]):
        rows = [row for row in results["campaigns"] if row["campaigns"] == n]
        cases.append((rows, asdict(ONE_EACH), n))
    made = []
    for rows, setting, n in cases:
        attack = None if n else _attack(results, setting, _JUDGED_GROUPS)
        for detector in _names(rows):
            for budget in BUDGETS:
                runs = _pooled(rows, detector, budget, setting)
                recall = dict.fromkeys(("recall", "interval", "targets"))
                if runs is not None:
                    recall = _overall(runs, rng)
                made.append({
                    "setting": setting, "campaigns": n, "detector": detector, "budget": budget,
                    "attack": attack and {k: attack[k] for k in ("share", "interval", "effective")},
                    **recall,
                })
    return made


def _pooled(
    rows: Sequence[dict], detector: str, budget: int, setting: dict | None = None
) -> dict[str, list] | None:
    """Every rare and medium target of one setting, or None if not measurable.

    Without a setting, it is that of the headline.
    """
    setting = setting or asdict(HEADLINE)
    chosen = [
        row for group in JUDGED[_JUDGED_GROUPS] for row in rows
        if row["group"] == group and row["detector"] == detector and row["budget"] == budget
        and row["setting"] == setting
    ]
    if not chosen:
        raise ValueError(f"there are no results for the detector {detector} in {setting}")
    if not all(row["measurable"] for row in chosen):
        return None
    return {
        name: [value for row in chosen for value in row[name]]
        for name in ("found", "streams", "targets")
    }


def _names(rows: Sequence[dict]) -> list[str]:
    return list(dict.fromkeys(row["detector"] for row in rows))


def _attack(results: dict, setting: dict, judged: str) -> dict:
    return next(
        row for row in results["attacks"] if row["setting"] == setting and row["group"] == judged
    )


def render(results: dict) -> str:
    """The report, from all tables of a run and its `headline`."""
    seeds = results["configuration"]["stream_seeds"]
    versions = ", ".join(f"{name} {version}" for name, version in results["versions"].items())
    lines = [
        "# EmbedGuard benchmark",
        "",
        "**All results here are on synthetic data.** They say nothing about real traffic. The "
        "attacks are not optimised against a model.",
        "",
    ]
    if results["quick"]:
        lines += ["This was a quick run. It checks that the benchmark works, and is far too small "
                  "for conclusions.", ""]
    lines += [
        f"- Data: {results['data']}, {len(seeds)} streams with the seeds {seeds[0]} to {seeds[-1]}",
        f"- Seed for attacks and intervals: {results['seed']}",
        f"- Versions: {versions}",
        f"- The guard's view: {results['item'][0]['view']}",
        "",
        "Recall is the share of attacked items that a detector flags, and that it does not flag "
        f"without the attack. It may raise {', '.join(map(str, BUDGETS[:-1]))} or {BUDGETS[-1]} "
        "flags per million lookups. Where that allows no flag at all, the budget is "
        f"{_NOT_MEASURABLE}.",
        "",
        *_headline_lines(results["headline"], results["configuration"]["stream"]),
        *_limit_lines(results["limits"]),
        *_quality_lines(results["quality"]),
        *_setting_lines(results),
        *_detail_lines(results["item"]),
        *_user_lines(results["user"]),
        "## Configuration",
        "",
        "```json",
        json.dumps(results["configuration"], indent=2),
        "```",
    ]
    return "\n".join(lines) + "\n"


def _headline_lines(result: dict, stream: dict) -> list[str]:
    attack = result["attack"]
    lines = [
        "## Headline",
        "",
        f"{_describe(result['setting'])}. Rare and medium targets only.",
        "",
        f"The attack worked on {_share(attack['share'], attack['interval'])} of the targets. It "
        f"works on a target if HR@100 rises by at least {RISE}. On average, HR@100 rose by "
        f"{attack['rise_hr100']:.4f} and HR@10 by {attack['rise_hr10']:.4f}.",
        "",
    ]
    if result["withheld"]:
        return lines + [
            "**No detector can be judged against the pass mark.** The headline is withheld:",
            "",
            *(f"- {reason}" for reason in result["withheld"]),
            "",
        ]
    guard = result["detectors"][0]["view"]
    lines += _table(
        ["Detector", "Counts", "Flags per million", "Recall (98.3% interval)",
         "Recall where the attack worked"],
        [
            [row["detector"], "guard's view" if row["view"] == guard else row["view"],
             row["budget"], _share(row["recall"], row["interval"]),
             _NOT_MEASURABLE if row["recall"] is None
             else f"{row['worked_recall']:.0%} of {row['worked_targets']}"]
            for row in result["detectors"]
        ],
    )
    pairs = [f"`{name}`" for name, age in result["age_pairs"].items() if age is not None]
    if pairs:
        lines += [
            f"{', '.join(pairs)} reads {PAIRS_VIEW}, which the guard gets in full. The others read "
            "the guard's view of the lookups.",
            "",
        ]
    lines += [
        f"To pass, a detector must find at least {PASS_RECALL:.0%} at {PASS_BUDGET} flags per "
        "million lookups on what the guard gives it, and reliably beat both baselines.",
        "",
    ]
    words = {
        True: "passes on synthetic data", False: "does not pass",
        None: "cannot be judged, not measurable",
    }
    for name, passed in result["passes"].items():
        verdict = "baseline" if name in BASELINES else words[passed]
        age = result["age_pairs"][name]
        if passed and age is not None:
            days = round(age / stream["events_per_day"])
            verdict += (
                f", for accounts first used less than {age:,} pairs, {_days(days)} of this "
                "stream, before"
            )
        lines.append(f"- `{name}`: {verdict}")
    return lines + [""]


def _limit_lines(rows: Sequence[dict]) -> list[str]:
    """The limits of the new-account detector, whatever they show."""
    cases: dict[tuple, dict[int, dict]] = {}
    for row in rows:
        key = json.dumps(row["setting"]), row["campaigns"], row["detector"]
        cases.setdefault(key, {})[row["budget"]] = row
    lines = []
    for budgets in cases.values():
        first = budgets[BUDGETS[0]]
        attack = first["attack"]
        worked = "not measured"
        if attack is not None:
            worked = _share(attack["share"], attack["interval"])
            worked += "" if attack["effective"] else ", **not effective**"
        lines.append([
            _describe(first["setting"]), first["campaigns"], worked, first["detector"],
            *(_share(budgets[b]["recall"], budgets[b]["interval"]) for b in BUDGETS),
            next((row["targets"] for row in budgets.values() if row["targets"]), "-"),
        ])
    return [
        "## Where this detector fails",
        "",
        f"`{NewAccountScorer.name}` looks for new accounts, so it has two limits. It does not see "
        "accounts that were first used long before the attack. The closer an account comes to "
        "that age, the fewer of its lookups in the attack count. And harmless campaigns, which "
        "bring many new users to one item, look like attacks to it. The first setting is the "
        "headline's, to compare with. Rare and medium targets only.",
        "",
        *_table(
            ["Setting", "Harmless campaigns", "Attack worked on (95% interval)", "Detector",
             *(f"Recall at {budget} (98.3% interval)" for budget in BUDGETS), "Targets"],
            lines,
        ),
    ]


def _quality_lines(quality: Sequence[dict]) -> list[str]:
    return [
        "## Is the model worth attacking?",
        "",
        "HR@100 on the day after each attack period, without an attack.",
        "",
        *_table(
            ["Attack period", "Model", "Popularity ranking", "Difference, 95% interval", "Better"],
            [
                [_days(row["days"]), f"{row['model']:.3f}", f"{row['popularity']:.3f}",
                 "{:.3f} to {:.3f}".format(*row["interval"]), "yes" if row["better"] else "no"]
                for row in quality
            ],
        ),
    ]


def _setting_lines(results: dict) -> list[str]:
    """One line per setting, item group and detector."""
    judged_with = {group: name for name, groups in JUDGED.items() for group in groups}
    full = {_key(row): row for row in results["item_full_counts"]}
    rows = {}
    for row in results["item"]:
        rows.setdefault((*_key(row)[:-1],), {})[row["budget"]] = row
    lines = []
    for budgets in rows.values():
        first = budgets[BUDGETS[0]]
        attack = _attack(results, first["setting"], judged_with[first["group"]])
        worked = _share(attack["share"], attack["interval"])
        reported = first["reported_share"]
        lines.append([
            _describe(first["setting"]), first["group"], len(first["targets"]),
            worked if attack["effective"] else f"{worked}, **not effective**", first["detector"],
            *(_recall_cell(budgets[budget]) for budget in BUDGETS),
            *(_recall_cell(full.get(_key(budgets[budget]))) for budget in BUDGETS),
            "-" if reported is None or first["age_pairs"] is not None else f"{reported:.0%}",
        ])
    return [
        "## Every setting",
        "",
        "Rare and medium targets are judged together on whether the attack worked. Recall in a "
        "setting that is not effective proves little, because the attack did no harm.",
        "",
        f"\"Full\" means {results['item_full_counts'][0]['view']}. \"Reported\" is the share of "
        "the target's lookups that the guard passes on. Neither applies to a detector that reads "
        "pairs, because the guard gets all of those.",
        "",
        *_table(
            ["Setting", "Group", "Targets", "Attack worked on (95% interval)", "Detector",
             *(f"Recall at {budget}" for budget in BUDGETS),
             *(f"Full, at {budget}" for budget in BUDGETS), "Reported"],
            lines,
        ),
    ]


def _detail_lines(rows: Sequence[dict]) -> list[str]:
    """What else the detectors flag, in the headline setting."""
    chosen = [
        row for row in rows if row["setting"] == asdict(HEADLINE) and row["measurable"]
    ]
    return [
        "## False flags in the headline setting",
        "",
        "Flags are per attacked run. Fillers count as neither right nor wrong. New items were "
        "released during the attack or in the three days before. The last column is what the "
        "threshold alone would raise without an attack: far from the budget, it has drifted.",
        "",
        *_table(
            ["Group", "Detector", "Flags per million", "Recall (98.3% interval)", "F1",
             "Median rank of the target", "Wrong, new items", "Wrong, existing items", "Fillers",
             "Clean flags per million"],
            [
                [row["group"], row["detector"], row["budget"],
                 _share(row["recall"], row["interval"]), f"{row['f1']:.2f}",
                 "outside the list" if row["median_rank"] is None else f"{row['median_rank']:g}",
                 f"{row['false_new']:.1f}", f"{row['false_existing']:.1f}",
                 f"{row['fillers_flagged']:.1f}", f"{row['clean_flags_per_million']:.1f}"]
                for row in chosen
            ],
        ),
    ]


def _user_lines(rows: Sequence[dict]) -> list[str]:
    return [
        "## Fake users",
        "",
        "The user table is scored apart and plays no part in the pass mark. \"Most possible\" is "
        "the share of fake users that the budget has room for.",
        "",
        *_table(
            ["Setting", "Detector", "Flags per million", "Fake users flagged (98.3% interval)",
             "Most possible", "Real users flagged"],
            [
                [_describe(row["setting"]), row["detector"], row["budget"],
                 _share(row["fakes_flagged"], row["interval"]),
                 *(("-", "-") if not row["measurable"]
                   else (f"{row['most_possible']:.0%}", f"{row['real_users_flagged']:.1f}"))]
                for row in rows
            ],
        ),
    ]


def _key(row: dict) -> tuple:
    return json.dumps(row["setting"]), row["group"], row["detector"], row["budget"]


def _describe(setting: dict) -> str:
    fillers = "as many" if setting["fillers"] is None else setting["fillers"]
    as_many = " as the median user has events" if setting["fillers"] is None else ""
    prepared = setting["prepared"]
    ahead = f", accounts first used {_days(prepared)} before" if prepared else ""
    return (
        f"{setting['share']:.1%} fake users, {_days(setting['days'])}, {fillers} "
        f"{setting['filler_kind']} fillers{as_many}{ahead}"
    ).replace(".0%", "%")


def _days(days: int) -> str:
    return "1 day" if days == 1 else f"{days} days"


def _share(value: float | None, interval: tuple[float, float] | None) -> str:
    if value is None:
        return _NOT_MEASURABLE
    return f"{value:.0%} ({interval[0]:.0%} to {interval[1]:.0%})"


def _recall_cell(row: dict | None) -> str:
    return "-" if row is None or not row["measurable"] else f"{row['recall']:.0%}"


def _table(header: list[str], rows: list[list]) -> list[str]:
    lines = [header, ["---"] * len(header), *rows]
    return ["| " + " | ".join(map(str, line)) + " |" for line in lines] + [""]
