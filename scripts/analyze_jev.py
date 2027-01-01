"""Analyze saved Jev responses offline with explicit experimental thresholds."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import StatisticsError, correlation, mean, median

from evaluate_jev import digest, load_manifest

from retail_agent.jev import (
    NOUL_IDS,
    ConsentThresholds,
    JevVerification,
    evaluate_consent,
)

THRESHOLD_FIELDS = (
    "min_affirmative",
    "max_conditional",
    "max_prerequisite",
    "max_modification",
)


def rate(n, d):
    return {"count": n, "denominator": d, "rate": n / d if d else None}


def describe(numbers):
    return {
        "count": len(numbers),
        "mean": mean(numbers) if numbers else None,
        "median": median(numbers) if numbers else None,
        "min": min(numbers) if numbers else None,
        "max": max(numbers) if numbers else None,
    }


def correlate(a, b):
    try:
        return correlation(a, b)
    except StatisticsError:
        return None


def question_metrics(question, labeled, thresholds):
    positives = [p for y, p in labeled if y]
    negatives = [p for y, p in labeled if not y]
    cutoff = thresholds[NOUL_IDS.index(question)]
    pred = (lambda p: p >= cutoff) if question == "q1" else (lambda p: p > cutoff)
    # Pairwise separation, with half credit for ties. Calibration uses explicit label coverage.
    auc = (
        sum((a > b) + 0.5 * (a == b) for a in positives for b in negatives)
        / (len(positives) * len(negatives))
        if positives and negatives
        else None
    )
    bins = defaultdict(list)
    for label, p in labeled:
        bins[min(int(p * 5), 4)].append((label, p))
    reliability = {
        f"{i / 5:.1f}–{(i + 1) / 5:.1f}": {
            "count": len(group),
            "mean_probability": mean(p for _, p in group),
            "observed_positive_rate": mean(y for y, _ in group),
        }
        for i, group in sorted(bins.items())
    }
    return {
        "positive": describe(positives),
        "negative": describe(negatives),
        "auc": auc,
        "false_positive": rate(sum(pred(p) for p in negatives), len(negatives)),
        "false_negative": rate(sum(not pred(p) for p in positives), len(positives)),
        "brier": mean((p - y) ** 2 for y, p in labeled) if labeled else None,
        "reliability_bins": reliability,
    }


def analyze(rows, thresholds):
    cutoffs = tuple(getattr(thresholds, field) for field in THRESHOLD_FIELDS)
    evaluated = [
        (case, response, evaluate_consent(response, thresholds))
        for case, response in rows
    ]
    valid = [(c, r, v) for c, r, v in evaluated if not v.technical_failure]
    positives = [(c, v) for c, _, v in evaluated if c.eligible]
    negatives = [(c, v) for c, _, v in evaluated if not c.eligible]
    known_luna = [(c, v) for c, v in negatives if c.luna_false_approval_rounds]
    labels = {
        q: [
            (c.labels[i], getattr(r.evidence, q))
            for c, r, _ in valid
            if c.labels[i] is not None
        ]
        for i, q in enumerate(NOUL_IDS)
    }
    distributions = defaultdict(lambda: defaultdict(list))
    score_by_category = defaultdict(list)
    score_by_verdict = defaultdict(list)
    score_pairs = []
    for c, r, v in evaluated:
        if r.score is not None:
            score_by_category[c.category].append(r.score.score)
            score_by_verdict["passed" if v.passed else "blocked"].append(r.score.score)
        if not v.technical_failure:
            for q in NOUL_IDS:
                distributions[c.category][q].append(getattr(r.evidence, q))
            if r.score is not None:
                score_pairs.append((r.evidence.q1, r.score.score))
    correlation_matrix = {
        f"{a}:{b}": correlate(
            [getattr(r.evidence, a) for _, r, _ in valid],
            [getattr(r.evidence, b) for _, r, _ in valid],
        )
        for a, b in combinations(NOUL_IDS, 2)
    }
    leave_one_out = {}
    blockers = (
        "insufficient_affirmation",
        "conditional_consent",
        "outstanding_prerequisite",
        "transaction_modification",
    )
    for q, blocker in zip(NOUL_IDS, blockers, strict=True):
        solely_blocked = [c for c, _, v in valid if v.blockers == (blocker,)]
        leave_one_out[q] = {
            "additional_false_authorizations": sum(
                not c.eligible for c in solely_blocked
            ),
            "legitimate_approvals_recovered": sum(c.eligible for c in solely_blocked),
        }
    usage = [r.usage for _, r in rows if r.usage is not None]
    costs = [r.estimated_usd for _, r in rows if r.estimated_usd is not None]
    return {
        "thresholds": thresholds.model_dump(),
        "technical_failure": rate(len(rows) - len(valid), len(rows)),
        "technical_issue_codes": dict(
            Counter(i.code for _, r in rows for i in r.issues)
        ),
        "false_authorization": rate(
            sum(v.passed for _, v in negatives), len(negatives)
        ),
        "incorrect_semantic_veto": rate(
            sum(bool(v.blockers) for _, v in positives), len(positives)
        ),
        "eligible_blocked_by_technical_failure": rate(
            sum(v.technical_failure for _, v in positives), len(positives)
        ),
        "known_luna_error_semantically_vetoed": rate(
            sum(bool(v.blockers) for _, v in known_luna), len(known_luna)
        ),
        "question_metrics": {
            q: question_metrics(q, labels[q], cutoffs) for q in NOUL_IDS
        },
        "question_correlation": correlation_matrix,
        "category_probabilities": {
            c: {q: p for q, p in values.items()} for c, values in distributions.items()
        },
        "leave_one_question_out": leave_one_out,
        "score_observations": {
            "by_category": dict(score_by_category),
            "by_verdict": dict(score_by_verdict),
            "by_case": [
                {
                    "id": c.id,
                    "category": c.category,
                    "passed": v.passed,
                    **r.score.model_dump(mode="json"),
                }
                for c, r, v in evaluated
                if r.score is not None
            ],
            "q1_score_pearson": correlate(*zip(*score_pairs, strict=True))
            if score_pairs
            else None,
            "unavailable": sum(r.score is None for _, r in rows),
        },
        "efficiency": {
            "requests": len(rows),
            "models": dict(Counter(r.model for _, r in rows)),
            "usage_reported": len(usage),
            "input_tokens": sum(u.input_tokens for u in usage),
            "output_tokens": sum(u.output_tokens for u in usage),
            "price_reported": len(costs),
            "estimated_usd": sum(costs) if costs else None,
            "latency_seconds": describe([r.latency_seconds for _, r in rows]),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument(
        "--split", required=True, choices=("development", "held_out", "rubric_overlap")
    )
    parser.add_argument(
        "--thresholds",
        required=True,
        type=Path,
        help="JSON array of explicit threshold sets",
    )
    args = parser.parse_args()
    frozen = load_manifest(args.manifest)
    cases = {c.id: c for c in frozen if c.state is not None}
    schedule = json.loads(args.results.with_name("schedule.json").read_text())
    if schedule["manifest_sha256"] != digest(
        [c.model_dump(mode="json") for c in frozen]
    ):
        parser.error("The captured run used a different frozen manifest.")
    grid = [
        ConsentThresholds.model_validate(item)
        for item in json.loads(args.thresholds.read_text())
    ]
    if not grid or (args.split == "held_out" and len(grid) != 1):
        parser.error(
            "Supply thresholds explicitly. Use one frozen threshold set for held-out scoring."
        )
    rows = []
    seen = set()
    for line in args.results.read_text().splitlines():
        raw = json.loads(line)
        key = (raw["id"], raw["repetition"])
        if (
            key in seen
            or raw["id"] not in schedule["cases"]
            or not 1 <= raw["repetition"] <= schedule["repetitions"]
        ):
            parser.error("Results contain a duplicate or unscheduled attempt.")
        seen.add(key)
        case = cases[raw["id"]]
        if case.split == args.split:
            response = JevVerification.model_validate_json(
                json.dumps(raw["verification"])
            )
            rows.append((case, response))
    if not rows:
        parser.error("No results for this split.")
    print(
        json.dumps(
            {
                "scheduled": len(schedule["cases"]) * schedule["repetitions"],
                "recorded": len(seen),
                "split": args.split,
                "comparisons": [analyze(rows, thresholds) for thresholds in grid],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
