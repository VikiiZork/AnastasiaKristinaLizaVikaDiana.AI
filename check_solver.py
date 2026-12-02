"""Reproduce the scooter solver benchmark and export one CSV row per case."""

import argparse
import csv
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter


MODES = ("greedy_auto", "solver_auto", "solver_explicit")
METRICS = (
    "complete", "distance_km", "makespan_minutes", "vehicle_minutes",
    "unmet_target", "reroute_count",
)
CASE_FIELDS = ("case_id", "difficulty", "period", "deadline_minutes", "closure_count")
FIELDS = [
    *CASE_FIELDS,
    *(f"{mode}_{metric}" for mode in MODES for metric in METRICS),
    "solver_online_reroute_count", "error",
]


def check(path):
    from benchmarks_v2.benchmark import evaluate, greedy
    from routing import online_reroute_sim
    from solver import load_case, plan_stops

    case = load_case(path)
    baseline, automatic, explicit = {}, {}, {}
    errors = []
    try:
        # Both plans omit edge_ids here, so the evaluator chooses the roads.
        baseline = evaluate(case, greedy(case))
    except ValueError as exc:
        errors.append(f"Greedy: {exc}")

    online_reroutes = None
    try:
        plan = plan_stops(case)
        automatic = evaluate(case, plan)
        online = online_reroute_sim(case, plan, strict_deadline=True)
        if online.get("ok"):
            online_reroutes = online["metrics"]["reroute_count"]
            explicit = evaluate(case, online["executed_solution"])
        else:
            errors.append(f"Online replay: {online['error']}")
    except ValueError as exc:
        errors.append(f"Solver: {exc}")

    results = (baseline, automatic, explicit)
    row = {
        "case_id": case["id"],
        "difficulty": case["difficulty"],
        "period": case["period"],
        "deadline_minutes": case["deadline_minutes"],
        "closure_count": len(case["events"]),
        "solver_online_reroute_count": online_reroutes,
        "error": " | ".join(errors),
    }
    for mode, metrics in zip(MODES, results):
        for metric in METRICS:
            value = metrics.get(metric)
            if isinstance(value, bool):
                value = str(value).lower()
            elif isinstance(value, float):
                value = round(value, 9)
            row[f"{mode}_{metric}"] = value
    return path.name, results, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="repository containing solver.py")
    parser.add_argument("--all", action="store_true", help="run the full suite instead of the smoke sample")
    parser.add_argument("--csv", type=Path, default=Path("benchmark_results.csv"), help="per-case CSV output")
    args = parser.parse_args()
    repo = args.repo.resolve()
    if not (repo / "solver.py").is_file():
        parser.error(f"solver.py not found in {repo}; pass the project directory with --repo")
    sys.path.insert(0, str(repo))
    paths = sorted((repo / "benchmarks_v2" / "cases").glob("*.json"))
    if not paths:
        parser.error(f"No cases found in {repo / 'benchmarks_v2' / 'cases'}")
    if not args.all:
        paths = [
            path for path in paths
            if path.stem.startswith("edge_") or path.stem.rsplit("_", 1)[-1] in ("s11", "s46", "s84")
        ]

    start = perf_counter()
    stats = defaultdict(list)
    with args.csv.open("w", encoding="utf-8", newline="") as output, ProcessPoolExecutor(max_workers=4) as pool:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        for name, results, row in pool.map(check, paths, chunksize=4):
            writer.writerow(row)
            baseline, automatic, explicit = results
            stats[row["difficulty"]].append(results)
            if not all(result.get("complete") for result in results):
                print("FAIL", name, *(result.get("complete") for result in results), row["error"], flush=True)
            if automatic.get('complete') and explicit.get('complete'):
                km_diff = abs(explicit['distance_km']-automatic['distance_km'])
                minute_diff = abs(explicit['makespan_minutes']-automatic['makespan_minutes'])
                if max(km_diff, minute_diff) > 1e-8:
                    print('MODES_DIFFER', name, km_diff, minute_diff, flush=True)
    stats['total'] = [row for rows in stats.values() for row in rows]
    for level, rows in stats.items():
        valid = [(b, a, e) for b, a, e in rows if b.get('complete') and a.get('complete') and e.get('complete')]
        averages = {}
        for metric in ('distance_km', 'makespan_minutes'):
            averages[metric] = tuple(round(mean(row[i][metric] for row in valid), 4) for i in range(3)) if valid else ()
        delta = [a['distance_km'] - b['distance_km'] for b, a, _ in valid]
        compare = sum(d < -1e-8 for d in delta), sum(abs(d)<=1e-8 for d in delta), sum(d>1e-8 for d in delta)
        print(level, len(rows), 'complete base/auto/edge', [sum(bool(row[i].get('complete')) for row in rows) for i in range(3)], 'mean km/minutes', averages, 'better/equal/worse', compare)
    print('seconds', round(perf_counter()-start, 2))

if __name__ == '__main__':
    main()
