"""Generate reproducible synthetic weekday road graphs and reference cases."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import random

from benchmark import ROOT, PERIODS, WINDOWS, validate_case, write_json

LEVELS = {
    "easy": (4, 2, 2, 150, 165, 22, 1),
    "medium": (6, 4, 3, 166, 182, 48, 1),
    "hard": (8, 8, 5, 183, 200, 66, 2),
}
KINDS = ("residential", "transit", "business", "leisure")
TARGET_WEIGHTS = {
    "morning": (6, 4, 1, 1), "daytime": (1, 2, 6, 5),
    "evening": (2, 6, 4, 6), "night": (6, 1, 1, 1),
}
NEXT_PERIOD = dict(zip(PERIODS, PERIODS[1:] + PERIODS[:1]))
DEFAULT_COUNT = 1000
TRAFFIC_SPEEDS = dict(zip(PERIODS, (24, 32, 22, 37)))


def base(case_id, difficulty, period):
    return {
        "version": 2, "id": case_id, "difficulty": difficulty, "period": period,
        "day_type": "weekday", "deadline_minutes": WINDOWS[period],
        "synthetic": True, "distance_model": "weighted_graph",
        "nodes": [], "edges": [], "stations": [], "trucks": [], "events": [],
    }


def road(source, target, km, minutes):
    return {"id": f"{source}_{target}", "from": source, "to": target,
            "distance_km": km, "travel_minutes": minutes}


def truck(i, node):
    return {"id": f"v{i}", "start_node_id": node, "capacity": 10, "initial_load": 0}


def make_case(level, period, seed):
    width, height, fleet, min_stock, max_stock, transfers, closure_count = LEVELS[level]
    rng = random.Random(f"scooter-benchmark-v2:{level}:{period}:{seed}")
    case = base(f"{level}_{period}_s{seed}", level, period)
    case["seed"] = seed
    ids = [f"n{i:03d}" for i in range(width * height)]
    case["nodes"] = [{"id": nid, "x_km": i % width * 0.65, "y_km": i // width * 0.65}
                     for i, nid in enumerate(ids)]
    horizontal = []
    for i, nid in enumerate(ids):
        neighbors = []
        if i % width + 1 < width:
            neighbors.append((ids[i + 1], True))
        if i // width + 1 < height:
            neighbors.append((ids[i + width], False))
        for other, is_horizontal in neighbors:
            km = round(rng.uniform(0.65, 1.05), 2)
            pair = []
            for source, target in ((nid, other), (other, nid)):
                weights = {slot: round(km / speed * 60 * rng.uniform(0.85, 1.35), 2)
                           for slot, speed in TRAFFIC_SPEEDS.items()}
                edge = road(source, target, km, weights)
                case["edges"].append(edge)
                pair.append(edge["id"])
            if is_horizontal:
                horizontal.append((i // width, pair))

    # Keep the first row and every vertical lane open, so all stations remain reachable.
    closures = [edge_ids for row, edge_ids in horizontal if row > 0]
    for i, edge_ids in enumerate(rng.sample(closures, closure_count)):
        case["events"].append({"at_minute": 2 + i * 5, "edge_ids": edge_ids})

    # Intersections stay in the graph even if they have no parking station.
    parking_nodes = sorted(rng.sample(ids, len(ids) - max(1, len(ids) // 5)))
    kinds = [i % len(KINDS) for i in range(len(parking_nodes))]
    weights = [TARGET_WEIGHTS[NEXT_PERIOD[period]][kind] for kind in kinds]
    total = rng.randint(min_stock, max_stock)
    targets = [0] * len(parking_nodes)
    for i in rng.choices(range(len(kinds)), weights=weights, k=total):
        targets[i] += 1
    eligible = [i for i, n in enumerate(targets) if n > 0]
    donors = set(rng.sample(eligible, max(1, len(eligible) // 2)))
    receivers = [i for i in range(len(kinds)) if i not in donors]
    stocks = targets.copy()
    for _ in range(min(transfers, sum(targets[i] for i in donors))):
        source = rng.choice(sorted(i for i in donors if stocks[i] > 0))
        stocks[source] -= 1
        stocks[rng.choice(receivers)] += 1
    case["stations"] = [
        {"id": f"s{i:03d}", "node_id": node, "kind": KINDS[kind],
         "available": stock, "target": target}
        for i, (node, kind, stock, target) in enumerate(zip(parking_nodes, kinds, stocks, targets))
    ]
    case["trucks"] = [truck(i, node) for i, node in enumerate(rng.sample(ids, fleet))]
    return case


def stop(station_id, **actions):
    return {"station_id": station_id, **actions}


def plan(*routes):
    return {"routes": [{"truck_id": f"v{i}", "stops": stops} for i, stops in enumerate(routes)]}


def reference_case(name, *, a=6, b=0, period="morning", closure=None, second_start="B"):
    case = base(f"edge_{name}", "edge", period)
    case["nodes"] = [{"id": node} for node in ("A", "B", "C", "D", "X")]
    for source, target, km, minutes in (
        ("A", "X", 1, 2), ("X", "D", 1, 2), ("X", "C", 1.2, 3), ("C", "D", 1.2, 3),
        ("B", "D", 1.5, 3),
    ):
        for left, right in ((source, target), (target, source)):
            weights = dict.fromkeys(PERIODS, minutes)
            if (left, right) == ("X", "D"):
                weights["evening"] = 10
            case["edges"].append(road(left, right, km, weights))
    case["stations"] = [
        {"id": "a", "node_id": "A", "available": a, "target": 0},
        {"id": "b", "node_id": "B", "available": b, "target": 0},
        {"id": "d", "node_id": "D", "available": 150 - a - b, "target": 150},
    ]
    case["trucks"] = [truck(0, "A"), truck(1, second_start)]
    if closure is not None:
        case["events"] = [{"at_minute": closure, "edge_ids": ["X_D", "D_X"]}]
    return case


def edge_cases():
    a6 = [stop("a", pickup=6), stop("d", drop=6)]
    b6 = [stop("b", pickup=6), stop("d", drop=6)]
    a10 = [stop("a", pickup=10), stop("d", drop=10)]
    definitions = [
        (reference_case("balanced", a=0), plan(), 0, 0, 0),
        (reference_case("single_transfer"), plan(a6), 4, 2, 0),
        (reference_case("parallel_vans", b=6), plan(a6, b6), 4, 3.5, 0),
        (reference_case("capacity_multiple_trips", a=20, second_start="A"), plan(a10 * 2), 12, 6, 0),
        (reference_case("closure_detour", b=6, closure=1), plan(a6, b6), 8, 4.9, 1),
        (reference_case("closure_at_junction", closure=2), plan(a6), 8, 3.4, 1),
        (reference_case("closure_during_traversal", closure=3), plan(a6), 4, 2, 0),
        (reference_case("traffic_changes_path", period="evening"), plan(a6), 8, 3.4, 0),
        (reference_case("submitted_detour", closure=1),
         plan([stop("a", pickup=6), stop("d", drop=6, edge_ids=["A_X", "X_C", "C_D"])]), 8, 3.4, 0),
    ]
    for case, solution, minutes, km, reroutes in definitions:
        expected = {"makespan_minutes": minutes, "distance_km": km, "unmet_target": 0,
                    "reroute_count": reroutes, "complete": True}
        yield case, solution, expected


def generate(output, seeds=None, count=None):
    output = Path(output)
    references = list(edge_cases())
    if seeds is not None:
        if count is not None:
            raise ValueError("Choose either count or explicit seeds")
        if not seeds or any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds):
            raise ValueError("Seeds must be unique integers and nonempty")
        cases = [make_case(level, period, seed) for level in LEVELS for period in PERIODS for seed in seeds]
    else:
        count = DEFAULT_COUNT if count is None else count
        if type(count) is not int or count < len(references):
            raise ValueError(f"Count must be an integer >= {len(references)}")
        normal_count = count - len(references)
        combinations = [(level, period) for period in PERIODS for level in LEVELS]
        seed_count = (normal_count + len(combinations) - 1) // len(combinations)
        seeds = ([11, 22, 33] + list(range(34, 34 + max(0, seed_count - 3))))[:seed_count]
        cases = [make_case(*combinations[i % len(combinations)], seeds[i // len(combinations)])
                 for i in range(normal_count)]
    cases.extend(case for case, _, _ in references)
    expected_names = {f"{case['id']}.json" for case in cases}
    existing_names = {file.name for file in (output / "cases").glob("*.json")}
    if existing_names - expected_names:
        raise ValueError("Output contains cases outside the requested suite; use a fresh directory")

    entries = []
    for case in cases:
        validate_case(case)
        path = output / "cases" / f"{case['id']}.json"
        write_json(path, case)
        entries.append({
            "id": case["id"], "file": f"cases/{path.name}",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "difficulty": case["difficulty"], "period": case["period"],
            "stations": len(case["stations"]), "edges": len(case["edges"]),
            "trucks": len(case["trucks"]), "closures": len(case["events"]),
        })
    for case, solution, expected in references:
        write_json(output / "reference" / f"{case['id']}.json",
                   {"solution": solution, "expected": expected})
    write_json(output / "manifest.json", {"version": 2, "total_cases": len(cases),
                                          "seeds": seeds, "cases": entries})
    counts = dict(Counter(case["difficulty"] for case in cases))
    print(f"Generated {len(cases)} cases: {counts} -> {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--count", type=int, help="Total including nine references (default 1000)")
    selection.add_argument("--seeds", type=int, nargs="+", help="Twelve scenarios per seed plus nine references")
    args = parser.parse_args()
    try:
        generate(args.output, args.seeds, args.count)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
