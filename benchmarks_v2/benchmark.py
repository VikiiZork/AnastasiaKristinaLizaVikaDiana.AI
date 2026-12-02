"""Generate comparable metrics by replaying scooter routes on a weighted road graph."""

import argparse
from collections import defaultdict
import csv
from functools import lru_cache
from heapq import heappop, heappush
import json
import math
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent
PERIODS = ("morning", "daytime", "evening", "night")
WINDOWS = dict(zip(PERIODS, (180, 420, 300, 540)))
EPS = 1e-9


def integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def positive(value, name):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


def index(items, label):
    result = {}
    for item in items:
        key = item["id"]
        if not isinstance(key, str) or not key or key in result:
            raise ValueError(f"Invalid or repeated {label} ID: {key}")
        result[key] = item
    return result


def validate_case(case):
    if case["version"] != 2 or case["distance_model"] != "weighted_graph":
        raise ValueError("Expected a version 2 weighted graph case")
    period = case["period"]
    if period not in WINDOWS or case["day_type"] != "weekday":
        raise ValueError("Expected a valid weekday period")
    horizon = case["deadline_minutes"]
    positive(horizon, "deadline")
    if horizon > WINDOWS[period]:
        raise ValueError("Deadline runs past the next period")
    nodes = index(case["nodes"], "node")
    roads = index(case["edges"], "edge")
    for road in roads.values():
        if road["from"] not in nodes or road["to"] not in nodes or road["from"] == road["to"]:
            raise ValueError(f"Invalid endpoints on {road['id']}")
        positive(road["distance_km"], "distance_km")
        if set(road["travel_minutes"]) != set(PERIODS):
            raise ValueError(f"Expected travel weights for all periods on {road['id']}")
        for value in road["travel_minutes"].values():
            positive(value, "travel_minutes")

    stations = index(case["stations"], "station")
    for station in stations.values():
        if station["node_id"] not in nodes:
            raise ValueError(f"Unknown node for {station['id']}")
        integer(station["available"], "available")
        integer(station["target"], "target")
    stock = sum(s["available"] for s in stations.values())
    if not 150 <= stock <= 200 or stock != sum(s["target"] for s in stations.values()):
        raise ValueError("Expected 150–200 scooters and matching stock and target totals")

    trucks = index(case["trucks"], "truck")
    if not 2 <= len(trucks) <= 5:
        raise ValueError("Expected 2–5 trucks")
    for truck in trucks.values():
        if truck["start_node_id"] not in nodes or truck["capacity"] != 10 or truck["initial_load"] != 0:
            raise ValueError(f"{truck['id']}: expected a valid start and an empty 10-scooter truck")

    for event in case["events"]:
        minute = event["at_minute"]
        positive(minute, "closure time")
        ids = event["edge_ids"]
        if minute >= horizon or not ids or len(set(ids)) != len(ids) or any(i not in roads for i in ids):
            raise ValueError("Invalid road closure")


class RoadGraph:
    def __init__(self, case):
        self.period = case["period"]
        self.edges = index(case["edges"], "edge")
        self.outgoing = defaultdict(list)
        for edge in self.edges.values():
            self.outgoing[edge["from"]].append(edge)

    def minutes(self, edge):
        return edge["travel_minutes"][self.period]

    @lru_cache(maxsize=16384)
    def path(self, source, target, closed=frozenset()):
        """Return edge IDs, minutes and kilometers on the fastest available path."""
        queue = [(0.0, 0.0, source)]
        best = {source: (0.0, 0.0)}
        parent = {}
        while queue:
            minutes, km, node = heappop(queue)
            if (minutes, km) != best[node]:
                continue
            if node == target:
                route = []
                while node != source:
                    edge = parent[node]
                    route.append(edge["id"])
                    node = edge["from"]
                return tuple(reversed(route)), minutes, km
            for edge in self.outgoing[node]:
                if edge["id"] in closed:
                    continue
                following = edge["to"]
                cost = (minutes + self.minutes(edge), km + edge["distance_km"])
                if cost < best.get(following, (math.inf, math.inf)):
                    best[following] = cost
                    parent[following] = edge
                    heappush(queue, (*cost, following))
        return None


def parse_routes(solution, trucks, stations):
    if not isinstance(solution, dict) or set(solution) != {"routes"} or not isinstance(solution["routes"], list):
        raise ValueError("Solution must contain only a list of routes")
    plans = {}
    for route in solution["routes"]:
        if not isinstance(route, dict) or set(route) != {"truck_id", "stops"}:
            raise ValueError("Route must contain truck_id and stops only")
        tid, stops = route["truck_id"], route["stops"]
        if tid not in trucks or tid in plans or not isinstance(stops, list):
            raise ValueError(f"Unknown or repeated truck, or invalid stops: {tid}")
        for stop in stops:
            if (not isinstance(stop, dict) or set(stop) - {"station_id", "pickup", "drop", "edge_ids"}
                    or stop.get("station_id") not in stations):
                raise ValueError("Invalid stop fields or station")
            integer(stop.get("pickup", 0), "pickup")
            integer(stop.get("drop", 0), "drop")
            if "edge_ids" in stop and (not isinstance(stop["edge_ids"], list)
                                       or any(not isinstance(edge, str) for edge in stop["edge_ids"])):
                raise ValueError("edge_ids must be a list of strings")
        plans[tid] = stops
    return plans


def evaluate(case, solution):
    """Replay vans in time order. Check supplied paths or route automatic legs yourself."""
    validate_case(case)
    graph = RoadGraph(case)
    stations = index(case["stations"], "station")
    trucks = index(case["trucks"], "truck")
    plans = parse_routes(solution, trucks, stations)
    stock = {sid: station["available"] for sid, station in stations.items()}
    states = {}
    queue = []
    for tid, truck in trucks.items():
        states[tid] = {
            "truck_id": tid, "node": truck["start_node_id"], "load": truck["initial_load"],
            "distance_km": 0.0, "minutes": 0.0, "edge_ids": [], "traversals": [], "visits": [],
            "stop_index": 0, "leg_edge_index": 0, "previous_route": None,
            "reroutes": [], "unserved_stops": [],
        }
        heappush(queue, (0.0, tid))
    events = sorted(case["events"], key=lambda event: event["at_minute"])
    closed = frozenset()
    next_event = 0
    while queue:
        minute, tid = heappop(queue)
        while next_event < len(events) and events[next_event]["at_minute"] <= minute + EPS:
            closed = closed.union(events[next_event]["edge_ids"])
            next_event += 1
        state = states[tid]
        stops = plans.get(tid, [])
        state["minutes"] = minute
        while state["stop_index"] < len(stops):
            stop = stops[state["stop_index"]]
            sid = stop["station_id"]
            target = stations[sid]["node_id"]
            current = state["node"]
            if "edge_ids" in stop:
                edge_list = stop["edge_ids"]
                offset = state["leg_edge_index"]
                remaining = edge_list[offset:]
                if not remaining and current != target:
                    raise ValueError(f"{tid}: path does not reach {sid}")
            else:
                path = graph.path(current, target, closed)
                remaining = path[0] if path is not None else None
                previous = state["previous_route"]
                if previous is not None and closed.intersection(previous):
                    state["reroutes"].append({
                        "at_minute": minute, "node_id": current, "station_id": sid,
                        "closed_edge_ids": sorted(closed.intersection(previous)),
                        "new_edge_ids": list(remaining) if remaining is not None else None,
                    })
            if remaining is None:
                state["unserved_stops"] = [s["station_id"] for s in stops[state["stop_index"]:]]
                break
            if remaining:
                edge = graph.edges.get(remaining[0])
                if edge is None or edge["from"] != current or edge["id"] in closed:
                    raise ValueError(f"{tid}: invalid or closed edge {remaining[0]} at minute {minute:g}")
                arrival = minute + graph.minutes(edge)
                if arrival > case["deadline_minutes"] + EPS:
                    raise ValueError(f"{tid}: deadline exceeded")
                state["edge_ids"].append(edge["id"])
                state["traversals"].append({
                    "edge_id": edge["id"], "depart_minute": minute, "arrive_minute": arrival,
                })
                state["distance_km"] += edge["distance_km"]
                state["node"] = edge["to"]
                state["leg_edge_index"] += 1
                state["previous_route"] = remaining[1:]
                heappush(queue, (arrival, tid))
                break
            pickup, drop = stop.get("pickup", 0), stop.get("drop", 0)
            if drop > state["load"] or pickup > stock[sid] + drop:
                raise ValueError(f"{tid}: insufficient stock or load at {sid}")
            load = state["load"] - drop + pickup
            if load > trucks[tid]["capacity"]:
                raise ValueError(f"{tid}: capacity exceeded")
            stock[sid] += drop - pickup
            state["load"] = load
            state["visits"].append({"station_id": sid, "at_minute": minute,
                                    "pickup": pickup, "drop": drop, "load_after": load,
                                    "edges_traversed": len(state["edge_ids"])})
            state["stop_index"] += 1
            state["leg_edge_index"] = 0
            state["previous_route"] = None

    route_fields = ("truck_id", "edge_ids", "traversals", "visits", "minutes",
                    "distance_km", "load", "reroutes", "unserved_stops")
    routes = [{key: state[key] for key in route_fields} for state in states.values()]
    target = sum(s["target"] for s in stations.values())
    unmet = sum(max(0, s["target"] - stock[sid]) for sid, s in stations.items())
    return {
        "unmet_target": unmet,
        "target_coverage": 1 - unmet / target,
        "makespan_minutes": max(route["minutes"] for route in routes),
        "distance_km": sum(route["distance_km"] for route in routes),
        "vehicle_minutes": sum(route["minutes"] for route in routes),
        "reroute_count": sum(len(route["reroutes"]) for route in routes),
        "complete": unmet == 0 and all(not route["unserved_stops"] and route["load"] == 0 for route in routes),
        "final_stock": stock,
        "routes": routes,
    }


def greedy(case):
    """Assign pickup/delivery pairs to the van that can finish the next delivery first."""
    validate_case(case)
    graph = RoadGraph(case)
    stations = index(case["stations"], "station")
    balance = {sid: s["available"] - s["target"] for sid, s in stations.items()}
    trucks = sorted(case["trucks"], key=lambda truck: truck["id"])
    positions = {truck["id"]: truck["start_node_id"] for truck in trucks}
    times = dict.fromkeys(positions, 0.0)
    stops = {tid: [] for tid in positions}
    for dest, delta in sorted(balance.items(), key=lambda entry: (entry[1], entry[0])):
        if delta >= 0:
            break
        destination = stations[dest]["node_id"]
        while balance[dest] < 0:
            candidates = []
            for source, supply in balance.items():
                if supply <= 0:
                    continue
                origin = stations[source]["node_id"]
                out = graph.path(origin, destination)
                if out is None:
                    continue
                for truck in trucks:
                    tid = truck["id"]
                    approach = graph.path(positions[tid], origin)
                    if approach is None:
                        continue
                    finish = times[tid] + approach[1] + out[1]
                    count = min(supply, -balance[dest], truck["capacity"])
                    candidates.append((finish, (approach[2] + out[2]) / count, tid, source, count))
            if not candidates:
                break
            finish, _, tid, source, count = min(candidates)
            stops[tid].extend([{"station_id": source, "pickup": count}, {"station_id": dest, "drop": count}])
            balance[source] -= count
            balance[dest] += count
            times[tid] = finish
            positions[tid] = destination
    graph.path.cache_clear()
    return {"routes": [{"truck_id": tid, "stops": route} for tid, route in stops.items() if route]}


def read_json(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_suite(args):
    paths = sorted(args.cases.glob("*.json"))
    if not paths:
        raise ValueError(f"No case files in {args.cases}")
    fields = ["case_id", "difficulty", "period", "method", "status", "complete", "unmet_target",
              "target_coverage", "makespan_minutes", "distance_km", "vehicle_minutes",
              "reroute_count", "runtime_ms", "error"]
    failures = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for path in paths:
            case = read_json(path)
            for method in ("no_op", "greedy"):
                row = {"case_id": case["id"], "difficulty": case["difficulty"],
                       "period": case["period"], "method": method}
                started = time.perf_counter()
                try:
                    solution = {"routes": []} if method == "no_op" else greedy(case)
                    row.update(evaluate(case, solution), status="ok")
                    if args.solutions:
                        write_json(args.solutions / f"{case['id']}.{method}.json", solution)
                except (ValueError, KeyError, TypeError) as error:
                    failures += 1
                    row.update(status="error", error=str(error))
                row["runtime_ms"] = (time.perf_counter() - started) * 1000
                writer.writerow(row)
    print(f"{len(paths)} cases, {2 * len(paths)} runs, {failures} errors -> {args.output}")
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run no-op and greedy baselines")
    run.add_argument("--cases", type=Path, default=ROOT / "cases")
    run.add_argument("--output", type=Path, default=ROOT / "results" / "baseline.csv")
    run.add_argument("--solutions", type=Path)
    solve = commands.add_parser("solve", help="Produce a baseline solution")
    solve.add_argument("case", type=Path)
    solve.add_argument("--output", type=Path, required=True)
    check = commands.add_parser("evaluate", help="Replay and check a team's solution")
    check.add_argument("case", type=Path)
    check.add_argument("solution", type=Path)
    check.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "run":
            return run_suite(args)
        case = read_json(args.case)
        if args.command == "solve":
            solution = greedy(case)
            evaluate(case, solution)
            write_json(args.output, solution)
        else:
            result = evaluate(case, read_json(args.solution))
            if args.output:
                write_json(args.output, result)
            print(json.dumps(result, indent=2))
        return 0
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
