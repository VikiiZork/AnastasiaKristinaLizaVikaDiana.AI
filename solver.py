"""Plan scooter rebalancing with batched greedy construction and simulated annealing.

Run: python3 solver.py case.json --output solution.json [--edge-ids]
"""

import argparse
import json
import math
import random
from pathlib import Path
from typing import Optional

from benchmarks_v2.benchmark import evaluate, greedy
from routing import (
    TIME_EPS,
    RoadGraph,
    build_graph,
    load_case,
    online_reroute_sim,
    precompute_station_paths,
)


Stop = tuple[str, int]  # Positive quantities are pickups. Negative quantities are drops.
Route = tuple[Stop, ...]
Plan = tuple[Route, ...]
Cost = tuple[float, float]  # Distance in km, elapsed time in minutes.
DEFAULT_ITERATIONS = 1800


class Planner:
    """Evaluate stop plans against a fixed departure-time road network."""

    def __init__(self, graph: RoadGraph):
        self.trucks = sorted(graph.trucks.values(), key=lambda truck: truck.id)
        self.nodes = {sid: station.node_id for sid, station in graph.stations.items()}
        self.balance = {
            sid: station.available - station.target
            for sid, station in sorted(graph.stations.items())
        }
        self.deadline = graph.deadline_minutes
        self.legs = precompute_station_paths(graph, metric="minutes")

    def route_cost(self, truck_index: int, route: Route) -> Optional[Cost]:
        truck = self.trucks[truck_index]
        node = truck.start_node_id
        load = 0
        km = minutes = 0.0
        for station, change in route:
            load += change
            if not 0 <= load <= truck.capacity:
                return None
            target = self.nodes[station]
            leg = self.legs.get((node, target))
            if leg is None:
                return None
            km += leg.distance_km
            minutes += leg.minutes
            node = target
        if load or minutes > self.deadline + TIME_EPS:
            return None
        return km, minutes

    def pack_batch(
        self, seed: tuple[str, str, int], start: str, capacity: int, budget: float,
        supply: dict[str, int], demand: dict[str, int],
    ) -> tuple[Route, Cost]:
        source, dest, amount = seed
        pickups = [source]
        drops = [dest]
        picked = {source: amount}
        delivered = {dest: amount}
        first_leg = self.legs[start, self.nodes[source]]
        last_leg = self.legs[self.nodes[source], self.nodes[dest]]
        km = first_leg.distance_km + last_leg.distance_km
        minutes = first_leg.minutes + last_leg.minutes
        loaded = amount

        while loaded < capacity:
            last_pickup = self.nodes[pickups[-1]]
            first_drop = self.nodes[drops[0]]
            last_drop = self.nodes[drops[-1]]
            bridge = self.legs[last_pickup, first_drop]
            donors = []
            receivers = []
            for sid, quantity in supply.items():
                remaining = quantity - picked.get(sid, 0)
                if remaining <= 0:
                    continue
                if sid in picked:
                    donors.append((0.0, 0.0, sid, remaining))
                    continue
                node = self.nodes[sid]
                via = self.legs.get((last_pickup, node))
                onward = self.legs.get((node, first_drop))
                if via is not None and onward is not None:
                    donors.append((
                        via.distance_km + onward.distance_km - bridge.distance_km,
                        via.minutes + onward.minutes - bridge.minutes, sid, remaining,
                    ))
            for sid, quantity in demand.items():
                remaining = quantity - delivered.get(sid, 0)
                if remaining <= 0:
                    continue
                leg = self.legs.get((last_drop, self.nodes[sid]))
                if sid in delivered:
                    receivers.append((0.0, 0.0, sid, remaining))
                elif leg is not None:
                    receivers.append((leg.distance_km, leg.minutes, sid, remaining))

            best = None
            for pickup_km, pickup_minutes, donor, stock in donors:
                for drop_km, drop_minutes, receiver, needed in receivers:
                    extra_km = pickup_km + drop_km
                    extra_minutes = pickup_minutes + drop_minutes
                    count = min(capacity - loaded, stock, needed)
                    if minutes + extra_minutes > budget + TIME_EPS:
                        continue
                    rank = (extra_km / count, extra_minutes, donor, receiver, -count)
                    if best is None or rank < best[0]:
                        best = (rank, extra_km, extra_minutes, donor, receiver, count)
            # A large detour can cost more per scooter than starting a fresh batch.
            if best is None or best[0][0] > km / loaded + 1e-8:
                break
            _, extra_km, extra_minutes, donor, receiver, count = best
            if donor not in picked:
                pickups.append(donor)
            if receiver not in delivered:
                drops.append(receiver)
            picked[donor] = picked.get(donor, 0) + count
            delivered[receiver] = delivered.get(receiver, 0) + count
            km += extra_km
            minutes += extra_minutes
            loaded += count

        return (
            tuple((sid, picked[sid]) for sid in pickups)
            + tuple((sid, -delivered[sid]) for sid in drops),
            (km, minutes),
        )

    def batched_greedy(self, elapsed_weight: float) -> Optional[Plan]:
        supply = {sid: count for sid, count in self.balance.items() if count > 0}
        demand = {sid: -count for sid, count in self.balance.items() if count < 0}
        routes: list[list[Stop]] = [[] for _ in self.trucks]
        positions = [truck.start_node_id for truck in self.trucks]
        elapsed = [0.0] * len(self.trucks)
        while demand:
            best = None
            for index, truck in enumerate(self.trucks):
                position = positions[index]
                for source, stock in supply.items():
                    origin = self.nodes[source]
                    approach = self.legs.get((position, origin))
                    if approach is None:
                        continue
                    for dest, needed in demand.items():
                        leg = self.legs.get((origin, self.nodes[dest]))
                        if leg is None:
                            continue
                        added = approach.minutes + leg.minutes
                        finish = elapsed[index] + added
                        if finish > self.deadline + TIME_EPS:
                            continue
                        amount = min(stock, needed, truck.capacity)
                        km = approach.distance_km + leg.distance_km
                        score = (km + 0.03 * added) / math.sqrt(amount)
                        rank = (score + elapsed_weight * elapsed[index], finish, index, source, dest)
                        if best is None or rank < best[0]:
                            best = (rank, index, source, dest, amount)
            if best is None:
                return None
            _, index, source, dest, amount = best
            batch, (_, minutes) = self.pack_batch(
                (source, dest, amount), positions[index], self.trucks[index].capacity,
                self.deadline - elapsed[index], supply, demand,
            )
            routes[index].extend(batch)
            elapsed[index] += minutes
            positions[index] = self.nodes[batch[-1][0]]
            for station, change in batch:
                remaining = supply if change > 0 else demand
                remaining[station] -= abs(change)
                if remaining[station] == 0:
                    del remaining[station]
        return tuple(tuple(route) for route in routes)

    def to_solution(self, plan: Plan) -> dict:
        return {
            "routes": [
                {"truck_id": truck.id, "stops": [
                    {"station_id": sid, "pickup" if change > 0 else "drop": abs(change)}
                    for sid, change in route
                ]}
                for truck, route in zip(self.trucks, plan) if route
            ]
        }


def _empty_boundaries(route: Route) -> list[int]:
    boundaries = [0]
    load = 0
    for index, (_, change) in enumerate(route, 1):
        load += change
        if load == 0:
            boundaries.append(index)
    return boundaries


def _neighbor(routes: list[Route], rng: random.Random) -> dict[int, Route]:
    first = rng.randrange(len(routes))
    route = routes[first]
    move = rng.randrange(5)
    if move < 3:
        if len(route) < 2:
            return {}
        left, right = sorted(rng.sample(range(len(route)), 2))
        if move == 0:  # Swap two stops on one truck.
            updated = list(route)
            updated[left], updated[right] = updated[right], updated[left]
            return {first: tuple(updated)}
        if move == 1:  # Relocate one stop in either direction.
            if rng.randrange(2):
                left, right = right, left
            updated = list(route)
            updated.insert(right, updated.pop(left))
            return {first: tuple(updated)}
        return {first: route[:left] + route[left:right + 1][::-1] + route[right + 1:]}

    second = rng.randrange(len(routes))
    if not route or first == second:
        return {}
    other = routes[second]
    boundaries = _empty_boundaries(route)
    other_boundaries = _empty_boundaries(other)
    start, end = rng.choice(list(zip(boundaries, boundaries[1:])))
    if move == 3 or not other:  # Move a complete batch to another truck.
        index = rng.choice(other_boundaries)
        return {
            first: route[:start] + route[end:],
            second: other[:index] + route[start:end] + other[index:],
        }

    # Exchange two complete batches between trucks.
    left, right = rng.choice(list(zip(other_boundaries, other_boundaries[1:])))
    return {
        first: route[:start] + other[left:right] + route[end:],
        second: other[:left] + route[start:end] + other[right:],
    }


def _score(costs: list[Cost]) -> Cost:
    return round(sum(km for km, _ in costs), 8), round(max(minutes for _, minutes in costs), 8)


def _anneal(
    planner: Planner, plan: Plan, costs: list[Cost], iterations: int, rng: random.Random,
) -> tuple[Cost, Plan]:
    routes = list(plan)
    current_score = best_score = _score(costs)
    best_plan = plan
    temperature = max(0.1, min(2.0, current_score[0] * 0.01))
    cooling = 0.01 ** (1 / max(1, iterations))
    for _ in range(iterations):
        temperature *= cooling
        changes = _neighbor(routes, rng)
        if not changes:
            continue
        new_costs = costs.copy()
        for index, route in changes.items():
            cost = planner.route_cost(index, route)
            if cost is None:
                break
            new_costs[index] = cost
        else:
            score = _score(new_costs)
            if score < best_score:
                best_score = score
                best_plan = tuple(changes.get(i, route) for i, route in enumerate(routes))
            delta = score[0] - current_score[0]
            if delta == 0:
                delta = (score[1] - current_score[1]) * 0.01
            if delta <= 0 or rng.random() < math.exp(-delta / temperature):
                for index, route in changes.items():
                    routes[index] = route
                current_score, costs = score, new_costs
    return best_score, best_plan


def _baseline_plan(case: dict, planner: Planner) -> Plan:
    baseline = {route["truck_id"]: route["stops"] for route in greedy(case)["routes"]}
    return tuple(
        tuple((stop["station_id"], stop.get("pickup", 0) - stop.get("drop", 0))
              for stop in baseline.get(truck.id, []))
        for truck in planner.trucks
    )


def plan_stops(case: dict, *, iterations: int = DEFAULT_ITERATIONS, seed: int = 0) -> dict:
    """Return a stop plan using the road network at departure, before closures are known."""
    if iterations < 0:
        raise ValueError("iterations must be non-negative")
    planning_case = {**case, "events": []}
    planner = Planner(build_graph(planning_case))
    if not any(planner.balance.values()):
        return {"routes": []}

    candidates = []
    for plan in (
        planner.batched_greedy(elapsed_weight=0.025),
        planner.batched_greedy(elapsed_weight=0.12),
        _baseline_plan(planning_case, planner),
    ):
        if plan is None or any(plan == previous for _, previous, _ in candidates):
            continue
        # Every operation stays on a surplus or deficit station. Matching the
        # totals here also ensures every pickup fits the original station stock.
        transferred = dict.fromkeys(planner.balance, 0)
        costs = []
        for index, route in enumerate(plan):
            cost = planner.route_cost(index, route)
            if cost is None:
                break
            costs.append(cost)
            for station, change in route:
                transferred[station] += change
        else:
            if transferred == planner.balance:
                candidates.append((_score(costs), plan, costs))
    if not candidates:
        raise ValueError("The solver could not find a complete plan within the deadline")

    candidates.sort()
    best_score, best, _ = candidates[0]
    rng = random.Random(seed)
    selected = candidates[:2]
    budget, remainder = divmod(iterations, len(selected))
    for index, (_, plan, costs) in enumerate(selected):
        score, improved = _anneal(planner, plan, costs, budget + (index < remainder), rng)
        if score < best_score:
            best, best_score = improved, score
    return planner.to_solution(best)


def solve(
    case: dict, *, include_edge_ids: bool = False,
    iterations: int = DEFAULT_ITERATIONS, seed: int = 0,
) -> dict:
    """Return a complete Solution JSON object or raise ValueError if replay fails."""
    solution = plan_stops(case, iterations=iterations, seed=seed)
    if include_edge_ids:
        replay = online_reroute_sim(case, solution, strict_deadline=True)
        if not replay["ok"]:
            raise ValueError(replay["error"])
        if not replay["metrics"]["complete"]:
            raise ValueError("Online execution did not complete all deliveries")
        solution = replay["executed_solution"]
    if not evaluate(case, solution)["complete"]:
        raise ValueError("Benchmark replay did not complete all deliveries")
    return solution


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="input case JSON")
    parser.add_argument("--output", "-o", type=Path, required=True, help="output Solution JSON")
    parser.add_argument("--edge-ids", action="store_true", help="export paths from online replay")
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS, help="annealing budget")
    parser.add_argument("--seed", type=int, default=0, help="random seed for reproducibility")
    args = parser.parse_args()
    try:
        solution = solve(
            load_case(args.case), include_edge_ids=args.edge_ids,
            iterations=args.iterations, seed=args.seed,
        )
        args.output.write_text(json.dumps(solution, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
