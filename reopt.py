from __future__ import annotations

import itertools
import json
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from routing import (
    TIME_EPS,
    PathResult,
    RoadGraph,
    _reroute_active_leg,
    online_reroute_sim,
    shortest_path,
)


def _strip_edge_ids(stop: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in stop.items() if k != "edge_ids"}


def _evaluate_stop_sequence(
    graph: RoadGraph,
    start_node: str,
    start_load: int,
    capacity: int,
    seq: Tuple[Dict[str, Any], ...] | List[Dict[str, Any]],
    base_stock: Dict[str, int],
    closed: Set[str],
    metric: str,
    current_minute: float,
) -> Optional[Tuple[Tuple[float, float], PathResult]]:
    """
    Simulate a candidate sequence of stops for a single truck under current closures.
    Returns ((total_minutes, total_distance_km), first_leg_path) if feasible, else None.
    """
    cur_node = start_node
    cur_load = start_load
    local_stock: Dict[str, int] = {}
    total_mins = 0.0
    total_km = 0.0
    first_leg: Optional[PathResult] = None

    for idx, stop in enumerate(seq):
        sid = stop["station_id"]
        pickup = int(stop.get("pickup", 0))
        drop = int(stop.get("drop", 0))

        if drop > cur_load:
            return None

        avail = local_stock.get(sid, base_stock[sid])
        if pickup > avail + drop:
            return None

        new_load = cur_load - drop + pickup
        if new_load < 0 or new_load > capacity:
            return None

        target_node = graph.stations[sid].node_id
        leg = shortest_path(
            graph, cur_node, target_node, period=graph.period, closed_edges=closed, metric=metric
        )
        if leg is None:
            return None

        if idx == 0:
            first_leg = leg

        local_stock[sid] = avail + drop - pickup
        cur_load = new_load
        total_mins += leg.minutes
        total_km += leg.distance_km
        cur_node = target_node

    if current_minute + total_mins > graph.deadline_minutes + TIME_EPS:
        return None

    assert first_leg is not None
    return (total_mins, total_km), first_leg


def _append_reroute_entry(
    st: Dict[str, Any],
    fleet_state: Dict[str, Any],
    at_minute: float,
    old_remaining: List[str],
    new_edges: Optional[List[str]],
    blocked: List[str],
    reordered: bool,
) -> None:
    sid = st["stops"][st["stop_index"]]["station_id"]
    entry = {
        "at_minute": at_minute,
        "truck_id": st["truck_id"],
        "node_id": st["node"],
        "station_id": sid,
        "closed_edge_ids": sorted(set(blocked)),
        "old_remaining_edges": list(old_remaining),
        "new_edge_ids": list(new_edges) if new_edges is not None else None,
        "reordered": reordered,
    }
    st["reroutes"].append(entry)
    fleet_state["reroute_log"].append(entry)


def _fallback_local_reroute(
    graph: RoadGraph,
    st: Dict[str, Any],
    fleet_state: Dict[str, Any],
    closed: Set[str],
    at_minute: float,
    metric: str,
) -> None:
    before = len(st["reroutes"])
    _reroute_active_leg(graph, st, closed, at_minute=at_minute, metric=metric)
    if len(st["reroutes"]) > before:
        for entry in st["reroutes"][before:]:
            entry.setdefault("reordered", False)
            fleet_state["reroute_log"].append(entry)


def make_reorder_fn(
    max_stops: int = 6,
    metric: str = "minutes",
) -> Callable[[RoadGraph, Dict[str, Any]], None]:
    """
    Build a reoptimize_stops_fn callback for OnlineRoutingEngine / online_reroute_sim.

    When a road closure affects a truck's active leg:
    - If the truck is currently in transit on an edge, its immediate target stop remains fixed;
      remaining stops after it (up to max_stops) are evaluated by exact permutation search.
    - If the truck is at a node ready to depart, all remaining stops (up to max_stops) are
      permuted to minimize travel cost under currently known closures while respecting capacity,
      non-negative load, and current station stock.
    - Falls back to local A* leg re-routing if > max_stops remain or no better feasible order exists.
    """
    if max_stops < 2:
        raise ValueError("max_stops must be >= 2")

    def reoptimize_stops(graph: RoadGraph, fleet_state: Dict[str, Any]) -> None:
        closed: Set[str] = fleet_state["closed_edges"]
        stock: Dict[str, int] = fleet_state["stock"]
        at_minute: float = float(fleet_state["current_minute"])

        for tid in sorted(fleet_state["trucks"]):
            st = fleet_state["trucks"][tid]
            if st["unserved_stops"]:
                continue

            stop_idx: int = st["stop_index"]
            stops: List[Dict[str, Any]] = st["stops"]
            if stop_idx >= len(stops):
                continue

            remaining: Optional[List[str]] = st["leg_remaining"]
            if remaining is None:
                continue

            blocked = [eid for eid in remaining if eid in closed]
            if not blocked:
                continue

            in_transit = st.get("in_transit_edge") is not None
            capacity = graph.trucks[tid].capacity

            if in_transit:
                # Keep immediate target stop fixed while truck is mid-edge toward st["node"]
                immediate_stop = stops[stop_idx]
                imm_sid = immediate_stop["station_id"]
                imm_node = graph.stations[imm_sid].node_id
                imm_path = shortest_path(
                    graph, st["node"], imm_node, period=graph.period, closed_edges=closed, metric=metric
                )
                if imm_path is None:
                    _append_reroute_entry(
                        st, fleet_state, at_minute, remaining, None, blocked, reordered=False
                    )
                    st["unserved_stops"] = [s["station_id"] for s in stops[stop_idx:]]
                    continue

                tail_start = stop_idx + 1
                tail = stops[tail_start:]
                if len(tail) < 2 or len(tail) > max_stops:
                    _fallback_local_reroute(graph, st, fleet_state, closed, at_minute, metric)
                    continue

                imm_drop = int(immediate_stop.get("drop", 0))
                imm_pickup = int(immediate_stop.get("pickup", 0))
                if imm_drop > st["load"] or imm_pickup > stock[imm_sid] + imm_drop:
                    _fallback_local_reroute(graph, st, fleet_state, closed, at_minute, metric)
                    continue
                load_after_imm = st["load"] - imm_drop + imm_pickup
                if load_after_imm < 0 or load_after_imm > capacity:
                    _fallback_local_reroute(graph, st, fleet_state, closed, at_minute, metric)
                    continue

                adj_stock = dict(stock)
                adj_stock[imm_sid] = adj_stock[imm_sid] + imm_drop - imm_pickup
                eval_node = imm_node
                eval_load = load_after_imm
                eval_minute = at_minute + imm_path.minutes
                first_leg_override: Optional[PathResult] = imm_path
            else:
                tail_start = stop_idx
                tail = stops[tail_start:]
                if len(tail) < 2 or len(tail) > max_stops:
                    _fallback_local_reroute(graph, st, fleet_state, closed, at_minute, metric)
                    continue
                eval_node = st["node"]
                eval_load = st["load"]
                adj_stock = stock
                eval_minute = at_minute
                first_leg_override = None

            baseline_res = _evaluate_stop_sequence(
                graph, eval_node, eval_load, capacity, tail, adj_stock, closed, metric, eval_minute
            )
            best_cost: Optional[Tuple[float, float]] = baseline_res[0] if baseline_res else None
            best_order: Optional[Tuple[Dict[str, Any], ...]] = None
            best_first_leg: Optional[PathResult] = None

            for perm in itertools.permutations(tail):
                if list(perm) == tail:
                    continue
                cand = _evaluate_stop_sequence(
                    graph, eval_node, eval_load, capacity, perm, adj_stock, closed, metric, eval_minute
                )
                if cand is None:
                    continue
                cand_cost, cand_first_leg = cand
                if best_cost is None or cand_cost < best_cost:
                    best_cost = cand_cost
                    best_order = perm
                    best_first_leg = cand_first_leg

            if best_order is not None:
                st["stops"] = stops[:tail_start] + [_strip_edge_ids(s) for s in best_order]
                new_leg = (
                    list(first_leg_override.edge_ids)
                    if first_leg_override is not None
                    else list(best_first_leg.edge_ids)  # type: ignore[union-attr]
                )
                old_remaining = list(remaining)
                st["leg_remaining"] = new_leg
                _append_reroute_entry(
                    st, fleet_state, at_minute, old_remaining, new_leg, blocked, reordered=True
                )
            else:
                _fallback_local_reroute(graph, st, fleet_state, closed, at_minute, metric)

    return reoptimize_stops


def _run_self_test() -> None:
    def biedge(edges: List[Dict[str, Any]], a: str, b: str, km: float, mins: float) -> None:
        tm = {"morning": mins, "daytime": mins, "evening": mins, "night": mins}
        edges.append({"id": f"{a}_{b}", "from": a, "to": b, "distance_km": km, "travel_minutes": dict(tm)})
        edges.append({"id": f"{b}_{a}", "from": b, "to": a, "distance_km": km, "travel_minutes": dict(tm)})

    edges: List[Dict[str, Any]] = []
    biedge(edges, "S", "A", 2.0, 2.0)
    biedge(edges, "A", "B", 1.0, 1.0)
    biedge(edges, "A", "X", 5.0, 5.0)
    biedge(edges, "X", "B", 5.0, 5.0)
    biedge(edges, "A", "C", 1.0, 1.0)
    biedge(edges, "C", "B", 1.0, 1.0)
    biedge(edges, "B", "D", 1.0, 1.0)
    biedge(edges, "C", "D", 4.0, 4.0)

    case = {
        "version": 2,
        "id": "demo_reopt",
        "period": "morning",
        "day_type": "weekday",
        "distance_model": "weighted_graph",
        "deadline_minutes": 180,
        "nodes": [
            {"id": "S", "x_km": 0.0, "y_km": 0.0},
            {"id": "A", "x_km": 2.0, "y_km": 0.0},
            {"id": "B", "x_km": 3.0, "y_km": 0.0},
            {"id": "X", "x_km": 2.5, "y_km": 5.0},
            {"id": "C", "x_km": 2.5, "y_km": -1.0},
            {"id": "D", "x_km": 4.0, "y_km": 0.0},
        ],
        "edges": edges,
        "stations": [
            {"id": "sA", "node_id": "A", "available": 2, "target": 0},
            {"id": "sB", "node_id": "B", "available": 3, "target": 0},
            {"id": "sC", "node_id": "C", "available": 5, "target": 0},
            {"id": "sD", "node_id": "D", "available": 140, "target": 150},
        ],
        "trucks": [
            {"id": "v0", "start_node_id": "S", "capacity": 10, "initial_load": 0},
            {"id": "v1", "start_node_id": "S", "capacity": 10, "initial_load": 0},
        ],
        "events": [{"at_minute": 2.0, "edge_ids": ["A_B", "B_A"]}],
    }

    sol = {
        "routes": [
            {
                "truck_id": "v0",
                "stops": [
                    {"station_id": "sA", "pickup": 2},
                    {"station_id": "sB", "pickup": 3},
                    {"station_id": "sC", "pickup": 5},
                    {"station_id": "sD", "drop": 10},
                ],
            }
        ]
    }

    res_local = online_reroute_sim(case, sol)
    res_reopt = online_reroute_sim(case, sol, reoptimize_stops_fn=make_reorder_fn())

    assert res_local["ok"] and res_local["metrics"]["complete"]
    assert res_reopt["ok"] and res_reopt["metrics"]["complete"]
    assert res_reopt["metrics"]["makespan_minutes"] < res_local["metrics"]["makespan_minutes"]
    assert res_reopt["metrics"]["distance_km"] < res_local["metrics"]["distance_km"]
    assert res_reopt["reroutes"][0]["reordered"] is True

    print("[OK] reopt.py self-test passed:")
    print(
        json.dumps(
            {
                "local": res_local["metrics"],
                "reordered": res_reopt["metrics"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    _run_self_test()