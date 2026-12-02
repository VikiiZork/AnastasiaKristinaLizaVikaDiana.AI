from __future__ import annotations

import heapq
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

PERIODS = ("morning", "daytime", "evening", "night")
EPS = 1e-12
TIME_EPS = 1e-9


@dataclass(frozen=True)
class Node:
    id: str
    x_km: float
    y_km: float
    has_coords: bool = True


@dataclass(frozen=True)
class Edge:
    id: str
    from_node: str
    to_node: str
    distance_km: float
    travel_minutes: Dict[str, float]


@dataclass(frozen=True)
class Station:
    id: str
    node_id: str
    available: int
    target: int
    kind: str = "station"


@dataclass(frozen=True)
class Truck:
    id: str
    start_node_id: str
    capacity: int
    initial_load: int = 0


@dataclass(frozen=True)
class ClosureEvent:
    at_minute: float
    edge_ids: Tuple[str, ...]


@dataclass
class RoadGraph:
    case_id: str
    period: str
    deadline_minutes: float
    nodes: Dict[str, Node]
    edges: Dict[str, Edge]
    out_edges: Dict[str, List[Edge]]
    stations: Dict[str, Station]
    station_by_node: Dict[str, Station]
    trucks: Dict[str, Truck]
    events: List[ClosureEvent]
    min_min_per_euclid: Dict[str, float] = field(default_factory=dict)
    min_km_per_euclid: float = 0.0
    _path_cache: Dict[Tuple[str, str, str, frozenset, str], Optional["PathResult"]] = field(
        default_factory=dict, repr=False
    )

    def clear_cache(self) -> None:
        self._path_cache.clear()


@dataclass(frozen=True)
class PathResult:
    edge_ids: List[str]
    minutes: float
    distance_km: float


def _euclid_km(a: Node, b: Node) -> float:
    if not (a.has_coords and b.has_coords):
        return 0.0
    return math.hypot(a.x_km - b.x_km, a.y_km - b.y_km)


def load_case(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_graph(case: Dict[str, Any]) -> RoadGraph:
    nodes: Dict[str, Node] = {}
    for n in case.get("nodes", []):
        has_coords = ("x_km" in n and "y_km" in n and n["x_km"] is not None and n["y_km"] is not None)
        nodes[n["id"]] = Node(
            id=n["id"],
            x_km=float(n["x_km"]) if has_coords else 0.0,
            y_km=float(n["y_km"]) if has_coords else 0.0,
            has_coords=has_coords,
        )

    edges: Dict[str, Edge] = {}
    out_edges: Dict[str, List[Edge]] = {nid: [] for nid in nodes}
    min_min_ratios: Dict[str, Optional[float]] = {p: None for p in PERIODS}
    min_km_ratio: Optional[float] = None

    for e in case.get("edges", []):
        tm = {p: float(e["travel_minutes"][p]) for p in e.get("travel_minutes", {})}
        edge = Edge(
            id=e["id"],
            from_node=e["from"],
            to_node=e["to"],
            distance_km=float(e["distance_km"]),
            travel_minutes=tm,
        )
        edges[edge.id] = edge
        out_edges.setdefault(edge.from_node, []).append(edge)

        u = nodes.get(edge.from_node)
        v = nodes.get(edge.to_node)
        if u and v:
            euclid = _euclid_km(u, v)
            if euclid > 1e-9:
                km_r = edge.distance_km / euclid
                if min_km_ratio is None or km_r < min_km_ratio:
                    min_km_ratio = km_r
                for p, mins in tm.items():
                    t_r = mins / euclid
                    cur = min_min_ratios.get(p)
                    if cur is None or t_r < cur:
                        min_min_ratios[p] = t_r

    stations: Dict[str, Station] = {}
    station_by_node: Dict[str, Station] = {}
    for s in case.get("stations", []):
        st = Station(
            id=s["id"],
            node_id=s["node_id"],
            available=int(s["available"]),
            target=int(s["target"]),
            kind=str(s.get("kind", "station")),
        )
        stations[st.id] = st
        station_by_node[st.node_id] = st

    trucks: Dict[str, Truck] = {}
    for t in case.get("trucks", []):
        tr = Truck(
            id=t["id"],
            start_node_id=t["start_node_id"],
            capacity=int(t["capacity"]),
            initial_load=int(t.get("initial_load", 0)),
        )
        trucks[tr.id] = tr

    events = sorted(
        [
            ClosureEvent(at_minute=float(ev["at_minute"]), edge_ids=tuple(ev.get("edge_ids", [])))
            for ev in case.get("events", [])
        ],
        key=lambda x: x.at_minute,
    )

    return RoadGraph(
        case_id=str(case.get("id", "unknown")),
        period=str(case.get("period", "morning")),
        deadline_minutes=float(case.get("deadline_minutes", 0.0)),
        nodes=nodes,
        edges=edges,
        out_edges=out_edges,
        stations=stations,
        station_by_node=station_by_node,
        trucks=trucks,
        events=events,
        min_min_per_euclid={p: (r if r is not None else 0.0) for p, r in min_min_ratios.items()},
        min_km_per_euclid=(min_km_ratio if min_km_ratio is not None else 0.0),
    )


def _is_better_cost(a: Tuple[float, float], b: Tuple[float, float]) -> bool:
    if a[0] < b[0] - EPS:
        return True
    if abs(a[0] - b[0]) <= EPS and a[1] < b[1] - EPS:
        return True
    return False


def shortest_path(
    graph: RoadGraph,
    start_node: str,
    goal_node: str,
    period: Optional[str] = None,
    closed_edges: Optional[Iterable[str]] = None,
    metric: str = "minutes",
    use_heuristic: bool = True,
    use_cache: bool = True,
) -> Optional[PathResult]:
    """
    Find optimal path using A* (falls back to Dijkstra/UCS when use_heuristic=False).
    metric="minutes": minimize travel_minutes[period], tie-break on distance_km.
    metric="distance_km": minimize distance_km, tie-break on travel_minutes[period].
    Returns PathResult(edge_ids=[], minutes=0.0, distance_km=0.0) if start_node == goal_node.
    Returns None if goal_node is unreachable.
    """
    if period is None:
        period = graph.period
    if start_node not in graph.nodes or goal_node not in graph.nodes:
        return None
    if start_node == goal_node:
        return PathResult(edge_ids=[], minutes=0.0, distance_km=0.0)
    if metric not in ("minutes", "distance_km"):
        raise ValueError(f"Unsupported metric: {metric}")

    closed_set = frozenset(closed_edges) if closed_edges else frozenset()
    cache_key = (start_node, goal_node, period, closed_set, metric)
    if use_cache and cache_key in graph._path_cache:
        return graph._path_cache[cache_key]

    goal = graph.nodes[goal_node]
    if not use_heuristic:
        h_scale = 0.0
    elif metric == "minutes":
        h_scale = graph.min_min_per_euclid.get(period, 0.0)
    else:
        h_scale = graph.min_km_per_euclid

    def heuristic(nid: str) -> float:
        if h_scale <= 0.0:
            return 0.0
        return _euclid_km(graph.nodes[nid], goal) * h_scale

    # Heap tuple: (f_primary, g_secondary, tie_id, node_id, g_primary, g_mins, g_km, path_link)
    counter = 0
    heap: List[Tuple[float, float, int, str, float, float, float, Optional[Tuple[str, Any]]]] = [
        (heuristic(start_node), 0.0, counter, start_node, 0.0, 0.0, 0.0, None)
    ]
    best_g: Dict[str, Tuple[float, float]] = {start_node: (0.0, 0.0)}
    best_goal_cost: Optional[Tuple[float, float]] = None
    best_goal_result: Optional[PathResult] = None

    while heap:
        f_p, g_s, _, u, g_p, g_mins, g_km, link = heapq.heappop(heap)
        if best_goal_cost is not None and f_p > best_goal_cost[0] + EPS:
            break

        cur_best = best_g.get(u)
        if cur_best is not None and _is_better_cost(cur_best, (g_p, g_s)):
            continue

        if u == goal_node:
            if best_goal_cost is None or _is_better_cost((g_p, g_s), best_goal_cost):
                edges_rev: List[str] = []
                cur = link
                while cur is not None:
                    edges_rev.append(cur[0])
                    cur = cur[1]
                edges_rev.reverse()
                best_goal_cost = (g_p, g_s)
                best_goal_result = PathResult(edge_ids=edges_rev, minutes=g_mins, distance_km=g_km)
            continue

        for edge in graph.out_edges.get(u, ()):
            if edge.id in closed_set:
                continue
            em = edge.travel_minutes.get(period)
            if em is None:
                continue
            ek = edge.distance_km
            nm = g_mins + em
            nk = g_km + ek
            np = nm if metric == "minutes" else nk
            ns = nk if metric == "minutes" else nm

            prev_v = best_g.get(edge.to_node)
            if prev_v is None or _is_better_cost((np, ns), prev_v):
                best_g[edge.to_node] = (np, ns)
                counter += 1
                nf = np + heuristic(edge.to_node)
                heapq.heappush(
                    heap,
                    (nf, ns, counter, edge.to_node, np, nm, nk, (edge.id, link)),
                )

    if use_cache:
        graph._path_cache[cache_key] = best_goal_result
    return best_goal_result


def precompute_station_paths(
    graph: RoadGraph,
    period: Optional[str] = None,
    closed_edges: Optional[Iterable[str]] = None,
    metric: str = "minutes",
) -> Dict[Tuple[str, str], PathResult]:
    """
    Precompute shortest paths between all truck start nodes and station nodes.
    Designed to speed up local search / optimization in solver.py.
    """
    if period is None:
        period = graph.period
    relevant_nodes = sorted(
        {st.node_id for st in graph.stations.values()}
        | {tr.start_node_id for tr in graph.trucks.values()}
    )
    matrix: Dict[Tuple[str, str], PathResult] = {}
    for u in relevant_nodes:
        for v in relevant_nodes:
            res = shortest_path(
                graph, u, v, period=period, closed_edges=closed_edges, metric=metric, use_cache=True
            )
            if res is not None:
                matrix[(u, v)] = res
    return matrix


def attach_edge_ids(
    graph: RoadGraph,
    solution: Dict[str, Any],
    closed_edges: Optional[Iterable[str]] = None,
    metric: str = "minutes",
) -> Dict[str, Any]:
    """
    Populate explicit edge_ids for each leg in a solution dict.
    Useful when a solver first optimizes only the stop sequence.
    """
    out_routes: List[Dict[str, Any]] = []
    for route in solution.get("routes", []):
        tid = route["truck_id"]
        if tid not in graph.trucks:
            raise ValueError(f"Unknown truck: {tid}")
        cur_node = graph.trucks[tid].start_node_id
        new_stops: List[Dict[str, Any]] = []
        for stop in route.get("stops", []):
            sid = stop["station_id"]
            if sid not in graph.stations:
                raise ValueError(f"Unknown station: {sid}")
            target_node = graph.stations[sid].node_id
            path = shortest_path(
                graph,
                cur_node,
                target_node,
                period=graph.period,
                closed_edges=closed_edges,
                metric=metric,
            )
            if path is None:
                raise ValueError(f"{tid}: no path from {cur_node} to {target_node} ({sid})")
            new_stop: Dict[str, Any] = {"station_id": sid}
            if int(stop.get("pickup", 0)) > 0:
                new_stop["pickup"] = int(stop["pickup"])
            if int(stop.get("drop", 0)) > 0:
                new_stop["drop"] = int(stop["drop"])
            new_stop["edge_ids"] = list(path.edge_ids)
            new_stops.append(new_stop)
            cur_node = target_node
        out_routes.append({"truck_id": tid, "stops": new_stops})
    return {"routes": out_routes}


def online_reroute_sim(
    case: Dict[str, Any] | RoadGraph,
    solution: Dict[str, Any],
    metric: str = "minutes",
    strict_deadline: bool = False,
) -> Dict[str, Any]:
    """
    Online simulation with dynamic re-routing (no lookahead on future events).
    1. Closure events from case.events become visible only when sim_time >= at_minute.
    2. Whenever a planned leg's remaining edge_ids intersect currently closed edges
       (or when edge_ids were omitted), A* recomputes the path from the current node
       using only currently known closures.
    3. Returns metrics, executed_solution (with actual traversed edge_ids),
       reroute logs, and per-truck execution traces.
    """
    graph = case if isinstance(case, RoadGraph) else build_graph(case)
    period = graph.period

    plans: Dict[str, List[Dict[str, Any]]] = {}
    for route in solution.get("routes", []):
        tid = route["truck_id"]
        if tid not in graph.trucks:
            raise ValueError(f"Unknown truck: {tid}")
        if tid in plans:
            raise ValueError(f"Repeated truck: {tid}")
        plans[tid] = route.get("stops", [])

    stock: Dict[str, int] = {sid: st.available for sid, st in graph.stations.items()}
    states: Dict[str, Dict[str, Any]] = {}
    heap: List[Tuple[float, str]] = []

    for tid, tr in graph.trucks.items():
        states[tid] = {
            "truck_id": tid,
            "node": tr.start_node_id,
            "load": tr.initial_load,
            "distance_km": 0.0,
            "minutes": 0.0,
            "edge_ids": [],
            "traversals": [],
            "visits": [],
            "stop_index": 0,
            "leg_remaining": None,   # remaining planned edge_ids for current stop
            "leg_traversed": [],     # actual traversed edge_ids for current stop
            "executed_stops": [],
            "reroutes": [],
            "unserved_stops": [],
        }
        heapq.heappush(heap, (0.0, tid))

    closed: Set[str] = set()
    next_event = 0
    events = graph.events

    try:
        while heap:
            minute, tid = heapq.heappop(heap)
            while next_event < len(events) and events[next_event].at_minute <= minute + TIME_EPS:
                closed.update(events[next_event].edge_ids)
                next_event += 1

            st = states[tid]
            stops = plans.get(tid, [])
            st["minutes"] = minute

            while st["stop_index"] < len(stops):
                stop = stops[st["stop_index"]]
                sid = stop["station_id"]
                if sid not in graph.stations:
                    raise ValueError(f"Unknown station: {sid}")
                target_node = graph.stations[sid].node_id
                cur_node = st["node"]

                # Initialize planned edges upon starting a leg to the next stop
                if st["leg_remaining"] is None:
                    if "edge_ids" in stop and stop["edge_ids"] is not None:
                        st["leg_remaining"] = list(stop["edge_ids"])
                        if len(st["leg_remaining"]) == 0 and cur_node != target_node:
                            raise ValueError(f"{tid}: empty edge_ids does not reach {sid}")
                    else:
                        init_p = shortest_path(graph, cur_node, target_node, period, closed, metric=metric)
                        if init_p is None:
                            st["unserved_stops"] = [s["station_id"] for s in stops[st["stop_index"]:]]
                            break
                        st["leg_remaining"] = list(init_p.edge_ids)

                remaining: List[str] = st["leg_remaining"]

                # Trigger online re-routing if any edge on the remaining leg is now closed
                blocked_on_leg = [eid for eid in remaining if eid in closed]
                if blocked_on_leg:
                    new_p = shortest_path(graph, cur_node, target_node, period, closed, metric=metric)
                    st["reroutes"].append(
                        {
                            "at_minute": minute,
                            "truck_id": tid,
                            "node_id": cur_node,
                            "station_id": sid,
                            "closed_edge_ids": sorted(set(blocked_on_leg)),
                            "old_remaining_edges": list(remaining),
                            "new_edge_ids": list(new_p.edge_ids) if new_p else None,
                        }
                    )
                    if new_p is None:
                        st["unserved_stops"] = [s["station_id"] for s in stops[st["stop_index"]:]]
                        break
                    remaining = list(new_p.edge_ids)
                    st["leg_remaining"] = remaining

                # Traverse the next single edge
                if remaining:
                    next_eid = remaining[0]
                    edge = graph.edges.get(next_eid)
                    if edge is None or edge.from_node != cur_node or next_eid in closed:
                        raise ValueError(f"{tid}: invalid edge {next_eid} from {cur_node} at {minute:.2f}m")
                    arrival = minute + edge.travel_minutes[period]
                    if arrival > graph.deadline_minutes + TIME_EPS:
                        msg = f"{tid}: deadline exceeded ({arrival:.2f} > {graph.deadline_minutes})"
                        if strict_deadline:
                            raise ValueError(msg)
                        st["unserved_stops"] = [s["station_id"] for s in stops[st["stop_index"]:]]
                        break

                    st["edge_ids"].append(edge.id)
                    st["leg_traversed"].append(edge.id)
                    st["traversals"].append(
                        {"edge_id": edge.id, "depart_minute": minute, "arrive_minute": arrival}
                    )
                    st["distance_km"] += edge.distance_km
                    st["node"] = edge.to_node
                    st["leg_remaining"] = remaining[1:]
                    heapq.heappush(heap, (arrival, tid))
                    break

                # Arrived at target station: verify node and apply drop -> pickup
                if cur_node != target_node:
                    raise ValueError(f"{tid}: path ended at {cur_node}, expected {target_node} ({sid})")

                pickup = int(stop.get("pickup", 0))
                drop = int(stop.get("drop", 0))
                if pickup < 0 or drop < 0:
                    raise ValueError(f"{tid}: negative pickup/drop at {sid}")
                if drop > st["load"] or pickup > stock[sid] + drop:
                    raise ValueError(f"{tid}: insufficient stock or load at {sid}")
                new_load = st["load"] - drop + pickup
                if new_load > graph.trucks[tid].capacity:
                    raise ValueError(f"{tid}: capacity exceeded at {sid}")

                stock[sid] += drop - pickup
                st["load"] = new_load
                st["visits"].append(
                    {
                        "station_id": sid,
                        "at_minute": minute,
                        "pickup": pickup,
                        "drop": drop,
                        "load_after": new_load,
                    }
                )
                exec_stop: Dict[str, Any] = {"station_id": sid}
                if pickup > 0:
                    exec_stop["pickup"] = pickup
                if drop > 0:
                    exec_stop["drop"] = drop
                exec_stop["edge_ids"] = list(st["leg_traversed"])
                st["executed_stops"].append(exec_stop)

                st["stop_index"] += 1
                st["leg_remaining"] = None
                st["leg_traversed"] = []

    except ValueError as err:
        return {"ok": False, "error": str(err)}

    total_target = sum(s.target for s in graph.stations.values())
    unmet = sum(max(0, s.target - stock[s.id]) for s in graph.stations.values())
    route_list = list(states.values())
    makespan = max((r["minutes"] for r in route_list), default=0.0)
    total_distance = sum(r["distance_km"] for r in route_list)
    vehicle_minutes = sum(r["minutes"] for r in route_list)
    all_reroutes = [rr for r in route_list for rr in r["reroutes"]]
    complete = (
        unmet == 0
        and all(len(r["unserved_stops"]) == 0 and r["load"] == 0 for r in route_list)
        and makespan <= graph.deadline_minutes + TIME_EPS
    )

    executed_solution = {
        "routes": [
            {"truck_id": tid, "stops": states[tid]["executed_stops"]}
            for tid in sorted(states)
            if states[tid]["executed_stops"]
        ]
    }

    return {
        "ok": True,
        "metrics": {
            "unmet_target": unmet,
            "target_coverage": (1.0 - unmet / total_target) if total_target else 1.0,
            "makespan_minutes": round(makespan, 6),
            "distance_km": round(total_distance, 6),
            "vehicle_minutes": round(vehicle_minutes, 6),
            "reroute_count": len(all_reroutes),
            "complete": complete,
        },
        "executed_solution": executed_solution,
        "reroutes": all_reroutes,
        "per_truck": {
            tid: {
                "distance_km": round(st["distance_km"], 6),
                "minutes": round(st["minutes"], 6),
                "final_load": st["load"],
                "reroutes": st["reroutes"],
                "unserved_stops": st["unserved_stops"],
                "visits": st["visits"],
            }
            for tid, st in states.items()
        },
    }


# ---------------------------------------------------------------------------
# Built-in self-tests
# ---------------------------------------------------------------------------

def _make_demo_case() -> Dict[str, Any]:
    def biedge(edges: List[Dict[str, Any]], a: str, b: str, km: float, mins: float) -> None:
        tm = {"morning": mins, "daytime": mins, "evening": mins, "night": mins}
        edges.append({"id": f"{a}_{b}", "from": a, "to": b, "distance_km": km, "travel_minutes": dict(tm)})
        edges.append({"id": f"{b}_{a}", "from": b, "to": a, "distance_km": km, "travel_minutes": dict(tm)})

    edges: List[Dict[str, Any]] = []
    biedge(edges, "A", "X", 1.0, 2.0)
    biedge(edges, "X", "D", 1.0, 2.0)
    biedge(edges, "X", "C", 1.2, 3.0)
    biedge(edges, "C", "D", 1.2, 3.0)
    biedge(edges, "B", "D", 1.5, 3.0)

    return {
        "version": 2,
        "id": "demo_closure_detour",
        "period": "morning",
        "deadline_minutes": 180,
        "nodes": [
            {"id": "A", "x_km": 0.0, "y_km": 0.0},
            {"id": "X", "x_km": 1.2, "y_km": 0.0},
            {"id": "D", "x_km": 2.4, "y_km": 0.0},
            {"id": "C", "x_km": 1.8, "y_km": 1.4},
            {"id": "B", "x_km": 0.0, "y_km": 1.4},
        ],
        "edges": edges,
        "stations": [
            {"id": "a", "node_id": "A", "available": 6, "target": 0},
            {"id": "b", "node_id": "B", "available": 6, "target": 0},
            {"id": "d", "node_id": "D", "available": 138, "target": 150},
        ],
        "trucks": [
            {"id": "v0", "start_node_id": "A", "capacity": 10, "initial_load": 0},
            {"id": "v1", "start_node_id": "B", "capacity": 10, "initial_load": 0},
        ],
        "events": [{"at_minute": 1, "edge_ids": ["X_D", "D_X"]}],
    }


def _run_self_tests() -> None:
    case = _make_demo_case()
    g = build_graph(case)

    # 1. Verify A* matches Dijkstra (use_heuristic=False) on all node pairs and metrics
    for u in g.nodes:
        for v in g.nodes:
            for metric in ("minutes", "distance_km"):
                p_astar = shortest_path(g, u, v, metric=metric, use_heuristic=True, use_cache=False)
                p_dijk = shortest_path(g, u, v, metric=metric, use_heuristic=False, use_cache=False)
                assert (p_astar is None) == (p_dijk is None)
                if p_astar and p_dijk:
                    assert abs(p_astar.minutes - p_dijk.minutes) <= 1e-9
                    assert abs(p_astar.distance_km - p_dijk.distance_km) <= 1e-9

    # 2. Build initial plan without lookahead -> attach_edge_ids -> run online_reroute_sim
    naive_plan = {
        "routes": [
            {"truck_id": "v0", "stops": [{"station_id": "a", "pickup": 6}, {"station_id": "d", "drop": 6}]},
            {"truck_id": "v1", "stops": [{"station_id": "b", "pickup": 6}, {"station_id": "d", "drop": 6}]},
        ]
    }
    plan_with_edges = attach_edge_ids(g, naive_plan)
    assert plan_with_edges["routes"][0]["stops"][0]["edge_ids"] == []
    assert plan_with_edges["routes"][0]["stops"][1]["edge_ids"] == ["A_X", "X_D"]

    res = online_reroute_sim(g, plan_with_edges)
    assert res["ok"] is True
    m = res["metrics"]
    assert m["complete"] is True
    assert abs(m["makespan_minutes"] - 8.0) <= 1e-6
    assert abs(m["distance_km"] - 4.9) <= 1e-6
    assert m["reroute_count"] == 1
    assert res["executed_solution"]["routes"][0]["stops"][1]["edge_ids"] == ["A_X", "X_C", "C_D"]

    print("[OK] Self-tests passed:")
    print(json.dumps(m, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        _run_self_tests()
    else:
        case_path = Path(sys.argv[1])
        case_data = load_case(case_path)
        graph = build_graph(case_data)
        mat = precompute_station_paths(graph)
        print(
            f"Loaded '{graph.case_id}': {len(graph.nodes)} nodes, {len(graph.edges)} edges, "
            f"{len(graph.stations)} stations, {len(graph.trucks)} trucks, "
            f"{len(graph.events)} closure events, {len(mat)} precomputed station pairs."
        )
        checked = 0
        for (u, v), p_a in mat.items():
            p_d = shortest_path(graph, u, v, use_heuristic=False, use_cache=False)
            assert p_d is not None and abs(p_a.minutes - p_d.minutes) <= 1e-9
            checked += 1
            if checked >= 20:
                break
        print(f"[OK] A* matches Dijkstra on {checked} sampled station pairs.")
        if len(sys.argv) >= 3:
            sol_data = load_case(Path(sys.argv[2]))
            sim = online_reroute_sim(graph, sol_data)
            print(json.dumps(sim["metrics"] if sim["ok"] else sim, ensure_ascii=False, indent=2))