from __future__ import annotations

import heapq
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

PERIODS = ("morning", "daytime", "evening", "night")
TIME_EPS = 1e-9
ASTAR_PRUNE_EPS = 1e-12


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
class SearchStats:
    queries: int = 0
    cache_hits: int = 0
    nodes_expanded: int = 0
    total_ms: float = 0.0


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
    stations_by_node: Dict[str, List[Station]]
    trucks: Dict[str, Truck]
    events: List[ClosureEvent]
    coords_complete: bool = True
    min_min_per_euclid: Dict[str, float] = field(default_factory=dict)
    min_km_per_euclid: float = 0.0
    stats: SearchStats = field(default_factory=SearchStats)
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


def validate_amount(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be an integer >= 0")
    return value


def _validate_positive_number(value: Any, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError(f"{name} must be a finite number > 0")
    return float(value)


def _validate_nonneg_number(value: Any, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(float(value)) or float(value) < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0")
    return float(value)


def _validate_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _euclid_km(a: Node, b: Node) -> float:
    if not (a.has_coords and b.has_coords):
        return 0.0
    return math.hypot(a.x_km - b.x_km, a.y_km - b.y_km)


def load_case(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def validate_case(case: Dict[str, Any]) -> None:
    if not isinstance(case, dict):
        raise ValueError("Case root must be a JSON object")

    period = case.get("period")
    if period not in PERIODS:
        raise ValueError(f"Invalid period: {period!r}; expected one of {PERIODS}")

    _validate_positive_number(case.get("deadline_minutes"), "deadline_minutes")

    if not isinstance(case.get("nodes"), list) or not case["nodes"]:
        raise ValueError("case.nodes must be a non-empty list")
    node_ids: Set[str] = set()
    for i, n in enumerate(case["nodes"]):
        if not isinstance(n, dict):
            raise ValueError(f"nodes[{i}] must be an object")
        nid = _validate_nonempty_str(n.get("id"), f"nodes[{i}].id")
        if nid in node_ids:
            raise ValueError(f"Duplicate node id: {nid}")
        node_ids.add(nid)
        for coord_key in ("x_km", "y_km"):
            if coord_key in n and n[coord_key] is not None:
                val = n[coord_key]
                if type(val) not in (int, float) or not math.isfinite(float(val)):
                    raise ValueError(f"nodes[{i}].{coord_key} must be finite")

    if not isinstance(case.get("edges"), list):
        raise ValueError("case.edges must be a list")
    edge_ids: Set[str] = set()
    for i, e in enumerate(case["edges"]):
        if not isinstance(e, dict):
            raise ValueError(f"edges[{i}] must be an object")
        eid = _validate_nonempty_str(e.get("id"), f"edges[{i}].id")
        if eid in edge_ids:
            raise ValueError(f"Duplicate edge id: {eid}")
        edge_ids.add(eid)

        u = _validate_nonempty_str(e.get("from"), f"edges[{i}].from")
        v = _validate_nonempty_str(e.get("to"), f"edges[{i}].to")
        if u not in node_ids or v not in node_ids:
            raise ValueError(f"Edge {eid} references unknown node(s): {u!r} -> {v!r}")

        _validate_positive_number(e.get("distance_km"), f"edges[{i}].distance_km")

        tm = e.get("travel_minutes")
        if not isinstance(tm, dict):
            raise ValueError(f"edges[{i}].travel_minutes must be an object")
        for p in PERIODS:
            if p not in tm:
                raise ValueError(f"Edge {eid} missing travel_minutes for period {p!r}")
            _validate_positive_number(tm[p], f"edges[{i}].travel_minutes.{p}")

    if not isinstance(case.get("stations"), list):
        raise ValueError("case.stations must be a list")
    station_ids: Set[str] = set()
    for i, s in enumerate(case["stations"]):
        if not isinstance(s, dict):
            raise ValueError(f"stations[{i}] must be an object")
        sid = _validate_nonempty_str(s.get("id"), f"stations[{i}].id")
        if sid in station_ids:
            raise ValueError(f"Duplicate station id: {sid}")
        station_ids.add(sid)

        nid = _validate_nonempty_str(s.get("node_id"), f"stations[{i}].node_id")
        if nid not in node_ids:
            raise ValueError(f"Station {sid} references unknown node_id: {nid!r}")

        validate_amount(s.get("available"), f"stations[{i}].available")
        validate_amount(s.get("target"), f"stations[{i}].target")

    if not isinstance(case.get("trucks"), list):
        raise ValueError("case.trucks must be a list")
    truck_ids: Set[str] = set()
    for i, t in enumerate(case["trucks"]):
        if not isinstance(t, dict):
            raise ValueError(f"trucks[{i}] must be an object")
        tid = _validate_nonempty_str(t.get("id"), f"trucks[{i}].id")
        if tid in truck_ids:
            raise ValueError(f"Duplicate truck id: {tid}")
        truck_ids.add(tid)

        nid = _validate_nonempty_str(t.get("start_node_id"), f"trucks[{i}].start_node_id")
        if nid not in node_ids:
            raise ValueError(f"Truck {tid} references unknown start_node_id: {nid!r}")

        cap = validate_amount(t.get("capacity"), f"trucks[{i}].capacity")
        if cap <= 0:
            raise ValueError(f"Truck {tid} capacity must be > 0")
        init_load = validate_amount(t.get("initial_load", 0), f"trucks[{i}].initial_load")
        if init_load > cap:
            raise ValueError(f"Truck {tid} initial_load ({init_load}) exceeds capacity ({cap})")

    events = case.get("events", [])
    if not isinstance(events, list):
        raise ValueError("case.events must be a list")
    for i, ev in enumerate(events):
        if not isinstance(ev, dict):
            raise ValueError(f"events[{i}] must be an object")
        _validate_nonneg_number(ev.get("at_minute"), f"events[{i}].at_minute")
        ev_edges = ev.get("edge_ids")
        if not isinstance(ev_edges, list):
            raise ValueError(f"events[{i}].edge_ids must be a list")
        for eid in ev_edges:
            if not isinstance(eid, str) or eid not in edge_ids:
                raise ValueError(f"events[{i}] references unknown edge_id: {eid!r}")


def build_graph(case: Dict[str, Any]) -> RoadGraph:
    validate_case(case)

    nodes: Dict[str, Node] = {}
    for n in case["nodes"]:
        has_coords = (
            "x_km" in n and "y_km" in n and n["x_km"] is not None and n["y_km"] is not None
        )
        nodes[n["id"]] = Node(
            id=n["id"],
            x_km=float(n["x_km"]) if has_coords else 0.0,
            y_km=float(n["y_km"]) if has_coords else 0.0,
            has_coords=has_coords,
        )

    coords_complete = all(node.has_coords for node in nodes.values())

    edges: Dict[str, Edge] = {}
    out_edges: Dict[str, List[Edge]] = {nid: [] for nid in nodes}
    min_min_ratios: Dict[str, Optional[float]] = {p: None for p in PERIODS}
    min_km_ratio: Optional[float] = None

    for e in case["edges"]:
        tm = {p: float(e["travel_minutes"][p]) for p in PERIODS}
        edge = Edge(
            id=e["id"],
            from_node=e["from"],
            to_node=e["to"],
            distance_km=float(e["distance_km"]),
            travel_minutes=tm,
        )
        edges[edge.id] = edge
        out_edges[edge.from_node].append(edge)

        if coords_complete:
            u = nodes[edge.from_node]
            v = nodes[edge.to_node]
            euclid = _euclid_km(u, v)
            if euclid > 1e-9:
                km_r = edge.distance_km / euclid
                if min_km_ratio is None or km_r < min_km_ratio:
                    min_km_ratio = km_r
                for p, mins in tm.items():
                    t_r = mins / euclid
                    cur = min_min_ratios[p]
                    if cur is None or t_r < cur:
                        min_min_ratios[p] = t_r

    stations: Dict[str, Station] = {}
    station_by_node: Dict[str, Station] = {}
    stations_by_node: Dict[str, List[Station]] = {}
    for s in case["stations"]:
        st = Station(
            id=s["id"],
            node_id=s["node_id"],
            available=int(s["available"]),
            target=int(s["target"]),
            kind=str(s.get("kind", "station")),
        )
        stations[st.id] = st
        station_by_node.setdefault(st.node_id, st)
        stations_by_node.setdefault(st.node_id, []).append(st)

    trucks: Dict[str, Truck] = {}
    for t in case["trucks"]:
        tr = Truck(
            id=t["id"],
            start_node_id=t["start_node_id"],
            capacity=int(t["capacity"]),
            initial_load=int(t.get("initial_load", 0)),
        )
        trucks[tr.id] = tr

    events = sorted(
        [
            ClosureEvent(at_minute=float(ev["at_minute"]), edge_ids=tuple(ev["edge_ids"]))
            for ev in case.get("events", [])
        ],
        key=lambda x: x.at_minute,
    )

    return RoadGraph(
        case_id=str(case.get("id", "unknown")),
        period=str(case["period"]),
        deadline_minutes=float(case["deadline_minutes"]),
        nodes=nodes,
        edges=edges,
        out_edges=out_edges,
        stations=stations,
        station_by_node=station_by_node,
        stations_by_node=stations_by_node,
        trucks=trucks,
        events=events,
        coords_complete=coords_complete,
        min_min_per_euclid={
            p: (r if (coords_complete and r is not None) else 0.0)
            for p, r in min_min_ratios.items()
        },
        min_km_per_euclid=(min_km_ratio if (coords_complete and min_km_ratio is not None) else 0.0),
    )


def validate_solution(
    graph: RoadGraph,
    solution: Dict[str, Any],
    check_edge_connectivity: bool = True,
) -> None:
    """
    Strictly validate solution.json schema and types against the official v2 spec.
    - Root must contain only {"routes"}.
    - Each route must contain only {"truck_id", "stops"}, unique truck_id.
    - Each stop must contain "station_id" and only keys from {"station_id", "pickup", "drop", "edge_ids"}.
    - pickup / drop must be exact integers >= 0 (rejects floats, strings, bools).
    - If edge_ids is provided and check_edge_connectivity=True, verifies walk connectivity
      from the previous node to the target station node (independent of closures).
    """
    if not isinstance(solution, dict) or set(solution.keys()) != {"routes"}:
        raise ValueError("Solution root must be an object with only the 'routes' key")

    routes = solution["routes"]
    if not isinstance(routes, list):
        raise ValueError("solution.routes must be a list")

    seen_trucks: Set[str] = set()
    allowed_stop_keys = {"station_id", "pickup", "drop", "edge_ids"}

    for ri, route in enumerate(routes):
        if not isinstance(route, dict) or set(route.keys()) != {"truck_id", "stops"}:
            raise ValueError(f"routes[{ri}] must have only keys 'truck_id' and 'stops'")

        tid = route["truck_id"]
        if not isinstance(tid, str) or tid not in graph.trucks:
            raise ValueError(f"Unknown truck: {tid}")
        if tid in seen_trucks:
            raise ValueError(f"Repeated truck: {tid}")
        seen_trucks.add(tid)

        stops = route["stops"]
        if not isinstance(stops, list):
            raise ValueError(f"{tid}: stops must be a list")

        cur_node = graph.trucks[tid].start_node_id
        for si, stop in enumerate(stops):
            if not isinstance(stop, dict):
                raise ValueError(f"{tid}: stops[{si}] must be an object")
            extra_keys = set(stop.keys()) - allowed_stop_keys
            if extra_keys or "station_id" not in stop:
                raise ValueError(
                    f"{tid}: stops[{si}] has invalid keys {sorted(stop.keys())}"
                )

            sid = stop["station_id"]
            if not isinstance(sid, str) or sid not in graph.stations:
                raise ValueError(f"Unknown station: {sid}")
            target_node = graph.stations[sid].node_id

            if "pickup" in stop:
                validate_amount(stop["pickup"], f"{tid}.stops[{si}].pickup")
            if "drop" in stop:
                validate_amount(stop["drop"], f"{tid}.stops[{si}].drop")

            if "edge_ids" in stop:
                eids = stop["edge_ids"]
                if not isinstance(eids, list):
                    raise ValueError(f"{tid}.stops[{si}].edge_ids must be a list")
                walk_node = cur_node
                for eid in eids:
                    if not isinstance(eid, str) or eid not in graph.edges:
                        raise ValueError(f"{tid}: unknown edge_id {eid!r} at stop {sid}")
                    if check_edge_connectivity:
                        edge = graph.edges[eid]
                        if edge.from_node != walk_node:
                            raise ValueError(
                                f"{tid}: disconnected edge {eid} (from {edge.from_node}, at {walk_node})"
                            )
                        walk_node = edge.to_node
                if check_edge_connectivity and walk_node != target_node:
                    raise ValueError(
                        f"{tid}: edge_ids path ends at {walk_node}, expected {target_node} ({sid})"
                    )
            cur_node = target_node


def _is_better_cost(a: Tuple[float, float], b: Tuple[float, float]) -> bool:
    """Exact lexicographic comparison matching the official evaluator."""
    return a < b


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
    Find optimal path using A* (falls back to Dijkstra/UCS when use_heuristic=False
    or when node coordinates are incomplete).
    metric="minutes": minimize travel_minutes[period], tie-break on distance_km.
    metric="distance_km": minimize distance_km, tie-break on travel_minutes[period].
    Returns PathResult(edge_ids=[], minutes=0.0, distance_km=0.0) if start_node == goal_node.
    Returns None if goal_node is unreachable.
    """
    t0 = time.perf_counter()
    graph.stats.queries += 1

    if period is None:
        period = graph.period
    if period not in PERIODS:
        raise ValueError(f"Invalid period: {period!r}")
    if start_node not in graph.nodes or goal_node not in graph.nodes:
        return None
    if start_node == goal_node:
        return PathResult(edge_ids=[], minutes=0.0, distance_km=0.0)
    if metric not in ("minutes", "distance_km"):
        raise ValueError(f"Unsupported metric: {metric}")

    closed_set = frozenset(closed_edges) if closed_edges else frozenset()
    cache_key = (start_node, goal_node, period, closed_set, metric)
    if use_cache and cache_key in graph._path_cache:
        graph.stats.cache_hits += 1
        return graph._path_cache[cache_key]

    goal = graph.nodes[goal_node]
    if not use_heuristic or not graph.coords_complete:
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
        if best_goal_cost is not None and f_p > best_goal_cost[0] + ASTAR_PRUNE_EPS:
            break

        cur_best = best_g.get(u)
        if cur_best is not None and _is_better_cost(cur_best, (g_p, g_s)):
            continue

        graph.stats.nodes_expanded += 1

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
            em = edge.travel_minutes[period]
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
    graph.stats.total_ms += (time.perf_counter() - t0) * 1000.0
    return best_goal_result


def precompute_station_paths(
    graph: RoadGraph,
    period: Optional[str] = None,
    closed_edges: Optional[Iterable[str]] = None,
    metric: str = "minutes",
) -> Dict[Tuple[str, str], PathResult]:
    """
    Precompute shortest paths between all truck start nodes and station nodes
    for a fixed closed_edges snapshot.
    WARNING: Do not reuse the returned matrix after road closures change.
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
    validate_solution(graph, solution, check_edge_connectivity=False)

    out_routes: List[Dict[str, Any]] = []
    for route in solution["routes"]:
        tid = route["truck_id"]
        cur_node = graph.trucks[tid].start_node_id
        new_stops: List[Dict[str, Any]] = []
        for stop in route["stops"]:
            sid = stop["station_id"]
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
            if "pickup" in stop and stop["pickup"] > 0:
                new_stop["pickup"] = stop["pickup"]
            if "drop" in stop and stop["drop"] > 0:
                new_stop["drop"] = stop["drop"]
            new_stop["edge_ids"] = list(path.edge_ids)
            new_stops.append(new_stop)
            cur_node = target_node
        out_routes.append({"truck_id": tid, "stops": new_stops})
    return {"routes": out_routes}


# ---------------------------------------------------------------------------
# Online event-driven fleet state & local dynamic re-routing
# ---------------------------------------------------------------------------

def init_fleet_state(graph: RoadGraph, solution: Dict[str, Any]) -> Dict[str, Any]:
    """
    Create mutable online fleet state from an initial solution without exposing
    future closure events.
    """
    validate_solution(graph, solution, check_edge_connectivity=True)
    plans: Dict[str, List[Dict[str, Any]]] = {
        r["truck_id"]: [dict(s) for s in r["stops"]] for r in solution["routes"]
    }
    trucks_state: Dict[str, Dict[str, Any]] = {}
    for tid, tr in graph.trucks.items():
        trucks_state[tid] = {
            "truck_id": tid,
            "node": tr.start_node_id,
            "load": tr.initial_load,
            "distance_km": 0.0,
            "minutes": 0.0,
            "edge_ids": [],
            "traversals": [],
            "visits": [],
            "stops": plans.get(tid, []),
            "stop_index": 0,
            "leg_remaining": None,
            "leg_traversed": [],
            "executed_stops": [],
            "reroutes": [],
            "unserved_stops": [],
        }
    return {
        "current_minute": 0.0,
        "closed_edges": set(),
        "stock": {sid: st.available for sid, st in graph.stations.items()},
        "trucks": trucks_state,
        "reroute_log": [],
    }


def _reroute_active_leg(
    graph: RoadGraph,
    st: Dict[str, Any],
    closed: Set[str],
    at_minute: float,
    metric: str,
) -> bool:
    """
    Local path re-routing for the truck's current target stop only
    (does not re-order remaining stops). Returns False if target is unreachable.
    """
    stops = st["stops"]
    idx = st["stop_index"]
    if idx >= len(stops):
        return True
    remaining = st["leg_remaining"]
    if remaining is None:
        return True

    blocked_on_leg = [eid for eid in remaining if eid in closed]
    if not blocked_on_leg:
        return True

    sid = stops[idx]["station_id"]
    target_node = graph.stations[sid].node_id
    cur_node = st["node"]
    new_p = shortest_path(graph, cur_node, target_node, graph.period, closed, metric=metric)
    entry = {
        "at_minute": at_minute,
        "truck_id": st["truck_id"],
        "node_id": cur_node,
        "station_id": sid,
        "closed_edge_ids": sorted(set(blocked_on_leg)),
        "old_remaining_edges": list(remaining),
        "new_edge_ids": list(new_p.edge_ids) if new_p else None,
    }
    st["reroutes"].append(entry)
    if new_p is None:
        st["unserved_stops"] = [s["station_id"] for s in stops[idx:]]
        return False
    st["leg_remaining"] = list(new_p.edge_ids)
    return True


def apply_closure(
    graph: RoadGraph,
    event: ClosureEvent | Dict[str, Any],
    fleet_state: Dict[str, Any],
    metric: str = "minutes",
    reoptimize_stops_fn: Optional[Callable[[RoadGraph, Dict[str, Any]], None]] = None,
) -> List[Dict[str, Any]]:
    """
    Independent online event entry point:
    1. Reveals newly closed edges into fleet_state["closed_edges"].
    2. If reoptimize_stops_fn is supplied, calls it to re-optimize remaining stops;
       otherwise performs local A* leg re-routing for every affected truck.
    Returns the list of reroute log entries triggered by this closure.
    """
    ev = (
        event
        if isinstance(event, ClosureEvent)
        else ClosureEvent(
            at_minute=_validate_nonneg_number(event.get("at_minute", 0.0), "event.at_minute"),
            edge_ids=tuple(event.get("edge_ids", [])),
        )
    )
    for eid in ev.edge_ids:
        if eid not in graph.edges:
            raise ValueError(f"Unknown edge_id in closure event: {eid!r}")

    fleet_state["current_minute"] = max(fleet_state["current_minute"], ev.at_minute)
    closed: Set[str] = fleet_state["closed_edges"]
    closed.update(ev.edge_ids)

    if reoptimize_stops_fn is not None:
        reoptimize_stops_fn(graph, fleet_state)
        return []

    triggered: List[Dict[str, Any]] = []
    for tid in sorted(fleet_state["trucks"]):
        st = fleet_state["trucks"][tid]
        before = len(st["reroutes"])
        _reroute_active_leg(graph, st, closed, at_minute=ev.at_minute, metric=metric)
        if len(st["reroutes"]) > before:
            new_entries = st["reroutes"][before:]
            triggered.extend(new_entries)
            fleet_state["reroute_log"].extend(new_entries)
    return triggered


def online_reroute_sim(
    case: Dict[str, Any] | RoadGraph,
    solution: Dict[str, Any],
    metric: str = "minutes",
    strict_deadline: bool = False,
    reoptimize_stops_fn: Optional[Callable[[RoadGraph, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """
    Replay-based online simulation with dynamic re-routing (no lookahead on future events).
    Note: Currently performs local leg re-routing to the current target stop; it does not
    re-order future stops unless a custom reoptimize_stops_fn hook is provided.
    """
    try:
        graph = case if isinstance(case, RoadGraph) else build_graph(case)
        fleet_state = init_fleet_state(graph, solution)
    except ValueError as err:
        return {"ok": False, "error": str(err)}

    period = graph.period
    closed: Set[str] = fleet_state["closed_edges"]
    stock: Dict[str, int] = fleet_state["stock"]
    states: Dict[str, Dict[str, Any]] = fleet_state["trucks"]

    heap: List[Tuple[float, str]] = [(0.0, tid) for tid in sorted(states)]
    heapq.heapify(heap)
    events = graph.events
    next_event = 0

    try:
        while heap:
            minute, tid = heapq.heappop(heap)
            while next_event < len(events) and events[next_event].at_minute <= minute + TIME_EPS:
                closed.update(events[next_event].edge_ids)
                next_event += 1

            fleet_state["current_minute"] = max(fleet_state["current_minute"], minute)
            st = states[tid]
            stops = st["stops"]
            st["minutes"] = minute

            while st["stop_index"] < len(stops):
                stop = stops[st["stop_index"]]
                sid = stop["station_id"]
                target_node = graph.stations[sid].node_id
                cur_node = st["node"]

                if st["leg_remaining"] is None:
                    if "edge_ids" in stop:
                        st["leg_remaining"] = list(stop["edge_ids"])
                    else:
                        init_p = shortest_path(graph, cur_node, target_node, period, closed, metric=metric)
                        if init_p is None:
                            st["unserved_stops"] = [s["station_id"] for s in stops[st["stop_index"]:]]
                            break
                        st["leg_remaining"] = list(init_p.edge_ids)

                if any(eid in closed for eid in st["leg_remaining"]):
                    if reoptimize_stops_fn is not None:
                        reoptimize_stops_fn(graph, fleet_state)
                        stops = st["stops"]
                        if st["stop_index"] >= len(stops):
                            break
                        stop = stops[st["stop_index"]]
                        sid = stop["station_id"]
                        target_node = graph.stations[sid].node_id
                    else:
                        before = len(st["reroutes"])
                        ok_leg = _reroute_active_leg(graph, st, closed, at_minute=minute, metric=metric)
                        if len(st["reroutes"]) > before:
                            fleet_state["reroute_log"].extend(st["reroutes"][before:])
                        if not ok_leg:
                            break

                remaining: List[str] = st["leg_remaining"]

                if remaining:
                    next_eid = remaining[0]
                    edge = graph.edges[next_eid]
                    if edge.from_node != cur_node or next_eid in closed:
                        raise ValueError(f"{tid}: invalid or closed edge {next_eid} at {minute:.2f}m")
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

                if cur_node != target_node:
                    raise ValueError(f"{tid}: path ended at {cur_node}, expected {target_node} ({sid})")

                pickup = stop.get("pickup", 0)
                drop = stop.get("drop", 0)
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


def _expect_error(fn: Callable[[], Any], label: str) -> None:
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"Expected ValueError for {label}")


def _run_self_tests() -> None:
    case = _make_demo_case()
    g = build_graph(case)
    assert g.coords_complete is True

    # 1. A* matches Dijkstra across all node pairs and metrics
    for u in g.nodes:
        for v in g.nodes:
            for metric in ("minutes", "distance_km"):
                p_astar = shortest_path(g, u, v, metric=metric, use_heuristic=True, use_cache=False)
                p_dijk = shortest_path(g, u, v, metric=metric, use_heuristic=False, use_cache=False)
                assert (p_astar is None) == (p_dijk is None)
                if p_astar and p_dijk:
                    assert abs(p_astar.minutes - p_dijk.minutes) <= 1e-9
                    assert abs(p_astar.distance_km - p_dijk.distance_km) <= 1e-9

    # 2. Online reroute replay on demo case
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

    # 3. Independent apply_closure() entry point
    fleet = init_fleet_state(g, plan_with_edges)
    fleet["trucks"]["v0"]["stop_index"] = 1
    fleet["trucks"]["v0"]["node"] = "X"
    fleet["trucks"]["v0"]["leg_remaining"] = ["X_D"]
    triggered = apply_closure(g, {"at_minute": 1.0, "edge_ids": ["X_D", "D_X"]}, fleet)
    assert len(triggered) == 1
    assert fleet["trucks"]["v0"]["leg_remaining"] == ["X_C", "C_D"]

    # 4. Unreachable node when all detour edges are closed
    blocked_case = json.loads(json.dumps(case))
    blocked_case["events"].append({"at_minute": 1, "edge_ids": ["X_C", "C_X"]})
    res_blocked = online_reroute_sim(blocked_case, plan_with_edges)
    assert res_blocked["ok"] is True
    assert res_blocked["metrics"]["complete"] is False
    assert res_blocked["per_truck"]["v0"]["unserved_stops"] == ["d"]

    # 5. Partial coordinates disable A* heuristic safely
    partial_case = json.loads(json.dumps(case))
    del partial_case["nodes"][2]["x_km"]
    g_partial = build_graph(partial_case)
    assert g_partial.coords_complete is False
    assert g_partial.min_km_per_euclid == 0.0

    # 6. Strict case and solution validation
    bad_sol_float = {
        "routes": [{"truck_id": "v0", "stops": [{"station_id": "a", "pickup": 3.8}]}]
    }
    _expect_error(lambda: validate_solution(g, bad_sol_float), "float pickup")
    bad_sol_bool = {
        "routes": [{"truck_id": "v0", "stops": [{"station_id": "a", "pickup": True}]}]
    }
    _expect_error(lambda: validate_solution(g, bad_sol_bool), "bool pickup")
    bad_sol_extra = {"routes": [], "extra": 1}
    _expect_error(lambda: validate_solution(g, bad_sol_extra), "extra root key")
    bad_sol_edge = {
        "routes": [{"truck_id": "v0", "stops": [{"station_id": "d", "drop": 0, "edge_ids": ["B_D"]}]}]
    }
    _expect_error(lambda: validate_solution(g, bad_sol_edge), "disconnected edge_ids")

    bad_case_dup = json.loads(json.dumps(case))
    bad_case_dup["edges"].append(dict(bad_case_dup["edges"][0]))
    _expect_error(lambda: build_graph(bad_case_dup), "duplicate edge id")

    print("[OK] All self-tests passed:")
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
            f"{len(graph.events)} closure events, {len(mat)} precomputed station pairs "
            f"(coords_complete={graph.coords_complete})."
        )
        checked = 0
        for (u, v), p_a in mat.items():
            p_d = shortest_path(graph, u, v, use_heuristic=False, use_cache=False)
            assert p_d is not None and abs(p_a.minutes - p_d.minutes) <= 1e-9
            checked += 1
            if checked >= 20:
                break
        print(f"[OK] A* matches Dijkstra on {checked} sampled station pairs.")
        print(
            f"Search stats: queries={graph.stats.queries}, cache_hits={graph.stats.cache_hits}, "
            f"nodes_expanded={graph.stats.nodes_expanded}, time_ms={graph.stats.total_ms:.2f}"
        )
        if len(sys.argv) >= 3:
            sol_data = load_case(Path(sys.argv[2]))
            sim = online_reroute_sim(graph, sol_data)
            print(json.dumps(sim["metrics"] if sim["ok"] else sim, ensure_ascii=False, indent=2))