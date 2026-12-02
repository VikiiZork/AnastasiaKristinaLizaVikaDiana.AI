from __future__ import annotations

import heapq
import json
import math
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

PERIODS = ("morning", "daytime", "evening", "night")
PERIOD_MAX_DEADLINES: Dict[str, float] = {
    "morning": 180.0,
    "daytime": 420.0,
    "evening": 300.0,
    "night": 540.0,
}
REQUIRED_VERSION = 2
REQUIRED_DISTANCE_MODEL = "weighted_graph"
REQUIRED_DAY_TYPE = "weekday"
MIN_TRUCKS = 2
MAX_TRUCKS = 5
REQUIRED_TRUCK_CAPACITY = 10
REQUIRED_TRUCK_INITIAL_LOAD = 0
MIN_TOTAL_SCOOTERS = 150
MAX_TOTAL_SCOOTERS = 200

PHASE_ARRIVE = 0
PHASE_DEPART = 1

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
    station_by_node: Dict[str, Station]  # deprecated: use stations_by_node for multi-station nodes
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

    version = case.get("version")
    if type(version) is not int or version != REQUIRED_VERSION:
        raise ValueError(f"case.version must be integer {REQUIRED_VERSION}, got {version!r}")

    distance_model = case.get("distance_model")
    if distance_model != REQUIRED_DISTANCE_MODEL:
        raise ValueError(
            f"case.distance_model must be {REQUIRED_DISTANCE_MODEL!r}, got {distance_model!r}"
        )

    day_type = case.get("day_type")
    if day_type != REQUIRED_DAY_TYPE:
        raise ValueError(f"case.day_type must be {REQUIRED_DAY_TYPE!r}, got {day_type!r}")

    period = case.get("period")
    if period not in PERIODS:
        raise ValueError(f"Invalid period: {period!r}; expected one of {PERIODS}")

    deadline = _validate_positive_number(case.get("deadline_minutes"), "deadline_minutes")
    max_deadline = PERIOD_MAX_DEADLINES[period]
    if deadline > max_deadline:
        raise ValueError(
            f"deadline_minutes ({deadline}) exceeds max for {period!r} ({max_deadline})"
        )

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
    required_periods = set(PERIODS)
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
        if u == v:
            raise ValueError(f"Self-loop edge is not allowed: {eid} ({u} -> {v})")

        _validate_positive_number(e.get("distance_km"), f"edges[{i}].distance_km")

        tm = e.get("travel_minutes")
        if not isinstance(tm, dict) or set(tm.keys()) != required_periods:
            raise ValueError(
                f"edges[{i}].travel_minutes must have exact keys {sorted(required_periods)}"
            )
        for p in PERIODS:
            _validate_positive_number(tm[p], f"edges[{i}].travel_minutes.{p}")

    if not isinstance(case.get("stations"), list) or not case["stations"]:
        raise ValueError("case.stations must be a non-empty list")
    station_ids: Set[str] = set()
    total_available = 0
    total_target = 0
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

        avail = validate_amount(s.get("available"), f"stations[{i}].available")
        targ = validate_amount(s.get("target"), f"stations[{i}].target")
        total_available += avail
        total_target += targ

    if not (MIN_TOTAL_SCOOTERS <= total_available <= MAX_TOTAL_SCOOTERS):
        raise ValueError(
            f"Total scooters must be between {MIN_TOTAL_SCOOTERS} and {MAX_TOTAL_SCOOTERS}, "
            f"got {total_available}"
        )

    if not isinstance(case.get("trucks"), list):
        raise ValueError("case.trucks must be a list")
    n_trucks = len(case["trucks"])
    if not (MIN_TRUCKS <= n_trucks <= MAX_TRUCKS):
        raise ValueError(
            f"Number of trucks must be between {MIN_TRUCKS} and {MAX_TRUCKS}, got {n_trucks}"
        )
    truck_ids: Set[str] = set()
    total_initial_load = 0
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
        if cap != REQUIRED_TRUCK_CAPACITY:
            raise ValueError(f"Truck {tid} capacity must be {REQUIRED_TRUCK_CAPACITY}, got {cap}")
        if "initial_load" not in t:
            raise ValueError(f"trucks[{i}] missing required field 'initial_load'")
        init_load = validate_amount(t["initial_load"], f"trucks[{i}].initial_load")
        if init_load != REQUIRED_TRUCK_INITIAL_LOAD:
            raise ValueError(
                f"Truck {tid} initial_load must be {REQUIRED_TRUCK_INITIAL_LOAD}, got {init_load}"
            )
        total_initial_load += init_load

    if total_available + total_initial_load != total_target:
        raise ValueError(
            f"Scooter conservation violated: available ({total_available}) + "
            f"initial_load ({total_initial_load}) != target ({total_target})"
        )

    if "events" not in case or not isinstance(case["events"], list):
        raise ValueError("case.events is required and must be a list")
    for i, ev in enumerate(case["events"]):
        if not isinstance(ev, dict):
            raise ValueError(f"events[{i}] must be an object")
        at_min = _validate_positive_number(ev.get("at_minute"), f"events[{i}].at_minute")
        if at_min >= deadline:
            raise ValueError(
                f"events[{i}].at_minute ({at_min}) must be < deadline_minutes ({deadline})"
            )
        ev_edges = ev.get("edge_ids")
        if not isinstance(ev_edges, list) or not ev_edges:
            raise ValueError(f"events[{i}].edge_ids must be a non-empty list")
        seen_ev_edges: Set[str] = set()
        for eid in ev_edges:
            if not isinstance(eid, str) or eid not in edge_ids:
                raise ValueError(f"events[{i}] references unknown edge_id: {eid!r}")
            if eid in seen_ev_edges:
                raise ValueError(f"events[{i}] contains duplicate edge_id: {eid!r}")
            seen_ev_edges.add(eid)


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
            if euclid > 0.0:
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
            initial_load=int(t["initial_load"]),
        )
        trucks[tr.id] = tr

    events = sorted(
        [
            ClosureEvent(at_minute=float(ev["at_minute"]), edge_ids=tuple(ev["edge_ids"]))
            for ev in case["events"]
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
    if period is None:
        period = graph.period
    if period not in PERIODS:
        raise ValueError(f"Invalid period: {period!r}")
    if metric not in ("minutes", "distance_km"):
        raise ValueError(f"Unsupported metric: {metric}")

    t0 = time.perf_counter()
    graph.stats.queries += 1

    if start_node not in graph.nodes or goal_node not in graph.nodes:
        return None
    if start_node == goal_node:
        return PathResult(edge_ids=[], minutes=0.0, distance_km=0.0)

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
# Online event-driven routing engine & local dynamic re-routing
# ---------------------------------------------------------------------------

def _validate_closure_event(
    graph: RoadGraph,
    event: ClosureEvent | Dict[str, Any],
    current_minute: float,
) -> ClosureEvent:
    if isinstance(event, ClosureEvent):
        at_min_raw = event.at_minute
        ev_edges_raw: Any = list(event.edge_ids)
    elif isinstance(event, dict):
        if "at_minute" not in event or "edge_ids" not in event:
            raise ValueError("Closure event must contain 'at_minute' and 'edge_ids'")
        at_min_raw = event["at_minute"]
        ev_edges_raw = event["edge_ids"]
    else:
        raise ValueError("Closure event must be a ClosureEvent or dict")

    at_min = _validate_nonneg_number(at_min_raw, "event.at_minute")
    if at_min < current_minute - TIME_EPS:
        raise ValueError(
            f"Closure event at_minute ({at_min}) is earlier than current simulation minute ({current_minute})"
        )
    if at_min >= graph.deadline_minutes:
        raise ValueError(
            f"Closure event at_minute ({at_min}) must be < deadline_minutes ({graph.deadline_minutes})"
        )

    if not isinstance(ev_edges_raw, (list, tuple)) or len(ev_edges_raw) == 0:
        raise ValueError("event.edge_ids must be a non-empty list/tuple")

    seen: Set[str] = set()
    validated_edges: List[str] = []
    for eid in ev_edges_raw:
        if not isinstance(eid, str) or eid not in graph.edges:
            raise ValueError(f"Unknown edge_id in closure event: {eid!r}")
        if eid in seen:
            raise ValueError(f"Duplicate edge_id in closure event: {eid!r}")
        seen.add(eid)
        validated_edges.append(eid)

    return ClosureEvent(at_minute=at_min, edge_ids=tuple(validated_edges))


def _initialize_leg_if_needed(
    graph: RoadGraph,
    st: Dict[str, Any],
    closed: Set[str],
    metric: str,
) -> bool:
    if st["leg_remaining"] is not None:
        return True
    stops = st["stops"]
    idx = st["stop_index"]
    if idx >= len(stops):
        return True
    stop = stops[idx]
    if "edge_ids" in stop:
        st["leg_remaining"] = list(stop["edge_ids"])
        return True
    target_node = graph.stations[stop["station_id"]].node_id
    init_p = shortest_path(graph, st["node"], target_node, graph.period, closed, metric=metric)
    if init_p is None:
        st["unserved_stops"] = [s["station_id"] for s in stops[idx:]]
        return False
    st["leg_remaining"] = list(init_p.edge_ids)
    return True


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


def init_fleet_state(
    graph: RoadGraph,
    solution: Dict[str, Any],
    metric: str = "minutes",
) -> Dict[str, Any]:
    """
    Create mutable online fleet state from an initial solution without exposing
    future closure events. Pre-populates stop 0's active leg so closure events
    can be handled immediately at any t >= 0.0.
    """
    validate_solution(graph, solution, check_edge_connectivity=True)
    plans: Dict[str, List[Dict[str, Any]]] = {
        r["truck_id"]: [dict(s) for s in r["stops"]] for r in solution["routes"]
    }
    closed: Set[str] = set()
    trucks_state: Dict[str, Dict[str, Any]] = {}
    for tid, tr in graph.trucks.items():
        st: Dict[str, Any] = {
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
            "in_transit_edge": None,
            "executed_stops": [],
            "reroutes": [],
            "unserved_stops": [],
        }
        _initialize_leg_if_needed(graph, st, closed, metric=metric)
        trucks_state[tid] = st

    return {
        "current_minute": 0.0,
        "closed_edges": closed,
        "stock": {sid: st.available for sid, st in graph.stations.items()},
        "trucks": trucks_state,
        "reroute_log": [],
    }


def apply_closure(
    graph: RoadGraph,
    event: ClosureEvent | Dict[str, Any],
    fleet_state: Dict[str, Any],
    metric: str = "minutes",
    reoptimize_stops_fn: Optional[Callable[[RoadGraph, Dict[str, Any]], None]] = None,
) -> List[Dict[str, Any]]:
    """
    Independent online event entry point:
    1. Strictly validates event timestamp (0 <= at_minute < deadline_minutes, >= current_minute)
       and non-empty unique edge_ids.
    2. Reveals newly closed edges into fleet_state["closed_edges"].
    3. If reoptimize_stops_fn is supplied, calls it to re-optimize remaining stops;
       otherwise performs local A* leg re-routing for every affected truck.
    Returns the list of reroute log entries triggered by this closure.
    """
    ev = _validate_closure_event(graph, event, fleet_state["current_minute"])

    fleet_state["current_minute"] = max(fleet_state["current_minute"], ev.at_minute)
    closed: Set[str] = fleet_state["closed_edges"]
    closed.update(ev.edge_ids)

    if reoptimize_stops_fn is not None:
        reoptimize_stops_fn(graph, fleet_state)
        return []

    triggered: List[Dict[str, Any]] = []
    for tid in sorted(fleet_state["trucks"]):
        st = fleet_state["trucks"][tid]
        if st["unserved_stops"]:
            continue
        _initialize_leg_if_needed(graph, st, closed, metric=metric)
        before = len(st["reroutes"])
        _reroute_active_leg(graph, st, closed, at_minute=ev.at_minute, metric=metric)
        if len(st["reroutes"]) > before:
            new_entries = st["reroutes"][before:]
            triggered.extend(new_entries)
            fleet_state["reroute_log"].extend(new_entries)
    return triggered


class OnlineRoutingEngine:
    """
    Stateful two-phase event-driven simulation engine for true online execution.
    Isolates future scheduled events (self.graph.events is always empty) so neither
    the engine nor any reoptimize_stops_fn callback can read future closures.

    Boundary semantics for advance_to(t):
    - PHASE_ARRIVE events at minute <= t (arrivals and station drop/pickup at exact t)
      are completed.
    - PHASE_DEPART events at exact boundary t are held pending so any on_closure() call
      at t takes priority before a truck enters its next road edge.
    """

    def __init__(
        self,
        case: Dict[str, Any] | RoadGraph,
        solution: Dict[str, Any],
        metric: str = "minutes",
        strict_deadline: bool = False,
        reoptimize_stops_fn: Optional[Callable[[RoadGraph, Dict[str, Any]], None]] = None,
    ) -> None:
        if metric not in ("minutes", "distance_km"):
            raise ValueError(f"Unsupported metric: {metric}")
        base_graph = case if isinstance(case, RoadGraph) else build_graph(case)
        self.graph: RoadGraph = replace(base_graph, events=[])
        self.metric = metric
        self.strict_deadline = strict_deadline
        self.reoptimize_stops_fn = reoptimize_stops_fn
        self.fleet_state: Dict[str, Any] = init_fleet_state(self.graph, solution, metric=metric)
        self._heap: List[Tuple[float, int, str]] = [
            (0.0, PHASE_ARRIVE, tid) for tid in sorted(self.fleet_state["trucks"])
        ]
        heapq.heapify(self._heap)
        self._error: Optional[str] = None

    @property
    def current_minute(self) -> float:
        return float(self.fleet_state["current_minute"])

    def _complete_arrival(self, st: Dict[str, Any], minute: float) -> None:
        edge: Optional[Edge] = st.get("in_transit_edge")
        if edge is not None:
            st["edge_ids"].append(edge.id)
            st["leg_traversed"].append(edge.id)
            st["traversals"].append(
                {
                    "edge_id": edge.id,
                    "depart_minute": minute - edge.travel_minutes[self.graph.period],
                    "arrive_minute": minute,
                }
            )
            st["distance_km"] += edge.distance_km
            st["in_transit_edge"] = None
        st["minutes"] = minute

    def _service_stops_at_current_node(self, st: Dict[str, Any], minute: float) -> bool:
        """
        Execute all ready zero-edge stops at st["node"] at `minute`.
        Returns True if the truck now needs to depart on a non-empty edge leg,
        False if the truck has finished or stopped due to unreachability.
        """
        closed: Set[str] = self.fleet_state["closed_edges"]
        stock: Dict[str, int] = self.fleet_state["stock"]
        stops = st["stops"]
        tid = st["truck_id"]

        while st["stop_index"] < len(stops):
            if not _initialize_leg_if_needed(self.graph, st, closed, metric=self.metric):
                return False

            if st["leg_remaining"]:
                return True

            stop = stops[st["stop_index"]]
            sid = stop["station_id"]
            target_node = self.graph.stations[sid].node_id
            cur_node = st["node"]
            if cur_node != target_node:
                raise ValueError(
                    f"{tid}: path ended at {cur_node}, expected {target_node} ({sid})"
                )

            pickup = stop.get("pickup", 0)
            drop = stop.get("drop", 0)
            if drop > st["load"] or pickup > stock[sid] + drop:
                raise ValueError(f"{tid}: insufficient stock or load at {sid}")
            new_load = st["load"] - drop + pickup
            if new_load > self.graph.trucks[tid].capacity:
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

        return False

    def _step_until(self, target_minute: Optional[float]) -> None:
        if self._error is not None:
            return
        period = self.graph.period
        closed: Set[str] = self.fleet_state["closed_edges"]
        states: Dict[str, Dict[str, Any]] = self.fleet_state["trucks"]

        try:
            while self._heap:
                next_min, next_phase, _ = self._heap[0]
                if target_minute is not None:
                    if next_phase == PHASE_ARRIVE and next_min > target_minute + TIME_EPS:
                        break
                    if next_phase == PHASE_DEPART and next_min >= target_minute - TIME_EPS:
                        break

                minute, phase, tid = heapq.heappop(self._heap)
                self.fleet_state["current_minute"] = max(self.fleet_state["current_minute"], minute)
                st = states[tid]

                if st["unserved_stops"]:
                    continue

                if phase == PHASE_ARRIVE:
                    self._complete_arrival(st, minute)
                    needs_depart = self._service_stops_at_current_node(st, minute)
                    if needs_depart:
                        heapq.heappush(self._heap, (minute, PHASE_DEPART, tid))
                    continue

                # PHASE_DEPART: verify closures before entering next road edge
                if st["stop_index"] >= len(st["stops"]):
                    continue

                if not _initialize_leg_if_needed(self.graph, st, closed, metric=self.metric):
                    continue

                if any(eid in closed for eid in st["leg_remaining"]):
                    if self.reoptimize_stops_fn is not None:
                        self.reoptimize_stops_fn(self.graph, self.fleet_state)
                        if st["stop_index"] >= len(st["stops"]) or st["unserved_stops"]:
                            continue
                    else:
                        before = len(st["reroutes"])
                        ok_leg = _reroute_active_leg(
                            self.graph, st, closed, at_minute=minute, metric=self.metric
                        )
                        if len(st["reroutes"]) > before:
                            self.fleet_state["reroute_log"].extend(st["reroutes"][before:])
                        if not ok_leg:
                            continue

                remaining: List[str] = st["leg_remaining"]
                if not remaining:
                    if self._service_stops_at_current_node(st, minute):
                        heapq.heappush(self._heap, (minute, PHASE_DEPART, tid))
                    continue

                next_eid = remaining[0]
                edge = self.graph.edges[next_eid]
                if edge.from_node != st["node"] or next_eid in closed:
                    raise ValueError(
                        f"{tid}: invalid or closed edge {next_eid} at {minute:.2f}m"
                    )
                arrival = minute + edge.travel_minutes[period]
                if arrival > self.graph.deadline_minutes + TIME_EPS:
                    msg = f"{tid}: deadline exceeded ({arrival:.2f} > {self.graph.deadline_minutes})"
                    if self.strict_deadline:
                        raise ValueError(msg)
                    st["unserved_stops"] = [
                        s["station_id"] for s in st["stops"][st["stop_index"]:]
                    ]
                    continue

                st["in_transit_edge"] = edge
                st["node"] = edge.to_node
                st["leg_remaining"] = remaining[1:]
                heapq.heappush(self._heap, (arrival, PHASE_ARRIVE, tid))

            if target_minute is not None:
                self.fleet_state["current_minute"] = max(
                    self.fleet_state["current_minute"], target_minute
                )
        except ValueError as err:
            self._error = str(err)

    def advance_to(self, minute: float) -> None:
        target = _validate_nonneg_number(minute, "minute")
        if target < self.current_minute - TIME_EPS:
            raise ValueError(
                f"Cannot advance backwards from {self.current_minute} to {target}"
            )
        self._step_until(target)

    def on_closure(self, event: ClosureEvent | Dict[str, Any]) -> List[Dict[str, Any]]:
        ev = _validate_closure_event(self.graph, event, self.current_minute)
        self._step_until(ev.at_minute)
        if self._error is not None:
            return []
        return apply_closure(
            self.graph,
            ev,
            self.fleet_state,
            metric=self.metric,
            reoptimize_stops_fn=self.reoptimize_stops_fn,
        )

    def run_to_completion(self) -> None:
        self._step_until(None)

    def get_result(self) -> Dict[str, Any]:
        if self._error is not None:
            return {"ok": False, "error": self._error}

        states = self.fleet_state["trucks"]
        stock = self.fleet_state["stock"]
        total_target = sum(s.target for s in self.graph.stations.values())
        unmet = sum(max(0, s.target - stock[s.id]) for s in self.graph.stations.values())
        route_list = list(states.values())
        makespan = max((r["minutes"] for r in route_list), default=0.0)
        total_distance = sum(r["distance_km"] for r in route_list)
        vehicle_minutes = sum(r["minutes"] for r in route_list)
        all_reroutes = [rr for r in route_list for rr in r["reroutes"]]
        finished_all_stops = all(
            r["stop_index"] >= len(r["stops"]) and r["in_transit_edge"] is None
            for r in route_list
        )
        complete = (
            finished_all_stops
            and unmet == 0
            and all(len(r["unserved_stops"]) == 0 and r["load"] == 0 for r in route_list)
            and makespan <= self.graph.deadline_minutes + TIME_EPS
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


def online_reroute_sim(
    case: Dict[str, Any] | RoadGraph,
    solution: Dict[str, Any],
    metric: str = "minutes",
    strict_deadline: bool = False,
    reoptimize_stops_fn: Optional[Callable[[RoadGraph, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """
    Replay driver over OnlineRoutingEngine feeding scheduled case.events sequentially
    while keeping engine.graph.events isolated (no lookahead).
    """
    try:
        base_graph = case if isinstance(case, RoadGraph) else build_graph(case)
        scheduled_events = list(base_graph.events)
        engine = OnlineRoutingEngine(
            base_graph,
            solution,
            metric=metric,
            strict_deadline=strict_deadline,
            reoptimize_stops_fn=reoptimize_stops_fn,
        )
        for ev in scheduled_events:
            engine.on_closure(ev)
        engine.run_to_completion()
        return engine.get_result()
    except ValueError as err:
        return {"ok": False, "error": str(err)}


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
        "day_type": "weekday",
        "distance_model": "weighted_graph",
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

    # 1. A* matches Dijkstra across all node pairs & metrics; argument validation runs first
    _expect_error(lambda: shortest_path(g, "A", "A", metric="invalid"), "invalid metric on u==v")
    _expect_error(lambda: shortest_path(g, "A", "A", period="weekend"), "invalid period on u==v")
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

    # 3. Closure on exact arrival boundary at junction (t = 2.0 when v0 arrives at X at t = 2.0)
    junction_case = json.loads(json.dumps(case))
    junction_case["events"] = [{"at_minute": 2.0, "edge_ids": ["X_D", "D_X"]}]
    res_junc = online_reroute_sim(junction_case, plan_with_edges)
    assert res_junc["ok"] is True
    assert res_junc["metrics"]["complete"] is True
    assert abs(res_junc["metrics"]["makespan_minutes"] - 8.0) <= 1e-6
    assert abs(res_junc["metrics"]["distance_km"] - 4.9) <= 1e-6
    assert res_junc["metrics"]["reroute_count"] == 1
    assert res_junc["executed_solution"]["routes"][0]["stops"][1]["edge_ids"] == ["A_X", "X_C", "C_D"]

    # 4. True streaming OnlineRoutingEngine isolates future case["events"] and handles exact boundary
    engine = OnlineRoutingEngine(case, plan_with_edges)
    assert engine.graph.events == []
    engine.advance_to(2.0)
    assert engine.fleet_state["trucks"]["v0"]["node"] == "X"
    triggered = engine.on_closure({"at_minute": 2.0, "edge_ids": ["X_D", "D_X"]})
    assert len(triggered) == 1
    assert engine.fleet_state["trucks"]["v0"]["leg_remaining"] == ["X_C", "C_D"]
    engine.advance_to(8.0)
    stream_res = engine.get_result()
    assert stream_res["ok"] is True
    assert stream_res["metrics"] == m
    assert stream_res["executed_solution"] == res["executed_solution"]

    # 5. Strict closure event checks in on_closure / apply_closure
    _expect_error(lambda: engine.on_closure({"at_minute": -1.0, "edge_ids": ["X_C"]}), "negative event time")
    _expect_error(lambda: engine.on_closure({"at_minute": 5.0, "edge_ids": ["X_C"]}), "backdated event")
    _expect_error(lambda: engine.on_closure({"at_minute": 180.0, "edge_ids": ["X_C"]}), "event at deadline")
    _expect_error(lambda: engine.on_closure({"at_minute": 190.0, "edge_ids": ["X_C"]}), "event after deadline")
    _expect_error(lambda: engine.on_closure({"at_minute": 8.0, "edge_ids": []}), "empty event edge_ids")
    _expect_error(lambda: engine.on_closure({"at_minute": 8.0, "edge_ids": ["X_C", "X_C"]}), "duplicate event edge_ids")
    _expect_error(lambda: engine.on_closure({"at_minute": 8.0, "edge_ids": ["NO_SUCH_EDGE"]}), "unknown event edge_id")
    _expect_error(
        lambda: apply_closure(g, ClosureEvent(at_minute=-0.5, edge_ids=("X_C",)), init_fleet_state(g, plan_with_edges)),
        "negative ClosureEvent",
    )

    # 6. Unreachable node when all detour edges are closed
    blocked_case = json.loads(json.dumps(case))
    blocked_case["events"].append({"at_minute": 1, "edge_ids": ["X_C", "C_X"]})
    res_blocked = online_reroute_sim(blocked_case, plan_with_edges)
    assert res_blocked["ok"] is True
    assert res_blocked["metrics"]["complete"] is False
    assert res_blocked["per_truck"]["v0"]["unserved_stops"] == ["d"]

    # 7. Partial coordinates disable A* heuristic safely
    partial_case = json.loads(json.dumps(case))
    del partial_case["nodes"][2]["x_km"]
    g_partial = build_graph(partial_case)
    assert g_partial.coords_complete is False
    assert g_partial.min_km_per_euclid == 0.0

    # 8. Multi-station on same node support
    multi_case = json.loads(json.dumps(case))
    multi_case["stations"].append({"id": "a2", "node_id": "A", "available": 0, "target": 0})
    g_multi = build_graph(multi_case)
    assert [s.id for s in g_multi.stations_by_node["A"]] == ["a", "a2"]

    # 9. Strict case.json & solution.json validation
    for field_name in ("version", "distance_model", "day_type", "events"):
        bad = json.loads(json.dumps(case))
        del bad[field_name]
        _expect_error(lambda b=bad: build_graph(b), f"missing {field_name}")

    bad_extra_period = json.loads(json.dumps(case))
    bad_extra_period["edges"][0]["travel_minutes"]["weekend"] = 1.0
    _expect_error(lambda: build_graph(bad_extra_period), "extra travel_minutes period")

    bad_scooters_low = json.loads(json.dumps(case))
    bad_scooters_low["stations"][2]["available"] = 88
    bad_scooters_low["stations"][2]["target"] = 100
    _expect_error(lambda: build_graph(bad_scooters_low), "total scooters < 150")

    bad_no_init_load = json.loads(json.dumps(case))
    del bad_no_init_load["trucks"][0]["initial_load"]
    _expect_error(lambda: build_graph(bad_no_init_load), "missing truck initial_load")

    bad_self = json.loads(json.dumps(case))
    bad_self["edges"].append({
        "id": "A_A", "from": "A", "to": "A", "distance_km": 1.0,
        "travel_minutes": {"morning": 1.0, "daytime": 1.0, "evening": 1.0, "night": 1.0},
    })
    _expect_error(lambda: build_graph(bad_self), "self-loop edge")

    bad_dl = json.loads(json.dumps(case))
    bad_dl["deadline_minutes"] = 181
    _expect_error(lambda: build_graph(bad_dl), "deadline exceeds morning max")

    bad_ev_after = json.loads(json.dumps(case))
    bad_ev_after["events"] = [{"at_minute": 180, "edge_ids": ["X_D"]}]
    _expect_error(lambda: build_graph(bad_ev_after), "event at deadline")

    bad_ev_empty = json.loads(json.dumps(case))
    bad_ev_empty["events"] = [{"at_minute": 1, "edge_ids": []}]
    _expect_error(lambda: build_graph(bad_ev_empty), "empty event edge_ids")

    bad_ev_dup = json.loads(json.dumps(case))
    bad_ev_dup["events"] = [{"at_minute": 1, "edge_ids": ["X_D", "X_D"]}]
    _expect_error(lambda: build_graph(bad_ev_dup), "duplicate event edge_ids")

    bad_bal = json.loads(json.dumps(case))
    bad_bal["stations"][0]["available"] += 1
    _expect_error(lambda: build_graph(bad_bal), "unbalanced scooters")

    bad_trucks = json.loads(json.dumps(case))
    bad_trucks["trucks"] = [bad_trucks["trucks"][0]]
    _expect_error(lambda: build_graph(bad_trucks), "fewer than 2 trucks")

    _expect_error(
        lambda: validate_solution(g, {"routes": [{"truck_id": "v0", "stops": [{"station_id": "a", "pickup": 3.8}]}]}),
        "float pickup",
    )
    _expect_error(
        lambda: validate_solution(g, {"routes": [{"truck_id": "v0", "stops": [{"station_id": "a", "pickup": True}]}]}),
        "bool pickup",
    )
    _expect_error(lambda: validate_solution(g, {"routes": [], "extra": 1}), "extra root key")
    _expect_error(
        lambda: validate_solution(g, {"routes": [{"truck_id": "v0", "stops": [{"station_id": "d", "drop": 0, "edge_ids": ["B_D"]}]}]}),
        "disconnected edge_ids",
    )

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