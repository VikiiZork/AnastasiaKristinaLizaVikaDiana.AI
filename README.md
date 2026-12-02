# AnastasiaKristinaLizaVikaDiana.AI
ITAI Hackathon - Smart Rebalancing and Routing of Shared Scooters

## Requirements
- Python 3.9+ (standard library only; no `numpy` or third-party packages required for `routing.py` and `reopt.py`).

## Routing & Dynamic Re-routing (`routing.py`, `reopt.py`)

### Public Interfaces
- `build_graph(case: dict) -> RoadGraph`: parses and strictly validates `case.json` against the v2 benchmark specification (version, `distance_model`, `day_type`, period deadline limits, unique IDs, no self-loops, all 4 periods, positive finite weights, scooter conservation/range `150..200`, truck rules, and closure events).
  - Note: use `graph.stations_by_node[node_id]` (returns `list[Station]`) instead of `graph.station_by_node`, as multiple stations may share a single node.
- `shortest_path(graph, start_node, goal_node, period=None, closed_edges=None, metric="minutes") -> PathResult | None`: A* search with an admissible Euclidean lower-bound heuristic (automatically falls back to Dijkstra/UCS if any node lacks coordinates) and exact lexicographic tie-breaking.
- `precompute_station_paths(graph, period=None, closed_edges=None, metric="minutes")`: precomputes station-to-station paths for a fixed closure snapshot (do not reuse the returned matrix after road closures change).
- `attach_edge_ids(graph, solution, closed_edges=None, metric="minutes") -> dict`: attaches explicit `edge_ids` per leg for a static `closed_edges` snapshot.
  - **Warning:** `attach_edge_ids(graph, sol)` without `closed_edges` does not account for future closures in `case.events`. For cases with road closures, pass the solution through `online_reroute_sim` and export `result["executed_solution"]` for official evaluation:
    ```python
    res = online_reroute_sim(case, sol)
    # Feed res["executed_solution"] into benchmarks_v2/benchmark.py evaluate
    ```
- `validate_solution(graph, solution, check_edge_connectivity=True) -> None`: strictly validates `solution.json` schema, integer pickup/drop amounts, and `edge_ids` walk connectivity.
- `OnlineRoutingEngine(case, solution, metric="minutes", strict_deadline=False, reoptimize_stops_fn=None)`: stateful two-phase streaming engine for true online execution (isolates `graph.events = []` so no future closures can be read ahead):
  - `engine.advance_to(minute)`: advances simulation to `minute`. Completes all arrivals and station services (`PHASE_ARRIVE`) with `t <= minute`, while holding departures (`PHASE_DEPART`) at exact boundary `t` pending so closures arriving at `t` take priority before entering the next road.
  - `engine.on_closure(event)`: validates and applies a closure event (`0 <= at_minute < deadline_minutes`, non-empty unique `edge_ids`, not earlier than `current_minute`), triggering re-routing (or `reoptimize_stops_fn`).
  - `engine.run_to_completion()`: finishes all remaining trips and deliveries.
  - `engine.get_result()`: returns a result dictionary with the following structure:
    ```python
    {
        "ok": True,
        "metrics": {
            "unmet_target": int,
            "target_coverage": float,
            "makespan_minutes": float,
            "distance_km": float,
            "vehicle_minutes": float,
            "reroute_count": int,
            "complete": bool,
        },
        "executed_solution": {"routes": [...]},  # ready for benchmark.py evaluate
        "reroutes": [...],
        "per_truck": {...},
    }
    ```
    Note: metrics such as `complete`, `distance_km`, and `makespan_minutes` are inside `result["metrics"]` (not at the top level).
- `online_reroute_sim(case, solution, metric="minutes", reoptimize_stops_fn=None) -> dict`: replay driver over `OnlineRoutingEngine` feeding scheduled `case.events` sequentially without lookahead.

### Online Stop Reordering (`reopt.py`)
`reopt.py` provides `make_reorder_fn(max_stops=6, metric="minutes")` to be passed as `reoptimize_stops_fn`:
```python
from routing import online_reroute_sim
from reopt import make_reorder_fn

res = online_reroute_sim(case, sol, reoptimize_stops_fn=make_reorder_fn())
# Save res["executed_solution"] and verify via:
# python3 benchmarks_v2/benchmark.py evaluate <case.json> <executed_solution.json>
