# AnastasiaKristinaLizaVikaDiana.AI
ITAI Hackathon - Smart Rebalancing and Routing of Shared Scooters

## Routing & Dynamic Re-routing (`routing.py`)

### Public Interfaces
- `build_graph(case: dict) -> RoadGraph`: parses and strictly validates `case.json` against the v2 benchmark specification (version, `distance_model`, `day_type`, period deadline limits, unique IDs, no self-loops, all 4 periods, positive finite weights, scooter conservation/range `150..200`, truck rules, and closure events).
  - Note: use `graph.stations_by_node[node_id]` (returns `list[Station]`) instead of `graph.station_by_node`, as multiple stations may share a single node.
- `shortest_path(graph, start_node, goal_node, period=None, closed_edges=None, metric="minutes") -> PathResult | None`: A* search with an admissible Euclidean lower-bound heuristic (automatically falls back to Dijkstra/UCS if any node lacks coordinates) and exact lexicographic tie-breaking.
- `precompute_station_paths(graph, period=None, closed_edges=None, metric="minutes")`: precomputes station-to-station paths for a fixed closure snapshot (do not reuse the returned matrix after road closures change).
- `attach_edge_ids(graph, solution, closed_edges=None, metric="minutes") -> dict`: attaches explicit `edge_ids` per leg for full-solution evaluation.
- `validate_solution(graph, solution, check_edge_connectivity=True) -> None`: strictly validates `solution.json` schema, integer pickup/drop amounts, and `edge_ids` walk connectivity.
- `OnlineRoutingEngine(case, solution, metric="minutes", strict_deadline=False, reoptimize_stops_fn=None)`: stateful two-phase streaming engine for true online execution (isolates `graph.events = []` so no future closures can be read ahead):
  - `engine.advance_to(minute)`: advances simulation to `minute`. Completes all arrivals and station services (`PHASE_ARRIVE`) with `t <= minute`, while holding departures (`PHASE_DEPART`) at exact boundary `t` pending so closures arriving at `t` take priority before entering the next road.
  - `engine.on_closure(event)`: validates and applies a closure event (`0 <= at_minute < deadline_minutes`, non-empty unique `edge_ids`, not earlier than `current_minute`), triggering local A* re-routing (or `reoptimize_stops_fn`).
  - `engine.run_to_completion()`: finishes all remaining trips and deliveries.
  - `engine.get_result()`: returns metrics (`complete`, `makespan_minutes`, `distance_km`, `unmet_target`, `reroute_count`, etc.), `executed_solution` with actual traversed `edge_ids`, and per-truck traces.
- `online_reroute_sim(case, solution, metric="minutes") -> dict`: replay driver over `OnlineRoutingEngine` feeding scheduled `case.events` sequentially without lookahead.

### Known Limitation (Local Re-routing vs. Full Re-optimization)
When a road closure blocks a planned leg, `OnlineRoutingEngine` / `apply_closure` perform **local A* path re-routing** from the truck's current node to its current target station; they do not re-order remaining future stops unless a custom `reoptimize_stops_fn` callback is provided.
