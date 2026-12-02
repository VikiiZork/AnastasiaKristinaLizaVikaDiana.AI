# AnastasiaKristinaLizaVikaDiana.AI
ITAI Hackathon - Smart Rebalancing and Routing of Shared Scooters


## Routing & Dynamic Re-routing (`routing.py`)

### Interfaces
- `build_graph(case: dict) -> RoadGraph`: parses and strictly validates `case.json` (unique IDs, graph connectivity, all 4 periods, positive finite weights, events).
- `shortest_path(graph, start_node, goal_node, period=None, closed_edges=None, metric="minutes") -> PathResult | None`: A* search with admissible Euclidean lower-bound heuristic (automatically falls back to Dijkstra/UCS if any node lacks coordinates) and exact lexicographic tie-breaking.
- `precompute_station_paths(graph, period=None, closed_edges=None, metric="minutes")`: precomputes station-to-station paths for a fixed closure snapshot (do not reuse across closure updates).
- `attach_edge_ids(graph, solution, closed_edges=None, metric="minutes") -> dict`: attaches explicit `edge_ids` per leg for full-solution evaluation.
- `init_fleet_state(graph, solution)` / `apply_closure(graph, event, fleet_state)`: online event-driven interface for dynamic road closures.
- `online_reroute_sim(case, solution, metric="minutes") -> dict`: replay simulator without lookahead on future events, outputting metrics and `executed_solution` with actual traversed `edge_ids`.

### Known Limitation (Local Re-routing vs. Full Re-optimization)
When a road closure blocks a planned leg, `apply_closure` and `online_reroute_sim` perform **local A* path re-routing** from the truck's current node to its current target station; they do not re-order remaining future stops unless a custom `reoptimize_stops_fn` callback is provided.
