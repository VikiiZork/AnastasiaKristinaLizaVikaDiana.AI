from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from routing import build_graph, load_case, online_reroute_sim


def _load_module_from_path(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _find_benchmark_module(benchmark_path: Optional[Path]) -> Any:
    candidates: List[Path] = []
    if benchmark_path is not None:
        candidates.append(benchmark_path)
    else:
        candidates.extend([
            Path("benchmarks_v2/benchmark.py"),
            Path("benchmarks/benchmark.py"),
            Path("benchmark.py"),
        ])
    for cand in candidates:
        if cand.exists():
            return _load_module_from_path("official_benchmark", cand)
    return None


def _get_solver(solver_name: str, benchmark_mod: Any) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    if solver_name == "custom":
        import solver  # type: ignore

        if hasattr(solver, "solve"):
            return solver.solve
        if hasattr(solver, "solve_case"):
            return solver.solve_case
        raise AttributeError("solver.py must expose solve(case) or solve_case(case)")
    if solver_name == "greedy":
        if benchmark_mod is None:
            raise FileNotFoundError(
                "benchmark.py not found. Pass --benchmark path/to/benchmark.py"
            )
        return benchmark_mod.greedy
    raise ValueError(f"Unknown solver: {solver_name}")


def _format_reroutes_for_visualizer(reroutes: List[Dict[str, Any]]) -> Dict[str, Any]:
    formatted = []
    for r in reroutes:
        formatted.append({
            "at_minute": r["at_minute"],
            "truck_id": r["truck_id"],
            "node_id": r["node_id"],
            "station_id": r["station_id"],
            "closed_edge_ids": r["closed_edge_ids"],
            "old_edge_ids": r.get("old_remaining_edges", r.get("old_edge_ids", [])),
            "new_edge_ids": r["new_edge_ids"],
        })
    return {"reroutes": formatted}


def _print_report(
    case: Dict[str, Any],
    solution: Dict[str, Any],
    sim_res: Dict[str, Any],
    eval_res: Optional[Dict[str, Any]],
) -> None:
    print("=" * 64)
    print(f"CASE: {case['id']} | period={case['period']} | deadline={case['deadline_minutes']} min")
    print("=" * 64)

    print("\n1. ALLOCATION PLAN (van -> stations):")
    routes = solution.get("routes", [])
    if not routes:
        print("  (empty plan)")
    for r in routes:
        zones = [s["station_id"] for s in r.get("stops", [])]
        print(f"  {r['truck_id']} -> {' -> '.join(zones) if zones else 'idle'}")

    print("\n2. ROUTE SHEETS:")
    edges_by_id = {e["id"]: e for e in case["edges"]}
    period = case["period"]
    for t in case["trucks"]:
        tid = t["id"]
        st = sim_res["per_truck"][tid]
        print(
            f"  [{tid}] start={t['start_node_id']} | "
            f"time={st['minutes']:.2f} min | dist={st['distance_km']:.2f} km | "
            f"final_load={st['final_load']}"
        )
        route_stops = next((r["stops"] for r in routes if r["truck_id"] == tid), [])
        for idx, stop in enumerate(route_stops):
            eids = stop.get("edge_ids", [])
            leg_min = sum(edges_by_id[eid]["travel_minutes"][period] for eid in eids)
            leg_km = sum(edges_by_id[eid]["distance_km"] for eid in eids)
            actions = []
            if stop.get("drop", 0) > 0:
                actions.append(f"drop={stop['drop']}")
            if stop.get("pickup", 0) > 0:
                actions.append(f"pickup={stop['pickup']}")
            act_str = ", ".join(actions) if actions else "no-op"
            path_str = " -> ".join(eids) if eids else "(stay at node)"
            print(
                f"    {idx + 1}. {stop['station_id']} ({act_str}) | "
                f"edges: {path_str} | {leg_min:.2f} min, {leg_km:.2f} km"
            )
        for rr in st["reroutes"]:
            print(
                f"    [REROUTE @ {rr['at_minute']:.1f}m at {rr['node_id']}] "
                f"blocked={rr['closed_edge_ids']} -> new={rr['new_edge_ids']}"
            )

    m = sim_res["metrics"]
    print("\n3. METRICS (routing.OnlineRoutingEngine):")
    print(f"  complete         : {m['complete']}")
    print(f"  makespan_minutes : {m['makespan_minutes']:.2f} min")
    print(f"  distance_km      : {m['distance_km']:.2f} km")
    print(f"  unmet_target     : {m['unmet_target']}")
    print(f"  reroute_count    : {m['reroute_count']}")

    if eval_res is not None:
        print("\n4. OFFICIAL BENCHMARK.PY CHECK:")
        print(f"  complete         : {eval_res['complete']}")
        print(f"  makespan_minutes : {eval_res['makespan_minutes']:.2f} min")
        print(f"  distance_km      : {eval_res['distance_km']:.2f} km")
        print(f"  unmet_target     : {eval_res['unmet_target']}")
    else:
        print("\n4. OFFICIAL BENCHMARK.PY CHECK: skipped (benchmark.py not found)")
    print("=" * 64)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run solver + routing.py online sim and export JSONs for vizualizator.html"
    )
    parser.add_argument("case", type=Path, help="Path to input case JSON")
    parser.add_argument(
        "--solver",
        choices=("custom", "greedy"),
        default="greedy",
        help="Use 'custom' (solver.py) or 'greedy' (benchmark.py baseline)",
    )
    parser.add_argument(
        "--metric",
        choices=("minutes", "distance_km"),
        default="minutes",
        help="Routing metric for A* in routing.py",
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=None,
        help="Path to benchmarks_v2/benchmark.py",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("demo_outputs"),
        help="Directory to write <case_id>.solution.json and <case_id>.reroutes.json",
    )
    args = parser.parse_args()

    case = load_case(args.case)
    graph = build_graph(case)
    benchmark_mod = _find_benchmark_module(args.benchmark)

    solve_fn = _get_solver(args.solver, benchmark_mod)
    raw_solution = solve_fn(case)

    # Execute through OnlineRoutingEngine to attach explicit edge_ids and collect reroute logs
    sim_res = online_reroute_sim(graph, raw_solution, metric=args.metric)
    if not sim_res.get("ok"):
        print(f"[ERROR] Simulation failed: {sim_res.get('error')}", file=sys.stderr)
        return 1

    final_solution = sim_res["executed_solution"]
    reroute_log = _format_reroutes_for_visualizer(sim_res["reroutes"])

    eval_res = None
    if benchmark_mod is not None:
        eval_res = benchmark_mod.evaluate(case, final_solution)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    case_id = case["id"]
    sol_path = args.out_dir / f"{case_id}.solution.json"
    reroute_path = args.out_dir / f"{case_id}.reroutes.json"

    sol_path.write_text(
        json.dumps(final_solution, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    reroute_path.write_text(
        json.dumps(reroute_log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    _print_report(case, final_solution, sim_res, eval_res)
    print(f"Saved for vizualizator.html:\n  Solution : {sol_path}\n  Reroutes : {reroute_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
