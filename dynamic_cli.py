from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from routing import OnlineRoutingEngine, build_graph, load_case
from run_demo import (
    _find_benchmark_module,
    _format_reroutes_for_visualizer,
    _get_solver,
)


def _reverse_edge_id(graph: Any, edge_id: str) -> Optional[str]:
    edge = graph.edges[edge_id]
    for cand in graph.out_edges.get(edge.to_node, []):
        if cand.to_node == edge.from_node:
            return cand.id
    return None


def _upcoming_edges(engine: OnlineRoutingEngine) -> List[Tuple[str, str, str]]:
    """Return list of (edge_id, truck_id, target_station_id) ahead of active trucks."""
    closed: Set[str] = engine.fleet_state["closed_edges"]
    seen: Set[str] = set()
    options: List[Tuple[str, str, str]] = []
    for tid in sorted(engine.fleet_state["trucks"]):
        st = engine.fleet_state["trucks"][tid]
        if st["stop_index"] >= len(st["stops"]) or st["unserved_stops"]:
            continue
        rem = st["leg_remaining"] or []
        target_sid = st["stops"][st["stop_index"]]["station_id"]
        for eid in rem:
            if eid not in closed and eid not in seen:
                seen.add(eid)
                options.append((eid, tid, target_sid))
    return options


def _print_status(engine: OnlineRoutingEngine) -> None:
    print(f"\n--- Simulation time: {engine.current_minute:.1f} / {engine.graph.deadline_minutes:.0f} min ---")
    closed = sorted(engine.fleet_state["closed_edges"])
    print(f"Closed edges: {closed if closed else 'none'}")
    for tid in sorted(engine.fleet_state["trucks"]):
        st = engine.fleet_state["trucks"][tid]
        transit = f"on {st['in_transit_edge'].id}" if st["in_transit_edge"] else "at node"
        if st["stop_index"] < len(st["stops"]):
            nxt = st["stops"][st["stop_index"]]["station_id"]
            rem = st["leg_remaining"] or []
            status = f"target={nxt}, upcoming={rem}"
        else:
            status = "finished"
        print(
            f"  {tid}: node={st['node']} ({transit}), load={st['load']}/10, "
            f"dist={st['distance_km']:.2f} km | {status}"
        )


def _all_finished(engine: OnlineRoutingEngine) -> bool:
    for st in engine.fleet_state["trucks"].values():
        if st["in_transit_edge"] is not None:
            return False
        if st["stop_index"] < len(st["stops"]) and not st["unserved_stops"]:
            return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Interactive CLI for live real-time road blocking demo (OnlineRoutingEngine)"
    )
    parser.add_argument("case", type=Path, help="Path to case JSON")
    parser.add_argument("--solver", choices=("custom", "greedy"), default="greedy")
    parser.add_argument("--metric", choices=("minutes", "distance_km"), default="minutes")
    parser.add_argument("--benchmark", type=Path, default=None)
    parser.add_argument("--step", type=float, default=1.0, help="Minutes per Enter step")
    parser.add_argument("--out-dir", type=Path, default=Path("demo_outputs"))
    args = parser.parse_args()

    case = load_case(args.case)
    graph = build_graph(case)
    benchmark_mod = _find_benchmark_module(args.benchmark)
    solve_fn = _get_solver(args.solver, benchmark_mod)

    # Solver creates initial plan; OnlineRoutingEngine hides scheduled future events
    initial_solution = solve_fn(case)
    engine = OnlineRoutingEngine(graph, initial_solution, metric=args.metric)
    manual_events: List[Dict[str, Any]] = []

    print("=" * 64)
    print(f"LIVE DYNAMIC RE-PLANNING DEMO | Case: {case['id']} ({case['period']})")
    print("Commands:")
    print(f"  [Enter]  - advance simulation by +{args.step:g} min")
    print("  b        - BLOCK a road right now (simulate sudden accident/repair)")
    print("  f        - run to completion and export JSON files for vizualizator.html")
    print("  q        - quit")
    print("=" * 64)

    while not _all_finished(engine):
        _print_status(engine)
        cmd = input("\nCommand ([Enter] / b / f / q): ").strip().lower()

        if cmd == "q":
            return 0
        if cmd == "f":
            engine.run_to_completion()
            break
        if cmd == "b":
            if engine.current_minute >= graph.deadline_minutes - 1e-6:
                print("Cannot inject closure: deadline already reached.")
                continue
            opts = _upcoming_edges(engine)
            if opts:
                print("\nUpcoming edges ahead of active trucks (pick a number or type edge_id):")
                for idx, (eid, tid, sid) in enumerate(opts[:10], start=1):
                    e = graph.edges[eid]
                    print(f"  {idx}) {eid} ({e.from_node}->{e.to_node}) - ahead of {tid} toward {sid}")
            else:
                print("\nNo upcoming edges ahead (press Enter once to advance time), or type edge_id manually:")

            choice = input("Number or edge_id (Enter to cancel): ").strip()
            if not choice:
                continue
            if choice.isdigit() and 1 <= int(choice) <= len(opts[:10]):
                chosen = opts[int(choice) - 1][0]
            else:
                chosen = choice

            if chosen not in graph.edges:
                print(f"[!] Unknown edge_id: {chosen}")
                continue
            if chosen in engine.fleet_state["closed_edges"]:
                print(f"[!] Edge {chosen} is already closed.")
                continue

            to_close = [chosen]
            rev = _reverse_edge_id(graph, chosen)
            if rev and rev not in engine.fleet_state["closed_edges"]:
                to_close.append(rev)

            reroutes = engine.on_closure({"at_minute": engine.current_minute, "edge_ids": to_close})
            manual_events.append({
                "at_minute": round(max(0.01, engine.current_minute), 4),
                "edge_ids": to_close,
            })

            print(f"\n[CLOSURE @ {engine.current_minute:.1f} min] Blocked edges: {to_close}")
            if reroutes:
                for rr in reroutes:
                    print(
                        f"  -> {rr['truck_id']} rerouted at node {rr['node_id']} "
                        f"toward {rr['station_id']}:\n"
                        f"     old remaining : {rr['old_remaining_edges']}\n"
                        f"     new detour    : {rr['new_edge_ids']}"
                    )
            else:
                print("  -> No active leg affected (no reroute needed).")
            continue

        next_t = min(engine.current_minute + args.step, graph.deadline_minutes)
        engine.advance_to(next_t)
        if next_t >= graph.deadline_minutes - 1e-6 and not _all_finished(engine):
            engine.run_to_completion()
            break

    res = engine.get_result()
    print("\n" + "=" * 64)
    if not res.get("ok"):
        print(f"[ERROR] {res.get('error')}")
        return 1

    m = res["metrics"]
    print("LIVE SIMULATION SUMMARY:")
    print(f"  complete         : {m['complete']}")
    print(f"  makespan_minutes : {m['makespan_minutes']:.2f} min")
    print(f"  distance_km      : {m['distance_km']:.2f} km")
    print(f"  reroute_count    : {m['reroute_count']}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    case_id = case["id"]
    dynamic_case = copy.deepcopy(case)
    dynamic_case["events"] = manual_events

    case_path = args.out_dir / f"{case_id}.dynamic.case.json"
    sol_path = args.out_dir / f"{case_id}.dynamic.solution.json"
    rer_path = args.out_dir / f"{case_id}.dynamic.reroutes.json"

    case_path.write_text(
        json.dumps(dynamic_case, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    sol_path.write_text(
        json.dumps(res["executed_solution"], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    rer_path.write_text(
        json.dumps(_format_reroutes_for_visualizer(res["reroutes"]), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    if benchmark_mod is not None:
        ev_res = benchmark_mod.evaluate(dynamic_case, res["executed_solution"])
        print("\nOFFICIAL BENCHMARK.PY CHECK (on injected closures):")
        print(f"  complete         : {ev_res['complete']}")
        print(f"  makespan_minutes : {ev_res['makespan_minutes']:.2f} min")
        print(f"  distance_km      : {ev_res['distance_km']:.2f} km")

    print(f"\nSaved for vizualizator.html:")
    print(f"  Case     : {case_path}")
    print(f"  Solution : {sol_path}")
    print(f"  Reroutes : {rer_path}")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
