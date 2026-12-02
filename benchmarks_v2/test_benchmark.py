"""Check the graph evaluator, hand-worked routes, and generated corpus."""

import copy
import hashlib
from pathlib import Path
import tempfile
import unittest

from benchmark import ROOT, PERIODS, RoadGraph, evaluate, read_json, validate_case
from generate import edge_cases, generate, make_case, plan, reference_case, stop


class GraphEvaluatorTests(unittest.TestCase):
    def test_reference_answers(self):
        for case, solution, expected in edge_cases():
            with self.subTest(case=case["id"]):
                result = evaluate(case, solution)
                for key, value in expected.items():
                    if isinstance(value, float):
                        self.assertAlmostEqual(result[key], value)
                    else:
                        self.assertEqual(result[key], value)

    def test_detour_and_actual_traversal_times(self):
        case, routes, _ = next(ref for ref in edge_cases() if ref[0]["id"] == "edge_closure_detour")
        result = evaluate(case, routes)
        first, second = result["routes"]
        self.assertEqual(first["edge_ids"], ["A_X", "X_C", "C_D"])
        self.assertEqual(first["reroutes"][0]["at_minute"], 2)
        self.assertEqual(first["traversals"][-1]["arrive_minute"], 8)
        self.assertEqual(second["minutes"], 3)
        self.assertEqual(result["vehicle_minutes"], 11)
        self.assertEqual(result["makespan_minutes"], 8)
        self.assertEqual(first["load"], 0)
        self.assertEqual(result["final_stock"]["d"], 150)

    def test_rejects_submitted_path_into_closed_road(self):
        routes = plan([stop("a", pickup=6), stop("d", drop=6, edge_ids=["A_X", "X_D"])])
        with self.assertRaisesRegex(ValueError, "closed edge"):
            evaluate(reference_case("closed", closure=2), routes)

    def test_unreachable_stop_keeps_load_and_marks_incomplete(self):
        case = reference_case("unreachable", closure=1)
        case["events"][0]["edge_ids"].append("X_C")
        result = evaluate(case, plan([stop("a", pickup=6), stop("d", drop=6)]))
        self.assertFalse(result["complete"])
        self.assertEqual(result["unmet_target"], 6)
        self.assertEqual(result["routes"][0]["load"], 6)
        self.assertEqual(result["routes"][0]["unserved_stops"], ["d"])

    def test_stock_is_replayed_in_time_order(self):
        case = reference_case("shared")
        # Give two starting vans competing routes where the first van listed arrives second.
        case["stations"][0]["available"] = 144
        case["stations"][2]["available"] = 6
        moves = plan([stop("d", pickup=1), stop("b", drop=1)],
                     [stop("d", pickup=6), stop("b", drop=6)])
        with self.assertRaisesRegex(ValueError, r"v0: insufficient stock"):
            evaluate(case, moves)

    def test_van_starts_empty_and_enforces_capacity(self):
        with self.assertRaisesRegex(ValueError, "insufficient stock or load"):
            evaluate(reference_case("empty"), plan([stop("a", drop=1)]))
        with self.assertRaisesRegex(ValueError, "capacity"):
            evaluate(reference_case("capacity", a=11), plan([stop("a", pickup=11)]))

    def test_arrival_after_period_deadline_is_invalid(self):
        case = reference_case("late", closure=1)
        case["deadline_minutes"] = 7
        with self.assertRaisesRegex(ValueError, "deadline"):
            evaluate(case, plan([stop("a", pickup=6), stop("d", drop=6)]))

    def test_travel_uses_period_weights(self):
        case = reference_case("weights")
        self.assertEqual(RoadGraph(case).path("A", "D")[0], ("A_X", "X_D"))
        case["period"] = "evening"
        self.assertEqual(RoadGraph(case).path("A", "D")[0], ("A_X", "X_C", "C_D"))

    def test_invalid_case_constraints(self):
        case = reference_case("invalid")
        for key, value in (("capacity", 8), ("initial_load", 1), ("start_node_id", "Z")):
            with self.subTest(key=key):
                changed = copy.deepcopy(case)
                changed["trucks"][0][key] = value
                with self.assertRaises(ValueError):
                    validate_case(changed)


class GeneratorTests(unittest.TestCase):
    def test_generation_is_deterministic(self):
        self.assertEqual(make_case("hard", "night", 34), make_case("hard", "night", 34))
        self.assertNotEqual(make_case("hard", "night", 34), make_case("hard", "night", 35))

    def test_published_corpus_and_checksums(self):
        manifest = read_json(ROOT / "manifest.json")
        self.assertEqual(manifest["version"], 2)
        self.assertEqual(manifest["total_cases"], 1000)
        paths = {path.relative_to(ROOT).as_posix() for path in (ROOT / "cases").glob("*.json")}
        self.assertEqual(paths, {entry["file"] for entry in manifest["cases"]})
        self.assertEqual(len(manifest["cases"]), len(paths))
        for entry in manifest["cases"]:
            with self.subTest(case=entry["id"]):
                path = ROOT / entry["file"]
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), entry["sha256"])
                case = read_json(path)
                validate_case(case)
                if case["difficulty"] != "edge":
                    self.assertTrue(case["events"])
                    self.assertTrue(any(len(set(e["travel_minutes"].values())) > 1 for e in case["edges"]))

    def test_custom_generation_has_all_periods_and_no_mix(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            generate(output, seeds=[777])
            manifest = read_json(output / "manifest.json")
            self.assertEqual(manifest["total_cases"], 21)
            self.assertEqual({entry["period"] for entry in manifest["cases"]}, set(PERIODS))
            with self.assertRaisesRegex(ValueError, "outside the requested suite"):
                generate(output, count=9)


if __name__ == "__main__":
    unittest.main()
