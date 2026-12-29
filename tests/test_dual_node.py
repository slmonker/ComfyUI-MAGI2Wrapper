"""Exercise both ComfyUI node IDs, immutable loader state and paired workflows."""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import nodes
from backend.weights import Swap
import test_workflows


class DualNodeTests(unittest.TestCase):
    def test_node_preserves_loader_and_session(self):
        standard = nodes.NODE_CLASS_MAPPINGS["MAGI2Sampler"]
        dual = nodes.NODE_CLASS_MAPPINGS["MAGI2DualPrefetchSampler"]
        self.assertEqual(standard.INPUT_TYPES(), dual.INPUT_TYPES())
        self.assertEqual(standard.RETURN_TYPES, dual.RETURN_TYPES)
        self.assertIsNot(standard, dual)
        for enabled in (False, True):
            model = (Path("mock"), Swap(prefetch=enabled), [], object())
            marker = object()
            with patch.object(standard, "run", return_value=marker) as run:
                value = dual().run(model, None, 848, 480, 5., 12.5, 16, 42, first_frame=marker)
                self.assertIs(value, marker)
                passed = run.call_args.args[0]
                self.assertFalse(model[1].dual_prefetch)
                self.assertTrue(passed[1].dual_prefetch)
                self.assertEqual(passed[1].prefetch, enabled)
                self.assertIs(passed[2], model[2])
                self.assertIs(passed[3], model[3])
                self.assertIs(run.call_args.kwargs["first_frame"], marker)

    def test_graph_matches_api(self):
        def load(name):
            return json.loads((ROOT / "dual_workflows" / name).read_text(encoding="utf8"))

        for mode in ("T2V", "I2V"):
            api = load(mode + "_api.json")
            self.assertEqual(api["4"]["class_type"], "MAGI2DualPrefetchSampler")
            self.assertTrue(api["1"]["inputs"]["prefetch"])
            test_workflows.WorkflowTests().check_pair(
                load(mode + ".json"), api, mode.lower(), "INT4-ConvRot")
