import json
import subprocess
import sys
import unittest

import torch

from cpu_tensor_storage_diff import compare_storage
from cpu_tensor_storage_diff.__main__ import demo


class StorageReportTests(unittest.TestCase):
    def test_views_keep_the_larger_backing_storage(self):
        base = torch.arange(12, dtype=torch.float32)
        report = compare_storage(
            {"base": base, "input alias": base[1:]},
            {"slice": base[2:6], "empty slice": base[3:3]},
        )
        sliced, empty = report["outputs"]
        self.assertEqual(sliced["shape"], (4,))
        self.assertEqual(sliced["logical_bytes"], 16)
        self.assertEqual(sliced["storage_offset_elements"], 2)
        self.assertEqual(sliced["storage_bytes"], 48)
        self.assertEqual(sliced["storage_id"], report["inputs"][0]["storage_id"])
        self.assertEqual(sliced["relation"], "shared with input")
        self.assertEqual(empty["logical_bytes"], 0)
        self.assertEqual(empty["storage_bytes"], 48)
        self.assertEqual(empty["storage_id"], sliced["storage_id"])
        self.assertEqual(
            report["totals"],
            {
                "input_backing_bytes": 48,
                "output_backing_bytes": 48,
                "shared_backing_bytes": 48,
                "new_backing_bytes": 0,
                "combined_backing_bytes": 48,
            },
        )

    def test_demo_deduplicates_copies_and_distinguishes_independent_outputs(self):
        report = demo()
        rows = {row["name"]: row for row in report["outputs"]}
        self.assertEqual(rows["reshape view"]["storage_id"], "S1")
        self.assertEqual(rows["clone of slice"]["storage_id"], "S2")
        self.assertEqual(rows["clone of slice"]["storage_bytes"], 16)
        self.assertEqual(rows["view of clone"]["storage_id"], "S2")
        self.assertEqual(rows["view of clone"]["relation"], "shared with output")
        self.assertEqual(rows["float64 copy"]["dtype"], "float64")
        self.assertEqual(rows["float64 copy"]["storage_bytes"], 32)
        self.assertEqual(rows["float64 copy"]["relation"], "first output")
        self.assertNotEqual(rows["independent A"]["storage_id"], rows["independent B"]["storage_id"])
        self.assertEqual(report["totals"]["new_backing_bytes"], 80)
        self.assertEqual(report["totals"]["combined_backing_bytes"], 128)

    def test_zero_byte_storages_do_not_get_an_identity(self):
        first = torch.empty(0)
        second = torch.empty(0)
        report = compare_storage({"empty": first}, {"alias": first, "other": second})
        for row in report["inputs"] + report["outputs"]:
            self.assertEqual(row["logical_bytes"], 0)
            self.assertEqual(row["storage_bytes"], 0)
            self.assertIsNone(row["storage_id"])
            self.assertEqual(row["relation"], "no backing bytes")
        self.assertEqual(set(report["totals"].values()), {0})

    def test_input_only_storage_is_not_in_output_total(self):
        base = torch.zeros(4, dtype=torch.int16)
        report = compare_storage({"base": base}, {})
        self.assertEqual(report["totals"]["input_backing_bytes"], 8)
        self.assertEqual(report["totals"]["output_backing_bytes"], 0)
        self.assertEqual(report["totals"]["combined_backing_bytes"], 8)

    def test_scalar_and_noop_conversion(self):
        base = torch.tensor(1.0, dtype=torch.float32)
        report = compare_storage(
            {"scalar": base},
            {"same dtype": base.to(torch.float32), "converted": base.to(torch.float64)},
        )
        original = report["inputs"][0]
        same_dtype, converted = report["outputs"]
        self.assertEqual(original["shape"], ())
        self.assertEqual(original["logical_bytes"], 4)
        self.assertEqual(same_dtype["storage_id"], original["storage_id"])
        self.assertNotEqual(converted["storage_id"], original["storage_id"])
        self.assertEqual(report["totals"]["new_backing_bytes"], 8)

    def test_rejects_unsupported_tensors(self):
        for tensor in (torch.empty(1, device="meta"), torch.zeros(4).to_sparse()):
            with self.subTest(device=tensor.device, layout=tensor.layout):
                with self.assertRaisesRegex(ValueError, "dense strided CPU tensor"):
                    compare_storage({}, {"unsupported": tensor})

    def test_cli_json_contains_stable_labels_not_addresses(self):
        completed = subprocess.run(
            [sys.executable, "-m", "cpu_tensor_storage_diff", "--json"],
            check=True,
            capture_output=True,
            text=True,
        )
        # Compare the subprocess's independent allocation against this process's
        # to catch accidental address leaks or other nondeterministic fields.
        self.assertEqual(json.loads(completed.stdout), json.loads(json.dumps(demo())))
        self.assertEqual(
            set(json.loads(completed.stdout)["inputs"][0]),
            {
                "name", "shape", "dtype", "logical_bytes", "storage_bytes",
                "storage_offset_elements", "storage_id", "relation",
            },
        )
        self.assertRegex(completed.stdout, r'"storage_id": "S[1-9][0-9]*"')

    def test_cli_text_has_the_same_totals(self):
        completed = subprocess.run(
            [sys.executable, "-m", "cpu_tensor_storage_diff"],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("New relative to inputs: 80 B | Combined: 128 B", completed.stdout)


if __name__ == "__main__":
    unittest.main()
