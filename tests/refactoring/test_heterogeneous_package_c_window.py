"""The interruption and its cost stay visible even without any Vsearch measurement."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.audit_package_c_window import verify_prefix


DOC = Path(__file__).resolve().parents[2] / "docs" / "heterogeneous_compression" / "package_c"


class TrainingWindow(unittest.TestCase):
    def test_published_html_and_memory_readings_match_the_interrupted_run(self):
        source = (DOC / "first-window.json").read_text(encoding="utf-8").encode("utf-8")
        data = json.loads(source)
        html = (DOC / "first-window.html").read_text(encoding="utf-8")
        self.assertEqual(json.loads(html.split('id="snapshot" type="application/json">')[1].split('</script>')[0]), data)
        self.assertNotIn("__SNAPSHOT__", html)
        readings = json.loads((DOC / "admission.json").read_text(encoding="utf-8"))
        self.assertEqual(readings["first_window_sha"], hashlib.sha256(source).hexdigest())
        self.assertEqual(readings["initial_clock_sha"], data["interrupted"]["clock_sha"])
        self.assertEqual(readings["repetitions_launched"], 0)
        self.assertEqual(readings["permitted_total_sgd"] - data["spent"]["training_sgd"],
                         readings["remaining_unspent_sgd"])
        samples = readings["samples"]
        self.assertEqual(len(samples), 108)
        self.assertGreater(samples[0][0], data["interrupted"]["since_start"])
        self.assertLess(samples[-1][0], readings["deadline_elapsed_s"])
        self.assertTrue(all(b[0] > a[0] for a, b in zip(samples, samples[1:])))
        self.assertTrue(all(0 < free < readings["gate_free_ram_min"] for _, free in samples))

    def test_receipt_is_bound_to_study_and_charges_the_interruption_once(self):
        record = json.loads((DOC / "first-window.json").read_text(encoding="utf-8"))
        finished, stop = record["baseline"], record["interrupted"]
        self.assertEqual(finished["study_sha"], stop["study_sha"])
        self.assertEqual(finished["sgd_sha"], "2e80d4199038f742859d09e4dd44fa91f7df0056a95c01e6df933a55c75ffdeb")
        self.assertEqual(record["baseline_hashes"]["result.json"],
                         "fae7f89296139ea0918bfdc446e5a1d182721ac188ffc4908b3624b71ec3844b")
        self.assertEqual(finished["seed"], 31001)
        self.assertEqual(finished["tape"], record["tapes"]["31001"])
        self.assertEqual(len(set(record["tapes"].values())), 3)
        self.assertEqual(finished["updates"], 80 * 313)
        self.assertEqual(stop["steps"], 65 * 313 + 76)
        self.assertEqual(record["spent"]["training_sgd"], finished["updates"] + stop["steps"])
        self.assertEqual(record["spent"]["training_sgd"], 45461)
        self.assertEqual(record["spent"]["exports"], 0)
        self.assertEqual(record["spent"]["Vsearch"], 0)
        self.assertEqual(record["spent"]["Vreport"], 0)
        profile = json.loads((DOC / "protocol.json").read_text(encoding="utf-8"))
        self.assertEqual(profile["maxima"]["total_sgd"] + stop["steps"], 166941)

    def test_stop_matches_ram_threshold_and_plot(self):
        data = json.loads((DOC / "first-window.json").read_text(encoding="utf-8"))
        stop = data["interrupted"]
        self.assertEqual(stop["job"], "31002/train")
        self.assertLess(stop["ram_free"], stop["limit"])
        self.assertGreaterEqual(stop["vram_free"], 2 * 2**30)
        for k, item in data["trajectories"].items():
            line = item["timeline"]
            self.assertEqual(len(line), (item["samples"] + 9) // 10)
            self.assertLessEqual(item["max_gap"], 2)
            self.assertTrue(all(b[0] > a[0] for a, b in zip(line, line[1:])))
            self.assertTrue(all(ram >= stop["limit"] for _, ram in line[:-1]))
            if k == "31002":
                self.assertEqual(line[-1], [round(stop["since_start"], 3), stop["ram_free"]])
            else:
                self.assertGreaterEqual(line[-1][1], stop["limit"])

    def test_step_pairs_are_not_inferred_from_the_last_event(self):
        samples = [["sgd_attempted", 1, 0.1], ["sgd_completed", 1, 0.2]]
        with TemporaryDirectory() as folder:
            ledger = Path(folder) / "steps.jsonl"

            def parse(rows):
                ledger.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                return verify_prefix(ledger)

            self.assertEqual(parse(samples), (1, 0, 0.2))
            for bad in (samples[:1], samples[1:], samples * 2, samples + [["epoch_completed", 1, .3]],
                        samples + [["sgd_attempted", 2, .15]], [["sgd_attempted", 2, .1]]):
                with self.assertRaises(ValueError):
                    parse(bad)
