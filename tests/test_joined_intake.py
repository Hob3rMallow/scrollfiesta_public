"""Exercise the repair handoff without starting any workstation services."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts/first_letters"), str(ROOT / "scripts/assemble")]
import lead_intake as intake
import freeze_joined as freeze


class JoinedIntakeTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.here = Path(folder.name).resolve()
        self.job = self.here / "job.json"
        self.job.write_text(json.dumps({"id": "a", "exp": str(self.here)}))
        self.layout = self.here / "ribbon_layout.json"
        self.layout.write_text('{"composed": true}')
        self.plan = self.here / "plan.json"
        env = patch.dict(os.environ, {"VESUVIUS_RUN_SPEC": str(self.plan)})
        env.start()
        self.addCleanup(env.stop)
        self.pin = {"path": str(self.job), "sha256": hashlib.sha256(self.job.read_bytes()).hexdigest(),
                    "engine": "fixture"}
        self.doc = dict(job_config=str(self.job), review_dir=str(self.here), sheet="fixture", id="a",
                        job_config_sha256=self.pin["sha256"], exp=str(self.here),
                        assembly_pins=dict(local=self.pin["sha256"], dgx="a"*64),
                        engines={"asm_ribbon": self.pin, "joined_sheet_trailfill": self.pin})

    def save(self):
        self.plan.write_text(json.dumps(self.doc))

    def test_plain_layout_unchanged(self):
        self.layout.write_text("{}")
        self.assertIsNone(intake.joined_spec(self.job, self.here, {}))
        (self.here / "piece_grow.json").write_text("{}")
        with self.assertRaises(ValueError):
            intake.joined_spec(self.job, self.here, {})

    def test_joined_requires_plan_and_unchanged_tool(self):
        with self.assertRaises(ValueError):
            intake.joined_spec(self.job, self.here, {})
        self.save()
        source, _plan, tool = intake.joined_spec(self.job, self.here, {})
        self.assertEqual(source, self.plan)
        self.assertEqual(tool["sha256"], self.pin["sha256"])
        self.job.write_text("changed")
        with self.assertRaises(RuntimeError):
            intake.joined_spec(self.job, self.here, {})

    def test_contacts_require_original_grid(self):
        self.doc["registered_patches"] = dict(sha256="0"*64)
        self.save()
        with self.assertRaises(ValueError):
            intake.joined_spec(self.job, self.here, {"renderer": "global_closeup_layers"})
        self.layout.write_text("{}")
        with self.assertRaises(ValueError):
            intake.joined_spec(self.job, self.here, {})

    def test_receipt_checked_before_use(self):
        self.save()
        spec = intake.joined_spec(self.job, self.here, {})
        ready = self.here / "joined_ready.json"
        receipt = dict(engine=self.pin["sha256"], sheet="other", report="r", ledger="l")
        with patch.object(intake.subprocess, "run") as invoke:
            ready.write_text(json.dumps(receipt))
            with self.assertRaises(ValueError):
                intake.joined_inputs(spec, self.here, "src", "report", {})
            receipt["sheet"] = "fixture"
            ready.write_text(json.dumps(receipt))
            self.assertEqual(intake.joined_inputs(spec, self.here, "src", "report", {}), (Path("l"), Path("r")))
            self.assertTrue(invoke.call_args.kwargs["check"])
            spec[1]["registered_patches"] = {"sha256": "f"*64}
            with self.assertRaises(ValueError):
                intake.joined_inputs(spec, self.here, "src", "report", {})

    def test_freeze_qualified_only(self):
        self.save()
        folder = self.here / "assembly"
        folder.mkdir()
        (self.here / "run_layer_assembly.json").write_text(
            json.dumps(dict(stages=[dict(stage="assembly", exit_code=0)])))
        audit = dict(schema="native-original-field-v2", audit_complete=True, source_preserved=True,
                     contact_walk_complete=True, contact_policy="original_boundary_overlap_width_v1",
                     contact_tolerance_vox=4, geometry_qualified=False)
        target = self.here / "new.json"
        stage = folder / "stage7_audit.json"
        stage.write_text(json.dumps(audit))
        with self.assertRaises(ValueError):
            freeze.freeze(self.plan, target)
        self.assertFalse(target.exists())
        audit["geometry_qualified"] = True
        stage.write_text(json.dumps(audit))
        with patch.object(freeze.engine_audit, "resolve", return_value=self.pin):
            freeze.freeze(self.plan, target)
            with self.assertRaises(FileExistsError):
                freeze.freeze(self.plan, target)
        frozen = json.loads(target.read_bytes())
        self.assertTrue(set(freeze.ROLES) <= frozen["engines"].keys())
        self.assertEqual(json.loads(self.plan.read_bytes()), self.doc)
        self.job.write_text("{}")
        with self.assertRaises(ValueError):
            freeze.freeze(self.plan, self.here / "stale.json")


if __name__ == "__main__":
    unittest.main()
