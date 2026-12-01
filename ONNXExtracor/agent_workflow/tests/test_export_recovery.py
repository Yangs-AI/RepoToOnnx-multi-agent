import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

from repo2paper_1113.agent_workflow.output_type import RecoveryResult, RouteDecision


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=PROJECT_ROOT, prefix="recovery_test_")
        self.base = Path(self.temporary.name).resolve()
        self.assertTrue(self.base.is_relative_to(PROJECT_ROOT))
        self.repo = self.base / "repo"
        self.task = self.base / "task"
        self.repo.mkdir()
        self.task.mkdir()
        self.entry = self.repo / "export.py"
        self.entry.write_text("pass\n", encoding="utf-8")

    def tearDown(self):
        self.temporary.cleanup()

    def plan(self, code=None):
        entry = self.entry if code is None else self.task / "recovered_export.py"
        return RecoveryResult(
            status="ready", reason="使用已找到的原实现", command=[sys.executable, entry.as_posix()],
            working_directory=str(self.repo), expected_onnx_path=str(self.task / "model.onnx"),
            generated_script=code, dependencies=[], changes=[] if code is None else ["补充入口"], known_gaps=[]
        )

    def test_blocked_can_keep_recovery_fields(self):
        data = self.plan("pass\n").model_dump()
        data.update(status="blocked", dependencies=["torch"], known_gaps=["缺少必要配置"])
        result = RecoveryResult.model_validate(data)
        self.assertEqual(result.command, data["command"])
        self.assertEqual(result.dependencies, ["torch"])
        self.assertEqual(result.generated_script, "pass\n")
        self.assertEqual(result.changes, ["补充入口"])
        data["known_gaps"] = []
        with self.assertRaises(ValueError):
            RecoveryResult.model_validate(data)

    def test_blocked_can_keep_target_but_requires_gaps(self):
        data = dict(status="blocked", target_agent="dependency_recovery", reason="缺少必要配置", candidate_assessments=[], evidence_ids=[], known_gaps=["缺少必要配置"])
        self.assertEqual(RouteDecision.model_validate(data).target_agent, "dependency_recovery")
        data["known_gaps"] = []
        with self.assertRaises(ValueError):
            RouteDecision.model_validate(data)

    def test_partial_trace_and_missing_config_allow_handoff(self):
        candidate = "export_call:export.py:10:4"
        decision = RouteDecision(
            status="ready", target_agent="existing_export_recovery", reason="已定位导出函数及配置目录",
            candidate_assessments=[{"candidate_id": candidate, "candidate_role": "project_export", "model_trace_status": "partial", "entry_trace_status": "partial"}],
            evidence_ids=[candidate], known_gaps=["启动参数和配置尚待恢复"]
        )
        self.assertEqual(decision.target_agent, "existing_export_recovery")

if __name__ == "__main__":
    unittest.main()
