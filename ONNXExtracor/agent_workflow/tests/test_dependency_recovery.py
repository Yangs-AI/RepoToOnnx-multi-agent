import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[2]

from repo2paper_1113.agent_workflow import dependency_recovery_agent as dependency
from repo2paper_1113.agent_workflow import export_recovery_agent as shared
from repo2paper_1113.agent_workflow import __main__ as workflow
from openai_codex.generated.v2_all import TurnStatus


class DependencyTests(unittest.TestCase):
    def setUp(self):
        builder = shared.venv.EnvBuilder
        environment_builder = patch.object(shared.venv, "EnvBuilder", side_effect=lambda **kwargs: builder(with_pip=False, system_site_packages=True))
        environment_builder.start()
        self.addCleanup(environment_builder.stop)
        self.temporary = tempfile.TemporaryDirectory(dir=PROJECT_ROOT, prefix="dependency_test_")
        self.base = Path(self.temporary.name).resolve()
        self.assertTrue(self.base.is_relative_to(PROJECT_ROOT))
        self.repo = self.base / "repo"
        self.repo.mkdir()
        self.model_source = "import torch\nclass Net(torch.nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.linear = torch.nn.Linear(3, 2)\n    def forward(self, x):\n        return self.linear(x)\n"
        (self.repo / "model.py").write_text(self.model_source, encoding="utf-8")
        self.environment = patch.dict(os.environ, {"PIP_NO_INDEX": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1"})
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.task = self.base / "result"
        self.report = {
            "repo_path": str(self.repo), "status": "ready",
            "evidence_records": {"source:model.py:1:2": {"file_path": "model.py", "start_line": 1, "end_line": 2, "source": "class Net:\n    pass"}},
            "decision": {"status": "ready", "target_agent": "dependency_recovery", "reason": "仅有模型线索",
                         "candidate_assessments": [], "evidence_ids": ["source:model.py:1:2"], "known_gaps": ["缺少导出入口"]}
        }
        script = f"""import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, {str(self.repo)!r})
from model import Net
torch.manual_seed(7)
model = Net().eval()
x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
with torch.no_grad():
    reference = model(x)
output = Path({str(self.task / 'model.onnx')!r})
torch.onnx.export(model, (x,), str(output), input_names=['x'], output_names=['y'], opset_version=17, dynamo=False)
samples = {{}}
for index in range(10):
    case_input = x + index
    with torch.no_grad():
        case_output = model(case_input)
    samples[f'case{{index}}:input:x'] = case_input.numpy()
    samples[f'case{{index}}:output:y'] = case_output.numpy()
np.savez(output.with_suffix('.validation.npz'), **samples)
"""
        self.result = {
            "status": "ready", "reason": "构造基础入口", "command": [sys.executable, str(self.task / "recovered_export.py")],
            "working_directory": str(self.repo), "expected_onnx_path": str(self.task / "model.onnx"),
            "generated_script": script, "dependencies": [], "changes": ["生成入口"], "known_gaps": []
        }

    def tearDown(self):
        self.temporary.cleanup()

    def run_mocked(self, replies, runner=dependency.run_dependency_recovery):
        with patch.object(shared, "Codex") as client:
            thread = client.return_value.__enter__.return_value.thread_start.return_value
            thread.id = "test_dependency_thread"
            responses = []
            for reply in replies:
                responses.append(SimpleNamespace(final_response=reply, status=TurnStatus.completed, items=[]))
            thread.run.side_effect = responses
            report = runner(self.report, self.task, max_attempts=len(replies))
            options = client.return_value.__enter__.return_value.thread_start.call_args.kwargs
            self.assertIn("模型及依赖恢复 Agent", options["developer_instructions"])
            self.assertNotIn("Agent1 已发现至少一条", options["developer_instructions"])
            self.assertEqual(options["sandbox"], shared.Sandbox.read_only)
            return report

    def test_no_export_candidate_needed(self):
        report = self.run_mocked([json.dumps(self.result)])
        self.assertEqual(report["target_agent"], "dependency_recovery")
        self.assertEqual(report["status"], "succeeded")
        self.assertIn("source:model.py:1:2", report["evidence_records"])
        self.assertEqual((self.task / "recovered_export.py").read_text(encoding="utf-8"), self.result["generated_script"])
        self.assertTrue((self.task / "model.onnx").exists())
        self.assertTrue((self.task / "model.dag.json").exists())
        self.assertEqual(report["execution"]["dag"]["dag_path"], str(self.task / "model.dag.json"))
        self.assertEqual((self.repo / "model.py").read_text(encoding="utf-8"), self.model_source)
        self.assertEqual(report["execution"]["verification"]["numerical_comparison"], "passed")

    def test_multiple_samples_and_invalid_sample_sets(self):
        import numpy as np
        from repo2paper_1113.agent_workflow.onnx_validation import validate_onnx

        report = self.run_mocked([json.dumps(self.result)])
        verification = report["execution"]["verification"]
        self.assertEqual(verification["sample_count"], 10)
        self.assertEqual(len(verification["cases"]), 10)
        sample_path = self.task / "model.validation.npz"
        with np.load(sample_path) as archive:
            samples = {key: archive[key] for key in archive.files}
        samples["case2:output:y"] = samples["case2:output:y"] + 1
        np.savez(sample_path, **samples)
        with self.assertRaisesRegex(AssertionError, "case2"):
            validate_onnx(self.task / "model.onnx")
        samples["case2:input:x"] = samples["case0:input:x"]
        np.savez(sample_path, **samples)
        with self.assertRaisesRegex(ValueError, "输入完全重复"):
            validate_onnx(self.task / "model.onnx")
        np.savez(sample_path, **{key: value for key, value in samples.items() if not key.startswith("case9:")})
        with self.assertRaisesRegex(ValueError, "至少需要十组"):
            validate_onnx(self.task / "model.onnx")

    def test_model_error_propagates_and_report_marks_failed(self):
        with patch.object(shared, "Codex") as client:
            thread = client.return_value.__enter__.return_value.thread_start.return_value
            thread.id = "failed_thread"
            thread.run.side_effect = RuntimeError("model unavailable")
            with self.assertRaisesRegex(RuntimeError, "model unavailable"):
                dependency.run_dependency_recovery(self.report, self.task)
            thread.run.assert_called_once()
        saved = json.loads((self.task / "recovery_report.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["status"], "failed")

    def test_numerical_error_is_repaired_in_same_agent(self):
        broken = dict(self.result, generated_script=self.result["generated_script"].replace("case_output.numpy()", "case_output.numpy() + 1"))
        report = self.run_mocked([json.dumps(broken), json.dumps(self.result)])
        self.assertEqual(report["status"], "succeeded")
        self.assertIn("validation 失败", report["attempts"][0]["execution_error"])
        self.assertEqual(report["execution"]["verification"]["numerical_comparison"], "passed")
        self.assertEqual([step["stage"] for step in report["attempts"][0]["execution"]["steps"]], ["install", "export", "validation"])
        self.assertEqual([step["stage"] for step in report["attempts"][1]["execution"]["steps"]], ["export", "validation", "dag"])

    def test_host_errors_do_not_request_agent_retry(self):
        original_write = Path.write_text
        for failure, error_type in [("launch", OSError), ("log", PermissionError), ("json", json.JSONDecodeError)]:
            with self.subTest(failure=failure):
                task = self.base / failure
                plan = dict(self.result, command=[sys.executable, str(task / "recovered_export.py")], expected_onnx_path=str(task / "model.onnx"))

                def write_text(path, *args, **kwargs):
                    if failure == "log" and path.suffix == ".log":
                        raise PermissionError("cannot write log")
                    return original_write(path, *args, **kwargs)

                with patch.object(shared, "Codex") as client, patch.object(shared.subprocess, "run") as run, patch.object(Path, "write_text", write_text):
                    thread = client.return_value.__enter__.return_value.thread_start.return_value
                    thread.id = "host-error-test"
                    thread.run.return_value = SimpleNamespace(final_response=json.dumps(plan), items=[])
                    if failure == "launch":
                        run.side_effect = OSError("cannot start process")
                    else:
                        run.return_value = SimpleNamespace(returncode=0, stdout="invalid JSON", stderr="")
                    with self.assertRaises(error_type):
                        dependency.run_dependency_recovery(self.report, task)
                    thread.run.assert_called_once()
                saved = json.loads((task / "recovery_report.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["status"], "failed")
                self.assertNotIn("execution_error", saved["attempts"][0])

    def test_unsuccessful_install_is_not_cached(self):
        with patch.object(shared.subprocess, "run") as run:
            run.side_effect = [
                SimpleNamespace(returncode=1, stdout="", stderr="installation failed"),
                SimpleNamespace(returncode=0, stdout="installed", stderr=""),
                SimpleNamespace(returncode=0, stdout="exported", stderr=""),
                SimpleNamespace(returncode=0, stdout='{"numerical_comparison": "passed"}', stderr=""),
                SimpleNamespace(returncode=0, stdout='{"dag_path": "model.dag.json"}', stderr=""),
            ]
            report = self.run_mocked([json.dumps(self.result), json.dumps(self.result)])
        self.assertEqual(report["status"], "succeeded")
        self.assertEqual(report["attempts"][0]["execution"]["steps"][0]["stage"], "install")
        self.assertEqual(report["attempts"][1]["execution"]["steps"][0]["stage"], "install")

    def test_no_output_does_not_reuse_previous_artifact(self):
        broken = dict(self.result, generated_script=self.result["generated_script"].replace("case_output.numpy()", "case_output.numpy() + 1"))
        empty = dict(self.result, generated_script="pass\n")
        with self.assertRaisesRegex(RuntimeError, "修复次数上限"):
            self.run_mocked([json.dumps(broken), json.dumps(empty)])
        self.assertFalse((self.task / "model.onnx").exists())
        self.assertFalse((self.task / "model.validation.npz").exists())
        saved = json.loads((self.task / "recovery_report.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["status"], "failed")

    def test_export_error_can_be_reported_blocked(self):
        broken = dict(self.result, generated_script="raise RuntimeError('unsupported model')\n")
        blocked = dict(self.result, status="blocked", command=[], dependencies=[], working_directory=None, expected_onnx_path=None, generated_script=None, changes=[], known_gaps=["不支持的算子"])
        report = self.run_mocked([json.dumps(broken), json.dumps(blocked)])
        self.assertEqual(report["status"], "blocked")
        self.assertIn("export 失败", report["attempts"][0]["execution_error"])

    def test_missing_reference_is_rejected(self):
        broken = dict(self.result, generated_script=self.result["generated_script"].split("np.savez")[0])
        with self.assertRaisesRegex(RuntimeError, "修复次数上限"):
            self.run_mocked([json.dumps(broken)])
        saved = json.loads((self.task / "recovery_report.json").read_text(encoding="utf-8"))
        self.assertIn("validation 失败", saved["attempts"][0]["execution_error"])

    def test_retry(self):
        report = self.run_mocked(["invalid", json.dumps(self.result)])
        self.assertEqual(len(report["attempts"]), 2)
        self.assertIn("validation_error", report["attempts"][0])

    def test_missing_dependency_is_installed_then_exported(self):
        wheelhouse = self.base / "wheelhouse"
        wheelhouse.mkdir()
        package = "agent_workflow_fixture_dependency"
        info = package + "-1.0.dist-info/"
        with zipfile.ZipFile(wheelhouse / (package + "-1.0-py3-none-any.whl"), "w") as wheel:
            wheel.writestr(package + "/__init__.py", "def adjust(x):\n    return x\n")
            wheel.writestr(info + "METADATA", "Metadata-Version: 2.1\nName: agent-workflow-fixture-dependency\nVersion: 1.0\n")
            wheel.writestr(info + "WHEEL", "Wheel-Version: 1.0\nGenerator: workflow-test\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
            wheel.writestr(info + "RECORD", "")
        script = "from agent_workflow_fixture_dependency import adjust\n" + self.result["generated_script"].replace("reference = model(x)", "reference = model(adjust(x))")
        first = dict(self.result, generated_script=script)
        unavailable = dict(first, dependencies=["agent-workflow-fixture-dependency==9.0"])
        fixed = dict(first, dependencies=["agent-workflow-fixture-dependency==1.0"])
        with patch.dict(os.environ, {"PIP_FIND_LINKS": str(wheelhouse)}):
            report = self.run_mocked([json.dumps(first), json.dumps(unavailable), json.dumps(fixed)])
        self.assertEqual(report["status"], "succeeded")
        self.assertIn("export 失败", report["attempts"][0]["execution_error"])
        self.assertIn("install 失败", report["attempts"][1]["execution_error"])
        install_log = Path(report["execution"]["steps"][0]["log_path"]).read_text(encoding="utf-8")
        self.assertIn("Successfully installed", install_log)
        self.assertEqual(report["execution"]["verification"]["numerical_comparison"], "passed")

    def test_blocked(self):
        result = dict(self.result, status="blocked", command=[], working_directory=None, expected_onnx_path=None, generated_script=None, changes=[], known_gaps=["必要配置缺失"])
        report = self.run_mocked([json.dumps(result)])
        self.assertEqual(report["status"], "blocked")
        self.assertFalse((self.task / "recovered_export.py").exists())

    def test_blocked_with_plan_does_not_execute_or_write_script(self):
        result = dict(self.result, status="blocked", dependencies=["torch"], known_gaps=["缺少必要配置"])
        with patch.object(shared, "execute_plan") as execute:
            report = self.run_mocked([json.dumps(result)])
            execute.assert_not_called()
        self.assertEqual(report["status"], "blocked")
        self.assertFalse((self.task / "recovered_export.py").exists())

    def test_agent1_dispatches_to_agent3_only(self):
        with patch.object(workflow, "run_scout", return_value=self.report):
            with patch.object(dependency, "run_dependency_recovery", return_value={"status": "ready", "result": self.result}) as agent3:
                with patch.object(shared, "run_recovery") as agent2:
                    result = workflow.run_workflow(self.repo)
                    self.assertEqual(result["stage"], "recovery")
                    agent3.assert_called_once()
                    agent2.assert_not_called()

    def test_shared_loop_preserves_agent2_route(self):
        (self.repo / "export.py").write_text("import torch\ntorch.onnx.export(model, x, 'model.onnx')\n", encoding="utf-8")
        candidate = "export_call:export.py:2:0"
        decision = dict(self.report["decision"], target_agent="existing_export_recovery", evidence_ids=[candidate], candidate_assessments=[{
            "candidate_id": candidate, "candidate_role": "project_export", "model_trace_status": "partial", "entry_trace_status": "partial"
        }])
        report = dict(self.report, decision=decision)
        with patch.object(shared, "Codex") as client:
            thread = client.return_value.__enter__.return_value.thread_start.return_value
            thread.id = "test_existing_route"
            thread.run.return_value = SimpleNamespace(final_response=json.dumps(self.result), status=TurnStatus.completed, items=[])
            result = shared.run_recovery(report, self.task)
            self.assertEqual(result["target_agent"], "existing_export_recovery")
            self.assertEqual(result["status"], "succeeded")
            instructions = client.return_value.__enter__.return_value.thread_start.call_args.kwargs["developer_instructions"]
            self.assertIn("已有 ONNX 导出方案恢复 Agent", instructions)
            self.assertNotIn("你是模型及依赖恢复 Agent", instructions)

    def test_public_entry_dispatches_to_agent2(self):
        from repo2paper_1113.agent_workflow.__main__ import run_workflow
        report = dict(self.report, decision=dict(self.report["decision"], target_agent="existing_export_recovery"))
        with patch.object(workflow, "run_scout", return_value=report):
            with patch.object(shared, "run_recovery", return_value={"status": "ready", "result": self.result}) as agent2:
                with patch.object(dependency, "run_dependency_recovery") as agent3:
                    result = run_workflow(str(self.repo))
                    agent2.assert_called_once()
                    agent3.assert_not_called()
                    self.assertEqual(result["stage"], "recovery")
                    self.assertEqual(result["recovery_report"]["result"], self.result)

    def test_public_entry_stops_when_scout_blocked(self):
        from repo2paper_1113.agent_workflow.__main__ import run_workflow
        report = dict(self.report, status="blocked")
        with patch.object(workflow, "run_scout", return_value=report):
            with patch.object(shared, "run_recovery") as agent2:
                with patch.object(dependency, "run_dependency_recovery") as agent3:
                    result = run_workflow(self.repo)
                    agent2.assert_not_called()
                    agent3.assert_not_called()
                    self.assertEqual(result["status"], "blocked")
                    self.assertIsNone(result["recovery_report"])

    def test_report_directory_is_fixed(self):
        with patch.object(workflow, "run_scout", return_value=dict(self.report, status="blocked")) as first:
            workflow.run_workflow(self.repo)
            output_path = first.call_args.args[1].resolve()
            self.assertEqual(output_path.parent, (workflow.PROJECT_ROOT.parent / "test_output").resolve())


if __name__ == "__main__":
    unittest.main()
