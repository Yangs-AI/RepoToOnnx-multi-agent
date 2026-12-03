import argparse
from datetime import datetime
from pathlib import Path

from . import dependency_recovery_agent, export_recovery_agent
from .scout_agent import PROJECT_ROOT, run_scout


def main():
    parser = argparse.ArgumentParser(description="输入目标项目路径，自动侦察、恢复、导出并验证 ONNX。")
    parser.add_argument("repo_path", help="待分析的本地项目目录")
    args = parser.parse_args()
    result = run_workflow(args.repo_path)


    display_result(result)
def run_workflow(repo_path: str | Path):
    repo_path = Path(repo_path).resolve()
    if not repo_path.is_dir():
        raise ValueError("待分析项目不存在或不是目录")
    output_root = PROJECT_ROOT.parent / "test_output"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_path = output_root / f"scout_{timestamp}.json"


    report = run_scout(repo_path, output_path) #agent1开始执行任务


    result = {
        "status": report["status"],
        "stage": "scout",
        "scout_report_path": str(output_path),
        "scout_report": report,
        "recovery_report_path": None,
        "recovery_report": None
    }
    if report["status"] != "ready":
        return result
    task_dir = output_path.with_suffix("")
    if report["decision"]["target_agent"] == "existing_export_recovery":
        recovery_report = export_recovery_agent.run_recovery(report, task_dir)
    else:
        recovery_report = dependency_recovery_agent.run_dependency_recovery(report, task_dir)
    result["status"] = recovery_report["status"]
    result["stage"] = "recovery"
    result["recovery_report_path"] = str(task_dir / "recovery_report.json")
    result["recovery_report"] = recovery_report
    return result



def display_result(result):
    """终端仅显示任务摘要，完整调查记录保留在报告文件中。"""
    decision = result["scout_report"]["decision"]
    recovery_report = result["recovery_report"]
    if recovery_report is None:
        details = decision
        print("\n侦察结束：暂时无法确定恢复路线（blocked）")
    else:
        details = recovery_report["result"]
        if result["status"] == "succeeded":
            verification = recovery_report["execution"]["verification"]
            print(f"\n导出成功（succeeded），ONNX 结构检查及 {verification['sample_count']} 组不同输入的数值一致性检查通过。")
            print(f"验证范围：{verification['scope']}")
            print(f"DAG 路径：{recovery_report['execution']['dag']['dag_path']}")
        else:
            print("\n恢复阶段阻塞（blocked），尚未完成可执行方案。")

    if decision["target_agent"]:
        print(f"恢复路线：{decision['target_agent']}")
    print(f"处理说明：{details['reason']}")
    print(f"侦察报告：{result['scout_report_path']}")
    if result["recovery_report_path"]:
        print(f"恢复报告：{result['recovery_report_path']}")
        if details["generated_script"]:
            script_path = Path(result["recovery_report_path"]).parent / "recovered_export.py"
            print(f"生成脚本：{script_path}")
        elif result["status"] == "succeeded":
            print("导出入口：复用原项目入口，执行命令见恢复报告。")
        if details["expected_onnx_path"]:
            print(f"ONNX 路径：{details['expected_onnx_path']}")



if __name__ == "__main__":
    main()
