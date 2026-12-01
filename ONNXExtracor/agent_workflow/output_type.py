from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CandidateAssessment(BaseModel):

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    candidate_id: str = Field(min_length=1)
    candidate_role: Literal["project_export", "example", "test", "generated_artifact", "third_party", "unknown"]
    model_trace_status: Literal["complete", "partial", "missing", "not_applicable"]
    entry_trace_status: Literal["complete", "partial", "missing", "not_applicable"]

class RouteDecision(BaseModel):# 保存agent1的选择，决定下一步去向

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    status: Literal["ready", "blocked"]
    target_agent: Literal["existing_export_recovery", "dependency_recovery"] | None
    reason: str = Field(min_length=1)
    candidate_assessments: list[CandidateAssessment] # 列表里面的每一个元素必须符合上述结构
    evidence_ids: list[str]
    known_gaps: list[str]

    @model_validator(mode="after")
    def check_decision(self):
        if self.status == "ready" and self.target_agent is None:
            raise ValueError("status 为 ready 时，必须指定 target_agent")

        if self.status == "blocked" and not self.known_gaps:
            raise ValueError("status 为 blocked 时，必须在 known_gaps 中说明阻塞问题")

        if self.target_agent == "existing_export_recovery" and not self.candidate_assessments:
            raise ValueError("交给已有导出方案恢复 Agent 时，必须提供候选评估")

        for assessment in self.candidate_assessments:
            if assessment.candidate_id not in self.evidence_ids:
                raise ValueError(
                    f"候选编号必须包含在 evidence_ids 中：{assessment.candidate_id}"
                )

        return self



class RecoveryResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["ready", "blocked"]
    reason: str = Field(min_length=1)
    command: list[str]
    dependencies: list[str]
    working_directory: str | None
    expected_onnx_path: str | None
    generated_script: str | None
    changes: list[str]
    known_gaps: list[str]

    @model_validator(mode="after")
    def check_result(self):
        if self.status == "ready":
            if not self.command or not self.working_directory or not self.expected_onnx_path:
                raise ValueError("ready 必须提供运行命令、工作目录和预期 ONNX 路径")
        elif not self.known_gaps:
            raise ValueError("blocked 必须说明尚未解决的阻塞问题")
        return self
    