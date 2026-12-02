# Repository to ONNX and DAG

输入本地 PyTorch 项目路径，通过三个职责不同的 Agent 调查模型实现、恢复导出入口，生成 ONNX并执行结构与数值验证。
项目目标是提取原实现的模型计算图。
## 工作流程

1 输入本地项目路径
Agent1：侦察项目，选择模型目标及恢复路线

2 agent3分支：恢复模型、真实依赖及导出
  agent2分支：恢复已有 ONNX 导出方案

3 将ONNX 结构检查与至少十组输入的数值比较

Agent2 和 Agent3 是并列分支，每次由 Agent1 的决定选择其中一个。路由由 Python 程序执行。python程序负责保存生成的脚本、安装依赖、执行模型、验证。若执行失败，会在当前恢复会话中反馈错误，默认最多进行三次方案尝试。

当前使用 openai-codex，模型选用 gpt-6-astra。
## 环境准备

当前在 Windows、PowerShell、Python 3.11 的 Conda 环境中测试。
在仓库根目录执行：

conda create -n repo_to_onnx python=3.11

conda activate repo_to_onnx

python -m pip install -r requirements.txt

准备好可用的 Codex 命令行程序，并在当前用户下完成登录：

codex login

运行环境需要能够访问模型服务和所需的包源。

恢复过程会在当前 Python 环境安装目标项目依赖，建议使用独立环境。不同目标项目的依赖可能存在版本冲突。

## 运行

在包含 `repo2paper_1113` 文件夹的仓库根目录执行：

python -m repo2paper_1113.agent_workflow "待测试路径"

执行阶段会运行项目代码及生成的导出脚本。

## 输出

输出默认位于仓库根目录的 `test_output`：

如：

test_output/

├── scout_执行时间.json

└── scout_执行时间/

    ├── recovery_report.json
    
    ├── recovered_export.py

    ├── install_1.log
  
    ├── export_1.log
  
    ├── validation_1.log
  
    ├── 模型名称.onnx
  
    ├── 模型名称.validation.npz
    
输出文件说明：

scout_执行时间.json：侦察决定、调查记录与源码证据。

recovery_report.json：恢复方案、执行记录、验证结果及最终状态。

recovered_export.py：生成的包装入口；直接复用原入口时可能没有此文件。

install_N.log：依赖安装日志。

export_N.log：导出日志。

validation_N.log：ONNX 结构及数值验证日志。

*.onnx：导出的模型。

*.onnx.data：部分导出方式生成的外部张量数据

*.validation.npz：验证输入及原 PyTorch 模型参考输出。

日志中的 N 表示恢复方案的尝试次数
## 状态含义

ready：当前阶段具备转交或执行尝试条件
blocked：agent 判断存在无法继续解决的缺口，原因记录在报告中。
succeeded：恢复阶段已完成 ONNX 导出、验证
failed：流程因异常或达到重试上限而失败。

侦察报告和恢复方案中的 `ready` 是阶段状态。判断最终结果时，应查看恢复报告最外层的 `status` 与 `execution`。

## 验证方式与范围

生成脚本使用同一 PyTorch 模型实例、相同参数，保存至少十组不同输入及对应参考输出。

python程序检查 ONNX 结构，再通过 ONNX Runtime CPU 执行相同输入，逐元素比较输出。

比较容差：

相对容差 = 0.0001
绝对容差 = 0.00001，

计算方法：
若|经过本流程得到的onnx值-原pytorch值|<=0.0001+0.00001*原pytorch值，则视为通过了本次验证
