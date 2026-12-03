# agent-eval-harness

[English](README.md)

检查智能体的工具调用记录，离线重放一次工具故障，并判断候选版本是否在留出的数据切片上退化。运行环境为 Python 3.11+ 和 Pydantic v2，无需连接模型或 MCP 服务器。

## 架构

```mermaid
flowchart LR
    Messages[Provider messages] --> Trace[Trajectory audit]
    Trace --> Compact[Whole-exchange compaction]
    Tools[Tool schemas and payloads] --> MCP[Contract checks]
    Workflow[Workflow] --> Recorder[Recording proxy]
    Recorder --> Tape[Replay tape]
    Tape --> Replay[Offline replay]
    Faults[Fault rules] --> Replay
    Guards[Budget and circuit breaker] --> Replay
    Verifier[State verifier] --> Repair[Monotonic repair gate]
    Pairs[Paired evaluation records] --> OOD[Leakage and slice gate]
```

轨迹、工具契约和评估记录各有独立的校验入口。基准套件调用公开的 Python API，业务流程和 CI 作业也可以直接使用这些接口。

## 快速开始

在仓库根目录运行 `python -m pip install .`。离线安装时，从本地 wheel 目录提供构建和运行依赖。运行 `aeh benchmark --check` 即可体验内置的完整示例。

```python
from pathlib import Path

from agent_eval_harness import from_openai_messages, verify_trajectory_integrity

messages = [
    {"role": "user", "content": "Read the index."},
    {"role": "assistant", "tool_calls": [
        {"id": "q", "type": "function",
         "function": {"name": "read_index", "arguments": "{}"}}
    ]},
    {"role": "tool", "tool_call_id": "q", "content": "ready"},
]
trace = from_openai_messages("index", messages)
assert verify_trajectory_integrity(trace).passed
Path("trace.jsonl").write_text(trace.model_dump_json() + "\n", encoding="utf-8")
```

## CLI 与输入格式

```sh
aeh verify-trajectory trace.jsonl --json
aeh compact trace.jsonl --out compact.jsonl --max-turns 8 --max-chars 8000
aeh verify-mcp tools.json --invocations calls.jsonl --json
aeh gate --candidate candidate.jsonl --baseline baseline.jsonl --out-md gate.md
aeh benchmark --out-dir benchmark-results --check
```

- **轨迹。** JSONL 的每行可以是原生轨迹，也可以是含 `trajectory_id` 和 `messages` 的对象。`format` 可指定 `openai`、`anthropic` 或 `native`。审计报告的轮次下标从零开始。`--max-tool-output-chars` 设置工具输出的长度告警阈值。压缩始终保留开头的系统轮次和最近的完整交互，因此结果可能超出预算。即使字符限额很小，也会保留完整截断标记。
- **MCP。** 工具声明使用 JSON 数组，或使用含 `tools` 数组的 MCP 列表响应。每条调用记录包含 `tool_name`、`arguments` 和可选的 `response_text`。校验范围包括基础类型及其联合、对象属性、必填字段、额外属性、数组元素、枚举、数值上下界和默认值类型。凭据检查在参数键名、值和响应文本中匹配已支持的模式。
- **门禁。** 每条 JSONL 记录提供 `sample_id`、`group_id`、`slice_name`、数值 `score` 和布尔值 `passed`。可选字段 `latency_ms` 和 `tokens` 也计入清单哈希。基线和候选记录按样本与切片的组合键唯一配对，并要求组别一致。阈值作用于平均得分。有基线时，在切片内及全局分别对样本配对差值做重采样。单独评估候选时，切片区间描述候选均值。Python 接口的 `splits_for_leakage_check` 参数用于检查跨集合的组别泄漏。
- **退出码。** 检查通过返回 `0`，评估失败返回 `1`，输入无效或文件错误返回 `2`。校验命令支持 `--json`。

## 回放与执行保护

```python
from agent_eval_harness import ReplayDriver

tools = {"read": lambda key: key.upper()}
tape = ReplayDriver.record("lookup", tools, lambda p: p.call("read", {"key": "index"}))
report = ReplayDriver.replay(tape, lambda p: p.call("read", {"key": "index"}))
assert report.passed and report.final_output == "INDEX"
```

磁带按顺序保存规范化参数、参数 SHA-256 和工具返回的文本。使用 `to_jsonl()` 和 `ReplayTape.from_jsonl()` 读写磁带。异步流程使用 `arecord`、`areplay` 和 `acall`。每种工具的故障序号从第一次获准执行的调用开始计数。故障注入后磁带停在当前步，等待重试。工作流需要自行识别损坏或截断的文本。已记录的工具异常在回放时以 `RecordedToolError` 抛出。

向回放器传入 `ExecutionBudget` 或 `BudgetTracker` 可限制调用次数。调用方负责向跟踪器提供 token 用量和费用，耗时限额在准入时检查。熔断器按实例统计调用。`with breaker.probe()` 会记录成功、异常和取消。修复流程通过 `MonotonicRepairGate.run` 接收确定性的 `RepairTool` 和校验函数。工具处理状态副本，报告记录保留量检查、评分排序结果和最终提交的状态。

## 离线基准实测

| Scenario | Observed result |
|---|---|
| Trajectory | 6/6 defects (100%), 0 false positives, 6/6 compacted exchanges valid (100%), 1536/14142 payload chars retained (10.86%) |
| MCP | 10 schemas, 12 invocations, 13/13 traps caught (100%), 0 false positives |
| Replay and repair | 3 steps matched, 2/2 faults recovered, circuit CLOSED, loop blocked True, 1 rolled back, 1 committed |
| OOD | 60 pairs, 3 slices, 0.9000 to 0.9250, delta +0.0250 (95% CI +0.0222 to +0.0278), 2/2 controls rejected (100%) |

表格直接取自基准输出。轨迹场景统计消息正文、规范化参数和工具结果的字符数，保留比例的分母为压缩前字符数。OOD 负对照分别引入跨集合组别泄漏和仅发生在对抗切片的退化。置信区间按样本配对差值进行百分位自助法估计。这些数值对应仓库内的合成场景。

安装后运行 `python benchmarks/run_suite.py --check` 可复测。命令写出 `benchmark-results/summary.json` 和 `benchmark-results/summary.md`。检查模式会重新执行套件并比较规范化摘要的哈希。JSON 同时保存重采样参数、清单哈希和各场景的检测计数。

## 许可协议

Apache License 2.0。详见 [LICENSE](LICENSE)。
