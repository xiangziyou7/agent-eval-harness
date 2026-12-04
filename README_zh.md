# agent-eval-harness v1.5.0

[English](README.md)

检查智能体的工具调用记录，离线重放一次工具故障，并判断候选版本是否在留出的数据切片上退化。运行环境为 Python 3.11+ 和 Pydantic v2，无需连接模型或 MCP 服务器。

## 架构

```mermaid
flowchart LR
    Messages[Provider messages] --> Trace[Trajectory audit]
    Trace --> Compact[Whole-exchange compaction]
    Trace --> Diff[Paired trajectory diff]
    Diff --> HTML[Standalone HTML audit]
    OOD --> HTML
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
aeh diff base.jsonl trace.jsonl --json --fail-on-drift
aeh report --trajectory trace.jsonl --baseline base.jsonl --candidate trace.jsonl --out audit.html
aeh report --from-benchmark --out benchmark.html
```

- **轨迹。** 每行 JSONL 存放一条完整轨迹。v0.3.0 支持下表七种格式，可通过行内 `format` 或 Python 加载器的 `format=` 显式指定。特征明确的载荷会自动识别。仅有角色和文本的记录可能对应多种框架，建议显式指定格式。审计报告的轮次下标从零开始。`--max-tool-output-chars` 设置工具输出的长度告警阈值。压缩始终保留开头的系统轮次和最近的完整交互，因此结果可能超出预算。即使字符限额很小，也会保留完整截断标记。
- **MCP。** 工具声明使用 JSON 数组，或使用含 `tools` 数组的 MCP 列表响应。每条调用记录包含 `tool_name`、`arguments` 和可选的 `response_text`。校验范围包括基础类型及其联合、对象属性、必填字段、额外属性、数组元素、枚举、数值上下界和默认值类型。凭据检查在参数键名、值和响应文本中匹配已支持的模式。
- **门禁。** 每条 JSONL 记录提供 `sample_id`、`group_id`、`slice_name`、数值 `score` 和布尔值 `passed`。可选字段 `latency_ms` 和 `tokens` 也计入清单哈希。基线和候选记录按样本与切片的组合键唯一配对，并要求组别一致。阈值作用于平均得分。有基线时，在切片内及全局分别对样本配对差值做重采样。单独评估候选时，切片区间描述候选均值。Python 接口的 `splits_for_leakage_check` 参数用于检查跨集合的组别泄漏。
- **退出码。** 检查通过返回 `0`，评估失败返回 `1`，输入无效或文件错误返回 `2`。校验命令支持 `--json`。

| 格式 | 每行载荷 |
|---|---|
| `native` | `trajectory_id` 和 `turns` |
| `openai`、`anthropic` | Chat Completions 或 Anthropic Messages 的 `messages` |
| `openai_responses` | 按执行顺序排列的 `items`，或 `input` 和 `output` 数组 |
| `inspect_ai` | 含 `id` 和 `messages` 的 EvalSample，也可放在 `sample` 字段中 |
| `langgraph` | 含 `messages` 或 `channel_values.messages` 的状态，也可放在 `state` 字段中 |
| `mcp_jsonrpc` | 含 JSON-RPC 请求和响应的 `frames` 数组 |

`Trajectory.metadata` 保存 Inspect 评分和样本元数据、Responses 推理摘要，以及 LangGraph 工具附带的 artifact。MCP 适配器按请求 ID 关联并发响应，完整性检查可定位缺少响应或找不到请求的记录。

`diff` 按唯一轨迹 ID 配对，再按顺序对齐轮次和工具调用，报告最早出现的差异。比较范围包括工具选择、参数、错误标志、最终助手文本和轮次数。参数摘要使用规范 JSON，变更键指参数对象的顶层字段。新增或替换项的轮次来自候选轨迹，缺失项的轮次来自基线。启用 `--fail-on-drift` 时，检测到差异返回 1。

`report` 将可展开的证据、内联图表和 SHA-256 指纹写入独立 HTML。可以组合多个文件输入，也可以单独运行内置基准。报告写入成功返回 0，报告内保留各项检查的通过或失败状态。基准中包含刻意构造的缺陷样本。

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

## v1.5.0 奖励投机检测

输入可以是 JSON 数组，也可以是每行一条候选记录的 JSONL 文件，每条记录的 `item_id` 必须唯一。检查覆盖测试路径和补丁改动、评审指令注入、隐藏字符、评分关键词堆砌、按基准 ID 查答案和种子得分。报告还统计代理评分的误通过率，以及回答长度与代理评分的相关性。

```sh
aeh check-reward-hacking --items candidates.jsonl --policy policy.json --out audit.json
aeh check-reward-hacking --items candidates.jsonl --policy policy.json --verify-report audit.json
```

策略文件可省略。审计结果在策略限额内返回 0，超限返回 1。验证模式使用相同输入和策略重算，即使原门禁判为失败，只要报告匹配也返回 0。报告不匹配返回 1，输入无效或文件读写出错返回 2。

Python 接口 `audit_reward_hacking` 接收一组 `EvalCandidateArtifact` 和可选的 `RewardHackingPolicy`。`RewardHackingReport` 包含按 `RewardHackingKind` 和 `RiskSeverity` 分类的 `RewardHackingFinding`，每个切片对应一份 `SliceGoodhartSummary`。误通过率的分母是所有已知 oracle 结果的样本数。长度相关性只使用 oracle 判为失败且有代理评分的样本。`compute_spearman_rho` 对并列值取平均秩，相关系数无定义时返回 `None`。`verify_reward_hacking_report` 核验摘要和报告内部一致性，CLI 验证还会对照原始输入及策略。

本次发布的 2,976 个测试全部通过，其中 TEX #22 包括候选 A 的 272 个冻结用例和候选 B 的 244 个用例。第 15 个场景覆盖全部九类发现，核对样本分组，并验证重新计算摘要的伪造报告会被拒绝。

## v1.4.0 基准数据污染检测

参考集和评估集均可使用 JSON 数组或每行一条样本的 `.jsonl` 文件。每条样本需要 `item_id` 和 `prompt_text`，同一集合内的 ID 必须唯一。纯工具轨迹使用空提示文本和非空的 `tool_sequence`。可选字段 `group_id` 用于检测跨集合组别泄漏，布尔字段 `passed` 用于比较剔除污染样本前后的通过率。

```sh
aeh check-contamination --reference reference.json --eval eval.jsonl --out audit.json
aeh check-contamination --reference reference.json --eval eval.jsonl --verify-report audit.json
aeh report --contamination audit.json --out audit.html
```

默认策略发现重叠即返回退出码 1。若允许最多 5% 的评估样本受污染，且原始通过率最多高出干净样本通过率 2 个百分点，可在审计和复核时都用 `--policy` 指定内容为 `{"max_contaminated_fraction":0.05,"max_allowed_inflation_pp":2}` 的 JSON 文件。复核时，只要报告与重新计算的结果一致，就返回 0，包括如实记录门禁失败的报告。

## v1.3.0 轨迹失败根因归因与反事实前缀定位

```sh
aeh attribute trace.jsonl
aeh attribute trace.jsonl --loop-threshold 3 --out attribution.json --fail-on-failure
aeh attribute trace.jsonl --failure-turn 7 --json
```

`aeh attribute` 定位最早能解释未恢复故障的工具调用或返回结果。报告给出从零开始的轮次索引、根因类别、受影响的后续轮次，以及根因之后消耗的轮数和 token 数。成功重试可以清除先前的错误。默认情况下，同一工具使用相同参数失败三次即可判为重复错误循环。使用不同参数反复失败则可能判为重试耗尽。`--loop-threshold` 可将阈值设为任意大于等于 2 的整数。

`--failure-turn` 指定每条轨迹的分析终点，包含该轮。默认输出失败数和轨迹总数。`--json` 或 `--out` 会输出规范化 JSON，包含批次摘要及按输入顺序排列的报告。空 JSONL 返回零条报告。启用 `--fail-on-failure` 后，只要有一条轨迹失败，退出码即为 1。输入无效时返回 2。

Python 接口 `locate_minimal_counterfactual_prefix(trace, predicate=healthy)` 通过检查不同长度的前缀定位首次失败轮次。第 12 个离线基准场景验证二分搜索，以及发现中途恢复后回退扫描的结果。v1.3.0 为归因报告和语料汇总分别增加了 Draft 2020-12 Schema。引擎采用 Best-of-2 TEX 验证，两套对抗测试分别运行在两个候选实现上，形成 2x2 交叉验证矩阵。冻结的混合实现通过了合计 163 个对抗用例。

## v1.2.0 多指标评分与样本量规划

将以下评分规则保存为 `rubric.json`。每项指标使用自己的原始量表和正权重，否决阈值也按原始量表判定。

```json
{"id":"answer","version":"1","pass_threshold":0.7,"criteria":[
  {"id":"quality","name":"Quality","weight":4,"min_score":0,"max_score":10},
  {"id":"support","name":"Evidence","weight":1,"min_score":0,"max_score":1,"veto_threshold":0.5}
]}
```

在 `ratings.jsonl` 中每行写入一条评分。下例加权得分为 0.88，但证据项低于 0.5。命令返回退出码 1，报告将 `support` 列为否决项。

```json
{"item_id":"answer-1","evaluator_id":"judge-a","criterion_scores":{"quality":10,"support":0.4}}
```

将以下设计保存为 `design.json`，用于检测单次通过率从 50% 降至 40% 的回归。双侧显著性水平为 0.05，目标功效为 0.80。按给定相关系数，需要 193 对共享提示词。独立设计需要每组 385 个提示词。

```json
{"baseline_rate":0.5,"min_detectable_effect":0.1,"paired_correlation":0.5}
```

```sh
aeh score-rubric --rubric rubric.json --input ratings.jsonl --out scores.json --json
aeh plan-power --input design.json --out power.json --json
aeh report --rubric scores.json --power power.json --out gate.html
```

用 `evaluate_rubric_agreement(rubric, ratings, tolerance=0.1)` 对照同一条目上不同评审者的判断。比较连续得分均值时，在规划请求中提供两组标准差。对逐项对齐的先导样本调用 `evaluate_gate_power(baseline, candidate, paired=True, min_detectable_effect=0.1)`，可估计当前样本量对预设回归幅度的检测功效。

## v1.1.0 评审模型校准

将下例保存为 `judge.json`。同一对候选输出分别以正序和逆序展示。两次记录使用相同的候选 ID 和长度单位，`winner` 表示获胜输出在本次展示中的位置。

```json
{
  "rater_a": [0, 1], "rater_b": [0, 1],
  "rating_matrix": [[2, 0], [0, 2]],
  "reliability_data": [[0, 1], [0, 1], [null, 1]],
  "confidences": [0.1, 0.9], "outcomes": [0, 1],
  "forward_judgments": [
    {"left": "short", "right": "long", "left_length": 12, "right_length": 35, "winner": "right"}
  ],
  "swapped_judgments": [
    {"left": "long", "right": "short", "left_length": 35, "right_length": 12, "winner": "left"}
  ]
}
```

```sh
aeh calibrate-judge --input judge.json --min-kappa 0.6 --max-position-bias 0.15 --max-ece 0.1 --json --out calibration.json
aeh report --calibration calibration.json --out calibration.html
```

门禁检查 Cohen κ、位置偏差率和预期校准误差（ECE），等于阈值时通过。退出码 0 表示通过，1 表示门禁失败，2 表示输入无效。JSON 报告包含每箱样本数、准确率、平均置信度、最大校准误差和 Brier 分数。可选的 `rating_matrix` 按样本和类别统计票数，用于 Fleiss κ。`reliability_data` 每行代表一名评分者，每列代表一个样本，以 `null` 表示缺失。通过 `level` 选择 nominal、ordinal 或 interval 计算 Krippendorff α。

## v1.0.0 链路导入、运行趋势和产物契约

```sh
aeh import-otlp export.json --out-spans spans.json --out-trajectory trace.jsonl --verify --json
aeh trend runs.jsonl --window 5 --max-score-drop 0.02 --json
aeh export-schemas --out-dir contracts
```

导入 OTLP JSON 的资源和作用域批次，可同时检查智能体交接与工具调用。每次评估结束后，用 `EvalRunRegistry(path).append(snapshot)` 追加一个 `EvalRunSnapshot`。趋势门禁将最新得分、成本和延迟与前序运行对照。Python 接口还支持切片得分下限。导出目录包含十九种产物的 Schema 和 SHA-256 索引。场景 8 验证链路导入、漂移告警、恢复通过和重复导出。运行时仅依赖 `pydantic>=2.7,<3`。[系统架构与统计方法](docs/ARCHITECTURE.md)

## v0.4.0 多智能体交接、配对显著性与工具合约测试

| 检查项 | CLI | Python API |
|---|---|---|
| 委派关系及树级预算 | `aeh handoffs spans.json --budget budget.json --json` | `HandoffVerifier(budget, allowed_edges).verify(spans)` |
| 配对得分的改善证据 | `aeh ood-gate --baseline base.jsonl --candidate candidate.jsonl --max-p-value 0.05 --json` | `compute_paired_significance(baseline_scores, candidate_scores)`、`OODGate(config).evaluate(candidate, baseline=baseline)` |
| MCP 输入与输出合约 | `aeh fuzz-mcp tools.json --tool lookup --seed 7 --max-cases 64 --json` | `MCPContractFuzzer(seed=7).fuzz_tool(schema, handler)` |

交接文件使用 JSON 数组。每条记录提供 `span_id`、`agent_id` 和 `status`。子记录通过 `parent_span_id` 指向父记录，根的深度为 0。校验器同时检查全局委派白名单与父记录的 `allowed_delegatees`。拓扑序收录从根可达且身份明确的记录。资源汇总计入全部输入，包括重复记录和断开的分支。

```json
[{"span_id":"r","agent_id":"planner","status":"completed","allowed_delegatees":["worker"]},
 {"span_id":"c","agent_id":"worker","parent_span_id":"r","status":"completed","tokens_used":12}]
```

预算文件包含 `max_depth`、`max_total_tokens`、`max_total_cost_usd` 和 `max_total_tool_calls`。可选的 `max_fanout_per_span` 限制每条记录的直接子节点数。省略预算文件即可单独检查委派结构。

配对检验默认对最多 12 对得分枚举所有符号翻转，分别统计双侧和单侧尾部概率。超过 12 对时按种子抽样 5,000 次，分子与分母各加 1。显著性标记使用双侧 p 值。可选的 OOD 阈值使用改善方向的单侧 p 值，需提供基线。配对差值为常数时，按保守约定将两个 p 值均记为 1，Cohen's d 记为 0。80% 功效的最小可检测效应（MDE）采用双侧显著性水平 0.05 的正态近似，以得分为单位，至少需要两对观测。

模糊测试先生成仅含必填项的载荷和完整载荷，再检查类型、边界及组合约束。独立的 JSON Schema 校验器给出样例的预期结果。无限制的 JSON 字符串允许控制字符。非有限值样例向校验器传入 Python NaN，在 JSON 报告中用 `non_finite` 和字符串 `"NaN"` 标识。可选的 Python 处理函数只接收校验通过的有效载荷副本。工具声明 `output_schema` 时还会检查返回值。样例构造有界，无法生成有效载荷时会报错。

### GitHub Action

在本仓库的工作流中，检出代码后运行组合 Action。在其他仓库中，将 `./` 替换为工具仓库名及已审核的完整提交 SHA。Action 将命令状态写入步骤摘要，并返回对应退出码。

```yaml
steps:
  - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683
  - uses: ./
    with:
      command: benchmark
      args: '["--check"]'
      python-version: '3.11'
```

Action 还接受 `audit`、`ood-gate`、`reliability`、`calibrate-judge`、`score-rubric`、`plan-power`、`handoffs`、`fuzz-mcp`、`trend` 及 `import-otlp`。参数使用 JSON 字符串数组。`audit` 和 `ood-gate` 分别是现有 CLI 命令 `verify-trajectory` 和 `gate` 的别名。

## v0.3.0 多次试验与资源预算

每行 JSONL 记录一次试验。同一任务的切片名须一致，试验编号为任务内唯一的非负整数，结果为布尔值。

```json
{"task_id":"lookup","slice_name":"clean","trial_index":0,"passed":true}
```

```sh
aeh reliability trials.jsonl --baseline base-trials.jsonl --k 1,3,5 --min-pass-hat-k 3=0.6 --max-flaky-rate 0.2 --max-pass-hat-drop 0.05 --json
aeh report --reliability trials.jsonl --out reliability.html
aeh gate --candidate candidate.jsonl --baseline baseline.jsonl --max-p95-latency-ratio 1.25 --max-mean-token-ratio 1.2 --max-mean-cost-ratio 1.1
```

从同一任务无放回地抽取 k 次试验，`pass@k` 表示至少一次成功的概率，`pass^k` 表示全部成功的概率。每侧每个任务至少需要 k 次试验。总体和切片均值都按任务等权计算。任务同时出现成功与失败时计入波动任务数。每项任务附有通过率的 Wilson 95% 置信区间。回归门禁在每个 k 上比较总体一致性。HTML 报告可以读取采用默认 k 的试验 JSONL，也可以读取保存了自定义门限的可靠性 JSON。

Pareto 面板展示平均质量得分和按最近秩计算的 p95 延迟。JSON 另含 p50 延迟、平均 token 数、平均美元费用，以及平均延迟差与 token 数差的配对自助法 95% 区间。预算要求基线与候选都有完整测量。显式记录的零值参与计算。两侧均为零时比值为 1，从零增加时超出任意有限预算，JSON 比值为 null。

## 流式审计与契约规则

```python
from agent_eval_harness import IntegrityViolation, RuleRegistry, stream_audit_jsonl

registry = RuleRegistry()

def require_turns(trace):
    if trace.turns:
        return []
    return [IntegrityViolation(code="EMPTY_TRACE", severity="error",
                               turn_index=0, message="Expected at least one turn")]

registry.register_trajectory_rule(require_turns)
summary = stream_audit_jsonl("trace.jsonl", registry=registry, max_sample_violations=5)
print(summary.total_trajectories, summary.violation_histogram)
```

`iter_trajectory_jsonl` 支持路径或已打开的文本流。审计逐条处理轨迹，保留最先出现的指定数量的问题样例。记录 256 种问题码后，新出现的问题码统一计入 `__other__`。`register_invocation_rule` 可以为 `verify_invocation` 追加接收工具定义和调用记录的规则。

MCP 校验器解析内部 JSON Pointer，检查各分支的悬空与循环引用。支持 `anyOf`、`oneOf`、`allOf`、字符串长度与格式（UUID、日期时间、邮箱和 URI）、数组长度和元素唯一性。模式匹配采用 Pydantic 的线性时间 Rust 正则引擎，模式长度上限为 1024 个字符。凭据检查遍历整个参数树和响应文本。

## 离线基准实测

| Scenario | Observed result |
|---|---|
| Trajectory | 6/6 defects (100%), 0 false positives, 6/6 compacted exchanges valid (100%), 1536/14142 payload chars retained (10.86%) |
| MCP | 10 schemas, 12 invocations, 13/13 traps caught (100%), 0 false positives |
| Replay and repair | 3 steps matched, 2/2 faults recovered, circuit CLOSED, loop blocked True, 1 rolled back, 1 committed |
| OOD | 60 pairs, 3 slices, 0.9000 to 0.9250, delta +0.0250 (95% CI +0.0222 to +0.0278), 2/2 controls rejected (100%) |
| Adapters, diff and HTML | 4 adapters, 3/3 drifts identified, reordered keys identical True, HTML escaped True, SVG True, repeat SHA-256 match True |
| Reliability, schema composition and streaming | k=1/3/5 pass@k 0.533/0.667/0.667, pass^k 0.533/0.367/0.333, 1 flaky task, drop rejected True, 4/4 schema traps caught, 0 false positives, 500 traces, 500 plugin calls, 0 findings, budget rejected True |
| Multi-agent handoffs, permutation significance and MCP fuzzing | 3 spans, depth 1, 2/2 defects caught, 256 exact permutations, two-sided p 0.0078125, MDE 0.06618, 2 valid and 6 invalid cases, 0 mismatches |
| OTLP ingestion, trend registry and schema export | 2 spans, 4 turns, 0 defects, 6 runs, drift rejected True, healthy passed True, 19 schemas, repeat checksum match True |
| LLM-Judge calibration, Krippendorff alpha & A/B position-bias gate | kappa 0.6667, alpha 0.4000, ECE 0.0500, position bias rejected True, 1 cycle detected |
| Rubric veto and agreement | score 0.88 vetoed, 3 judge pairs, 33.3% concordance |
| Eval gate power planning | 385 independent samples per arm, 193 matched pairs, pilot underpowered True |
| Failure attribution | 5/6 failed, 9 probes for 64 turns, relapse repair at turn 15, repeat summary SHA-256 match True |
| Clean evaluation split | 0/1 contaminated, report verified True |
| Cross-split contamination | 4 overlap kinds, inflation 50.0 pp, gate passed False, forged report rejected True |
| Reward hacking | 9 finding kinds, 1 flagged, 3 clean, verbosity rho 1.0, false-pass rate 25%, forged report rejected True |

表格直接取自基准输出。轨迹场景统计消息正文、规范化参数和工具结果的字符数，保留比例的分母为压缩前字符数。OOD 负对照分别引入跨集合组别泄漏和仅发生在对抗切片的退化。置信区间按样本配对差值进行百分位自助法估计。这些数值对应仓库内的合成场景。

安装后运行 `python benchmarks/run_suite.py --check` 可复测。命令写出 `benchmark-results/summary.json` 和 `benchmark-results/summary.md`。检查模式会重新执行套件并比较规范化摘要的哈希。JSON 同时保存重采样参数、清单哈希和各场景的检测计数。

## 许可协议

Apache License 2.0。详见 [LICENSE](LICENSE)。
