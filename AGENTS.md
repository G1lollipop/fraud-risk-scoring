# Fraud Risk Scoring 开发手册

适用于本仓库的后续开发。目标是让读者能从一条英文 MLE 简历经历，一直查到生成这个数字的审核名单、模型和复现命令。选任务时优先解决会改变名单正确性、实验结论或复现能力的问题。项目目标、实验设计与交付范围见[下一阶段开发计划](docs/next-phase-plan.md)。

## 从哪里继续

**手册列出的五项本地验收已通过独立复跑。** 复现命令、面试演示和简历用数见[英文 README](README.md)。公开版本可从[项目仓库](https://github.com/G1lollipop/fraud-risk-scoring)获取。

2026-11-29 在本机使用锁定的依赖和已缓存的分片，18 项单元测试全部通过。在空输出目录复跑开发和最终实验后，两阶段各自的审核名单、逐日指标、配对差值和汇总，加上冻结选模记录，共 9 份文件与留档逐字节一致。单独校验 140 个分片，从原始交易按标签到达时间重建候选卡，核对了全部 70 个评估日的交易归属、卡日命中、覆盖率和金额排序。最终两个窗口的 28 天合计 144 对 368 个命中卡日。[复现入口](README.md#reproduce-the-experiments) · [最终逐日计数](results/forward_v1/final/daily_metrics.csv)

从头训练两个最终窗口的模型后，命令行生成的模型文件、示例名单和元数据均与留档逐字节相同。两个首日的整日结算分别为 10/100 和 14/100。本轮三次评分各处理 66,812 笔交易，每周耗时中位数为 45.43 秒，单个日批次中位数为 6.48 秒，包含历史数据读取。21 份名单全部与回放一致，发布中断后重试也得到相同名单。下表保留原轮次的性能测量。[本轮 21 次计时](results/acceptance_2026-11-29/batch_benchmark/daily_timings.csv) · [本轮环境、计时与恢复记录](results/acceptance_2026-11-29/batch_benchmark/summary.json)

**历史双逻辑回归入口的日期范围。** `compare_history.py` 使用前 63 天的两份清单，最后可评分日是 2018-06-02。用它单独评分 06-03 会报该日缺少校验和，虽然分片已登记在开发期清单中。后续预设窗口通过 `python -m fraudrisk.experiments` 复现。若扩展旧入口的日期范围，保留本版的选模记录和最终窗口结果，将新实验写入独立目录。[历史入口](compare_history.py) · [后续窗口入口](fraudrisk/experiments.py)

| 验收项 | 2026-11-29 的实测结果 |
| --- | --- |
| 开发窗口 | 核对并新增 42 个开发日分片和 35 个等待期及最终期分片。42 个开发日中，R0 / R1 / R2 / R3 各审核 4,200 卡日，分别命中 254 / 300 / 725 / 801。冻结 R3 后启动最终期。[配置与选模](results/forward_v1/selection.json) · [开发窗口汇总](results/forward_v1/development/summary.json) |
| 最终窗口 | 267,908 笔模拟交易，R3 与 R1 各审核 2,800 卡日。两个窗口分别净增 116、108 个命中卡日，合计 +224，28 天均为正。已从原始交易复核全部 70 个评估日的候选数、命中、覆盖率与 R0 排序。[逐日差值](results/forward_v1/final/paired_deltas.csv) · [最终名单](results/forward_v1/final/review_queue.csv) |
| 每日批处理 | `python -m fraudrisk train`、`score-day`、`evaluate` 均已运行。相同输入重跑、写入中断恢复以及整日待结算／已结算均已核对；两个最终窗口的模型包可按训练日期定位。[批处理命令](README.md#train-score-and-settle-one-day) · [两个窗口的模型和名单索引](results/batch_v1/examples.json) |
| 性能与简历证据 | 相同一周、三轮各评分 66,812 笔，21 份名单与回放的卡号、名次及代表交易逐行一致。中位每周 49.44 秒、每个日批次 7.01 秒，含本地历史分片 I/O 与发布。[性能实测](results/benchmark_v1/summary.json) · [排名案例](results/forward_v1/evidence/development_cases.csv) · [英文简历表述](README.md#résumé-evidence) |

2026-11-29 已验收参数化回放。旧的调用方式与显式传入训练截止日、评分起止日和输出目录均已实跑。原始基线命中 126 个欺诈卡日；新入口在 14 天留出期复现 117 / 122，各模型的 1,400 行名单和逐日指标 CSV 与历史参照逐字节一致。独立运行 05-20 得到两份各 100 行的名单，连同风险分都精确等于完整回放的首日切片。从当日原始交易和已到达的标签复核了 2,672 张候选卡以及 10 / 11 个命中。5 项单元测试通过。[完整留出期逐日表](results/history_holdout/daily_metrics.csv) · [单日参数与汇总](results/replay_v1_2018-05-20/summary.json) · [移动窗口和分片测试](test_replay.py)

1. 开工先看 `git status --short --branch`，再读本节和当前任务涉及的代码。已有的未提交文件可能是用户的工作，编辑前核对内容。
2. 先用下节命令生成参照结果。改动写进现有训练、排序和评估路径，保持 `baseline.py`、`compare_history.py` 原有调用方式可用。
3. 从最早出现差异的日期定位问题。依次检查训练行与标签截止时间、两侧候选卡集合、交易特征与分数、卡片去重和并列排序。总命中数相同也要比较名单。
4. 当前任务验收后，更新本节首句，写下已通过的入口、证据路径和下一项任务。收到“继续开发”时，从第一项尚未验收的工作接着做。遇到阻塞，记录实际失败的命令和原因，继续可独立验证的部分。

## 首次运行与回归核对

在仓库根目录的同一 PowerShell 会话中依次运行。优先使用项目虚拟环境，当前工作机也已在 Anaconda 的 Python 3.14.6 上验证依赖。新机器可按 README 安装固定版本的依赖。[本地环境设置](README.md#reproduce-the-experiments) · [依赖版本](requirements.txt)

```powershell
$fraudPython = if (Test-Path .\.venv\Scripts\python.exe) {
    (Resolve-Path .\.venv\Scripts\python.exe).Path
} else {
    'D:\Dev\anaconda3\python.exe'
}
$replayRoot = Join-Path ([IO.Path]::GetTempPath()) ("fraud-replay-" + [guid]::NewGuid().ToString('N'))
& $fraudPython -m unittest discover -v
if ($LASTEXITCODE) { throw 'Unit tests failed' }
& $fraudPython baseline.py --output (Join-Path $replayRoot 'baseline')
if ($LASTEXITCODE) { throw 'Baseline replay failed' }
& $fraudPython compare_history.py --train-cutoff 2018-05-06 --score-start 2018-05-20 --score-end 2018-06-03 --output (Join-Path $replayRoot 'holdout')
if ($LASTEXITCODE) { throw 'Holdout replay failed' }
& $fraudPython compare_history.py --train-cutoff 2018-05-06 --score-start 2018-05-20 --score-end 2018-05-21 --output (Join-Path $replayRoot 'single')
if ($LASTEXITCODE) { throw 'Single-day replay failed' }
```

| 参照实验（2018 年，含首尾日） | 预期结果 | 核对文件 |
| --- | --- | --- |
| 05-06 至 05-19，三特征逻辑回归 | 14 天，1,400 个审核名额，126 个命中卡日 | [原始基线汇总](results/summary.json) |
| 05-20 至 06-02，三特征与四特征逻辑回归 | 两者均训练于 268,668 笔交易，各审核 1,400 个卡日，分别命中 117 与 122 | [留出窗口汇总](results/history_holdout/summary.json) |

下面的检查核对审核名单的行序和全部列（含风险分），并核对逐日候选卡数与命中数。单日输出与原始留出期文件的 05-20 切片比较。

```powershell
@'
import sys
from pathlib import Path
import pandas as pd

run = Path(sys.argv[1])
holdout = Path("results/history_holdout")
models = ["baseline_queue.csv", "with_history_queue.csv"]
cases = [
    (Path("results"), "baseline", ["review_queue.csv"], None),
    (holdout, "holdout", models, None),
    (holdout, "single", models, "2018-05-20"),
]
for reference, folder, queues, day in cases:
    for name in [*queues, "daily_metrics.csv"]:
        expected = pd.read_csv(reference / name, float_precision="round_trip")
        if day is not None:
            expected = expected.loc[expected.date.eq(day)].reset_index(drop=True)
        observed = pd.read_csv(run / folder / name, float_precision="round_trip")
        pd.testing.assert_frame_equal(expected, observed, check_exact=True)
print("Full replay and single-day slice match the reference queues and metrics.")
'@ | & $fraudPython - $replayRoot
if ($LASTEXITCODE) { throw 'Replay comparison failed' }
```

## 修改代码时遵守的数据口径

| 环节 | 实现与验收口径 |
| --- | --- |
| 读取数据 | 沿用固定上游提交与每日 SHA-256 清单。先校验再读取，检查日期覆盖和交易 ID 唯一性。扩展日期时保留旧清单可单独复跑。[读取实现](handbook_data.py) |
| 训练快照 | 截止时间记作 T，标签可用条件为 `TX_DATETIME + 7 天 < T`。先选训练行，再拟合标准化器和模型。重现 117 / 122 时 T 是 **05-06 00:00**，评分始于 **05-20**。新滚动实验才在每个窗口首日重训，训练区间为 `[T−35天, T−7天)`。 |
| 当日特征 | D 表示数据集中评分日的零点。消费倍数只读取 `[D−7天, D)`，并沿用现有冷启动逻辑。终端欺诈率只用 `[D−14天, D−7天)` 内、D 前标签已成熟的交易。训练行也按各自的交易日取历史。[共享特征实现](fraudrisk/core.py) |
| 审核名单 | 使用自数据起点以来、满足 `available_at < D + 1天` 的欺诈标签排除已确认的卡，保留跨窗口的排除记录。交易按风险分降序、卡号升序、交易 ID 升序排列，每张卡留第一笔。取前 `min(100, 候选卡数)` 张。[排序与回放](baseline.py) |
| 核算结果 | 名单生成后，同一卡号当日任一笔交易为欺诈即算一次命中。每日 precision 的分母为实际审核卡数，覆盖率的分母为当天符合审核资格的欺诈卡数。分母为零时标记为不可计算。逐天配对比较模型，另报窗口总量。 |

例如，04-29 00:00 的交易标签恰在 05-06 00:00 到达，05-06 的训练快照应排除这笔交易。测试时间泄漏时，改动截至 D 收盘仍未到达的标签，核对 D 的特征、候选卡与名单保持一致。事后命中数可以随真实标签改变。把同一天另一笔交易的金额改大时，目标交易的历史特征应保持一致，当天的最终排名有可能改变。[时间边界与排序测试](test_baseline.py) · [历史特征测试](test_history.py)

## 后续开发顺序

| 顺序 | 实现动作 | 何时算完成 |
| --- | --- | --- |
| 1. 参数化回放 | 给历史对照入口传入独立的训练截止、评分开始、评分结束（右端不含）和输出路径。把训练样本期与历史读取期分开，保留训练起点之前可用的特征历史。 | 用 `T=2018-05-06` 和 `[2018-05-20, 2018-06-03)` 通过上面的逐行比较。然后仅将评分区间缩到 05-20 单日，两份输出都应与各自原名单的 05-20 切片一致。 |
| 2. 开发窗口对照 | 按阶段计划在三个开发窗口比较 R0 金额排序、R1 消费历史逻辑回归、R2 加终端特征、R3 同特征树模型。训练型模型共用训练行，四种策略共用每日候选卡。 | 保存逐日命中、覆盖率和候选数，独立从原始交易复算一天。按开发窗口日均命中选模，并列取简单方案。记录配置、比较对象、数据版本和选择理由。 |
| 3. 最终窗口评估 | 固定上一步的选择，再跑计划中的两个最终窗口。每 14 天按既定策略重训，窗口内模型固定。 | 分窗和合计报告净增卡日、日均差与赢／平／输天数。保留逐日 CSV 和复现参数。结果持平或下降也按相同口径记录。 |
| 4. 每日批处理 | 接入计划中的 `train`、`score-day`、`evaluate` 命令。共用已验证的特征与排序代码。模型和名单记录版本、输入摘要、日期与特征顺序，校验成功后再发布完整输出。 | 从写入中断处重跑得到完整名单。同一输入重跑名单一致，批处理与回放的卡号和代表交易逐行相同。评估时标签未齐的整天显示待结算。 |
| 5. 简历证据 | 在同一台机器、相同输入上测三轮批处理性能，注明计时范围。从开发数据挑出能解释排名变化的案例，整理英文 README 与简历 bullet。 | 每条量化陈述都能定位到模拟数据日期、样本规模、预算、对照、结果文件和复现命令。吞吐量同时给出硬件、耗时与是否包含 I/O。 |

每次交付时说明验证入口、实测结果，以及与上一版的差异。新实验输出另存到有日期或版本的目录。目前的业务指标用**模拟回放中命中的欺诈卡日**表述。同一张卡跨日可以重复计数。
