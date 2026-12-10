"""Publish the final measured conclusions, including rejected experiments."""
from pathlib import Path
from collections import defaultdict
import csv
import json
import statistics

OUT = Path(__file__).resolve().parent
verification = json.loads((OUT / 'final-order8-verification.json').read_text())
audit = json.loads((OUT / 'csv-audit.json').read_text())
order8 = json.loads((OUT / 'order8-task3-audit.json').read_text())
assert audit['candidate_sha256'] == verification['binaries']['production']
with (OUT / 'step0-vs-final.csv').open(encoding='utf-8-sig', newline='') as f:
    baseline = list(csv.DictReader(f))
with (OUT / 'csv-before-after.csv').open(encoding='utf-8-sig', newline='') as f:
    detail = list(csv.DictReader(f))
groups = defaultdict(list)
for row in baseline:
    groups[(int(row['m']), row['mode'])].append(float(row['step0_over_final']))
all_csv = next(r for r in audit['summary'] if r['dimension'] == 'all')
maxima = {}
for suite in verification['validation_summary'].values():
    for key, value in suite['max_errors'].items():
        maxima[key] = max(maxima.get(key, 0), value)
lines = [
    '# BatchedGesvdj 纯 AIV Direct 优化交付', '',
    '最终版已安装到 `server:/home/zhushengrui/project/BatchedGesvdj`，源码已同步至本地 `BatchedGesvdj/`。全部 240 组 CSV、480 个 Q/noQ 模式已重新测量并通过完整性审计。', '',
    f"最终二进制 SHA256：`{verification['binaries']['production']}`。",
    f"本地、候选、生产的 {verification['matched_files']} 个源文件/测试/文档及基准脚本 SHA256 一致。不可变步骤0程序仍为 `{verification['binaries']['baseline']}`。", '',
    '## 实测选择', '',
    '| 项目 | 结论 | 主要证据 |', '|---|---|---|',
    '| 动态缩宽 | Order16/32 止于 width2，Order24 可至 width1 | 同二进制三轮消融，Order16/24/32 几何速度比 1.02809 / 1.02845 / 1.03123；96 组配置、288 组策略对比输出与每矩阵 sweep 一致 |',
    '| de Rijk K=2/3/4 | 关闭 | 48 组配置各自速度比 0.86961 / 0.81251 / 0.76419，均无胜出 |',
    '| 早期动态阈值 | 关闭 | 几何收益仅 0.15%–0.45%，不能稳定复现 |',
    '| Rsqrt + Newton | 关闭 | 高条件数精度失败，Order32 还出现不收敛 |',
    '| Reciprocal + Newton | 关闭 | 两处替代各自均变慢 |',
    '| 尾轮范数更新 | 跳过 | 下一 sweep 首轮立即重算；输出与 sweep 保持一致 |',
    '| 范数参数直接映射 | Order16/24 启用；Order8 关闭 | 16/24 有正收益；Order8 收益接近噪声 |',
    '| Single 增量范数 | 关闭 | Order16/24/32 小 batch 速度比分别为 0.93696 / 0.96558 / 0.97598 |',
    '| 批量初始化同步 | 不设默认 | 收益依赖阶数与 batch，未作为无条件策略启用 |',
    '| Order8 direct | 启用 | 删除 GM/队列前奏，minSweeps 保持3 |',
    '| Order8 Single/pad4 | exact 8x8 默认启用 | 含 Task3 的组合候选完成独立配对验证，见下表 |',
    '| Order8 tail32 | 拒绝 | tail17 / batch680 出现非有限 sigma/Vt；生产 host 拒绝 policy4..7 |', '',
    '任务1的收益约 2.8%–3.1%，任务3也未达到预估的 5%–10%；报告保留实测结果，不把预估当成成果。', '',
    '## Order8 组合消融', '',
    '同一实验二进制开启/关闭 Single/pad4，κ=1e2/1e4/1e6/1e8、withU/noU，三轮交替，每轮去掉3次预热，取10个 event 样本。下表是各轮最小时间比的中位数再取几何均值；大于1表示更快。', '',
    '| batch | 配置数 | 几何速度比 | 三轮均更快的配置 |', '|---:|---:|---:|---:|',
]
for row in order8['by_batch']:
    lines.append(f"| {row['batch']} | {row['cases']} | {row['geomean_paired_ratio']:.5f} | {row['all_rounds_faster']} |")
lines += ['',
    'batch1..128 的40组全部在三轮中胜出；更大 batch 基本持平。134组 Order8 边界配置全部通过，80组配置的两个策略共160次精度验证全部通过。Single 改变了部分 FP32 归约顺序：62/80配置每矩阵 sweep 完全相同，48/80输出逐字节相同，其余通过独立 FP64 校验；没有把这些差别描述为逐位一致。', '',
    '组合实验最大 sigma 误差 {:.8g}，最大 FP64 指标 {:.8g}。'.format(order8['max_errors']['sigma'], max(order8['max_errors'].values())),
    '错误生成、丢失 microPolicy 位的旧实验二进制没有用于最终计时。最终普通 host 复用已验证的同一设备库，并移除了持久 ACL 实验入口。', '',
    '## Task3 指令独立消融', '',
    '下表为 κ1e8、Q/noQ 的三轮配对几何速度比。每项独立与 micro-policy0 比较，不能把比例简单相加。完整精度/时序JSON位于 `task3-resumed-evidence/`。', '',
    '| batch | 阶数 | 尾轮跳过(bit2) | 参数映射(bit4) | 批量初始化(bit16) |', '|---:|---:|---:|---:|---:|',
]
for batch in (256, 4096):
    path = OUT / 'task3-resumed-evidence' / f'bgesvdj_direct_20261209_task3_resumed_timing{batch}_summary.json'
    timed = json.loads(path.read_text())['timing']
    for order in (8, 16, 24, 32):
        ratios = {r['policy']: r['geomean_paired_ratio'] for r in timed if r['order'] == order}
        lines.append(f"| {batch} | {order} | {ratios[2]:.5f} | {ratios[4]:.5f} | {ratios[16]:.5f} |")
lines += ['',
    'Order32 已有参数直接映射，bit4 对它没有新增优化。只保留选定的 bit2 和 Order16/24 bit4，bit16 未设为跨尺寸默认。', '',
    '## 最终回归', '',
    '| 套件 | 通过数 |', '|---|---:|', '| unittest | 20 |',
]
for name, suite in verification['validation_summary'].items():
    lines.append(f"| {name} | {suite['cases']} |")
lines += ['', f"最大 sigma 误差 `{maxima['sigma']:.10g}`；所有 FP64 指标最大值 `{max(maxima.values()):.10g}`，全部有限，分别低于 5e-5 与 2e-4。", '',
    '覆盖矩形与尾块、任意正 batch 的调度边界、Q/noQ、no-sort、fixed-sweeps、tol、零矩阵/秩亏和 1e±25 尺度；高κ套件与四档κ消融全部收敛。设备为910B3，CANN 8.2.RC1，device0，启动20 AIC/40 AIV，Direct计算由AIV执行。没有新增 AIC/AIV 共享交接或跨核屏障。', '',
    'Order8 solve 的 UB 共享范围、生产者/消费者和复用边界见 `small_path_contract.hpp` 与 `continuation-plan.md`，编译期静态断言及运行主机契约检查均通过。', '',
    '## CSV 与步骤0', '',
    f"相对本轮开始前保留的原 CSV，240组的 withU/noU 几何速度比分别为 **{all_csv['withU_geomean_before_over_after']:.5f} / {all_csv['noU_geomean_before_over_after']:.5f}**。这是跨运行比较，不能直接当成单项优化的因果收益。", '',
    '| 阶数 | withU 步骤0/最终 | noU 步骤0/最终 |', '|---:|---:|---:|',
]
for order in (8, 16, 24, 32):
    lines.append(f"| {order} | {statistics.geometric_mean(groups[(order, 'withU')]):.5f} | {statistics.geometric_mean(groups[(order, 'noU')]):.5f} |")
without_outlier = [float(r['step0_over_final']) for r in baseline
    if int(r['m']) == 16 and r['mode'] == 'noU' and r['case_id'] != '2172']
lines += ['',
    '步骤0的130个模式已核对同输入SHA256。Order16/batch1/κ1e2/noU 原基线 min0.65398ms 明显异常，复测0.13136ms；原记录保留，因此该阶数汇总含此异常。GPU数据仅核对生成元数据，未证明与GPU输入逐字节相同。', '',
    f"仅排除该异常条目后，Order16/noU 的其余 {len(without_outlier)} 个模式几何速度比为 {statistics.geometric_mean(without_outlier):.5f}，原始基线文件未改写。", '',
    '此前 Order8 batch1024/2048 比4096更慢的现象在步骤0未复现：κ1e8 max sweeps为9/9/11，不能断言其旧运行的根因。最终同条件的时间如下：', '',
    '| batch | withU ms | noU ms | withU/noU max sweeps |', '|---:|---:|---:|---|',
]
for batch in (1024, 2048, 4096):
    row = next(r for r in detail if int(r['m']) == int(r['n']) == 8 and int(r['batch']) == batch and float(r['cond']) == 1e8)
    lines.append(f"| {batch} | {float(row['withU_after_ms']):.6f} | {float(row['noU_after_ms']):.6f} | {row['withU_max_sweeps']}/{row['noU_max_sweeps']} |")
lines += ['',
    '完整240组与按 shape、batch、cond 分组的表格见 [CSV对比](csv-before-after.md)、[逐组CSV](csv-before-after.csv)、[分组CSV](csv-group-summary.csv)，冻结基线见 [步骤0对比](step0-vs-final.csv)。', '',
    '原CSV、Task3中间版CSV和报告均已保存；只更新支持案例的四个NPU单元，其他字段和不支持案例保持一致。审计确认480模式全部收敛、每模式10个有效样本、GPU/NPU比值与新时间一致。', '',
    '## 可追溯记录', '',
    '- [最终源码、二进制、备份与精度清单](final-order8-verification.json)',
    '- [本地/候选/生产/CSV 哈希复核](delivered-state-verification.json)',
    '- [选定源码差异](selected-source-changes.diff)',
    '- [最终设备验证日志](final-order8-validation_log.log)',
    '- [CSV完整性审计](csv-audit.json)',
    '- [Order8组合审计](order8-task3-audit.json)，原始JSON在 `order8-task3-gate/`',
    '- Task3独立消融在 `task3-resumed-evidence/`，Task2在 `task2-paired-summary.json`',
    '- [步骤0原始表](baseline-table.csv) 和 `baseline-results.json`', '',
    f"安装前远端完整归档：`{verification['backups']['remote']['backup']}`，SHA256 `{verification['backups']['remote']['backup_sha256']}`。旧build另外保留，所有已有 `/tmp/batched_gesvdj_*` 备份均未删除或覆盖。", '',
]
(OUT / 'FINAL_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
print(OUT / 'FINAL_REPORT.md')
