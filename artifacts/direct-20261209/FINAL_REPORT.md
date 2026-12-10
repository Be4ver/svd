# BatchedGesvdj 纯 AIV Direct 优化交付

最终版已安装到 `server:/home/zhushengrui/project/BatchedGesvdj`，源码已同步至本地 `BatchedGesvdj/`。全部 240 组 CSV、480 个 Q/noQ 模式已重新测量并通过完整性审计。

最终二进制 SHA256：`294684aac55f4a751af1159c7d5c88e2e2f428cd0b37cfefb7ab5e7b6558fd5f`。
本地、候选、生产的 45 个源文件/测试/文档及基准脚本 SHA256 一致。不可变步骤0程序仍为 `3d128b6e9d42a0c819ffd9790d9b25b487ddf9e8b84ca147f92fbdd67185e01e`。

## 实测选择

| 项目 | 结论 | 主要证据 |
|---|---|---|
| 动态缩宽 | Order16/32 止于 width2，Order24 可至 width1 | 同二进制三轮消融，Order16/24/32 几何速度比 1.02809 / 1.02845 / 1.03123；96 组配置、288 组策略对比输出与每矩阵 sweep 一致 |
| de Rijk K=2/3/4 | 关闭 | 48 组配置各自速度比 0.86961 / 0.81251 / 0.76419，均无胜出 |
| 早期动态阈值 | 关闭 | 几何收益仅 0.15%–0.45%，不能稳定复现 |
| Rsqrt + Newton | 关闭 | 高条件数精度失败，Order32 还出现不收敛 |
| Reciprocal + Newton | 关闭 | 两处替代各自均变慢 |
| 尾轮范数更新 | 跳过 | 下一 sweep 首轮立即重算；输出与 sweep 保持一致 |
| 范数参数直接映射 | Order16/24 启用；Order8 关闭 | 16/24 有正收益；Order8 收益接近噪声 |
| Single 增量范数 | 关闭 | Order16/24/32 小 batch 速度比分别为 0.93696 / 0.96558 / 0.97598 |
| 批量初始化同步 | 不设默认 | 收益依赖阶数与 batch，未作为无条件策略启用 |
| Order8 direct | 启用 | 删除 GM/队列前奏，minSweeps 保持3 |
| Order8 Single/pad4 | exact 8x8 默认启用 | 含 Task3 的组合候选完成独立配对验证，见下表 |
| Order8 tail32 | 拒绝 | tail17 / batch680 出现非有限 sigma/Vt；生产 host 拒绝 policy4..7 |

任务1的收益约 2.8%–3.1%，任务3也未达到预估的 5%–10%；报告保留实测结果，不把预估当成成果。

## Order8 组合消融

同一实验二进制开启/关闭 Single/pad4，κ=1e2/1e4/1e6/1e8、withU/noU，三轮交替，每轮去掉3次预热，取10个 event 样本。下表是各轮最小时间比的中位数再取几何均值；大于1表示更快。

| batch | 配置数 | 几何速度比 | 三轮均更快的配置 |
|---:|---:|---:|---:|
| 1 | 8 | 1.31556 | 8 |
| 16 | 8 | 1.29248 | 8 |
| 32 | 8 | 1.24153 | 8 |
| 64 | 8 | 1.08190 | 8 |
| 128 | 8 | 1.07294 | 8 |
| 256 | 8 | 0.99961 | 1 |
| 1024 | 8 | 0.99923 | 1 |
| 2048 | 8 | 1.00849 | 3 |
| 4096 | 8 | 0.99937 | 2 |
| 16384 | 8 | 1.00000 | 0 |

batch1..128 的40组全部在三轮中胜出；更大 batch 基本持平。134组 Order8 边界配置全部通过，80组配置的两个策略共160次精度验证全部通过。Single 改变了部分 FP32 归约顺序：62/80配置每矩阵 sweep 完全相同，48/80输出逐字节相同，其余通过独立 FP64 校验；没有把这些差别描述为逐位一致。

组合实验最大 sigma 误差 1.3115183e-06，最大 FP64 指标 4.7128182e-06。
错误生成、丢失 microPolicy 位的旧实验二进制没有用于最终计时。最终普通 host 复用已验证的同一设备库，并移除了持久 ACL 实验入口。

## Task3 指令独立消融

下表为 κ1e8、Q/noQ 的三轮配对几何速度比。每项独立与 micro-policy0 比较，不能把比例简单相加。完整精度/时序JSON位于 `task3-resumed-evidence/`。

| batch | 阶数 | 尾轮跳过(bit2) | 参数映射(bit4) | 批量初始化(bit16) |
|---:|---:|---:|---:|---:|
| 256 | 8 | 1.02214 | 1.00624 | 1.01265 |
| 256 | 16 | 1.00988 | 1.00996 | 1.00585 |
| 256 | 24 | 1.01195 | 1.01545 | 1.01604 |
| 256 | 32 | 1.00393 | 1.00065 | 1.00224 |
| 4096 | 8 | 1.01327 | 1.00197 | 1.03219 |
| 4096 | 16 | 1.00684 | 1.00785 | 1.01077 |
| 4096 | 24 | 1.00553 | 1.00966 | 1.00098 |
| 4096 | 32 | 1.00351 | 1.00029 | 1.00122 |

Order32 已有参数直接映射，bit4 对它没有新增优化。只保留选定的 bit2 和 Order16/24 bit4，bit16 未设为跨尺寸默认。

## 最终回归

| 套件 | 通过数 |
|---|---:|
| unittest | 20 |
| edges | 29 |
| compact | 90 |
| highk | 8 |

最大 sigma 误差 `3.436610749e-06`；所有 FP64 指标最大值 `3.450542168e-05`，全部有限，分别低于 5e-5 与 2e-4。

覆盖矩形与尾块、任意正 batch 的调度边界、Q/noQ、no-sort、fixed-sweeps、tol、零矩阵/秩亏和 1e±25 尺度；高κ套件与四档κ消融全部收敛。设备为910B3，CANN 8.2.RC1，device0，启动20 AIC/40 AIV，Direct计算由AIV执行。没有新增 AIC/AIV 共享交接或跨核屏障。

Order8 solve 的 UB 共享范围、生产者/消费者和复用边界见 `small_path_contract.hpp` 与 `continuation-plan.md`，编译期静态断言及运行主机契约检查均通过。

## CSV 与步骤0

相对本轮开始前保留的原 CSV，240组的 withU/noU 几何速度比分别为 **1.28147 / 1.27566**。这是跨运行比较，不能直接当成单项优化的因果收益。

| 阶数 | withU 步骤0/最终 | noU 步骤0/最终 |
|---:|---:|---:|
| 8 | 1.33631 | 1.37697 |
| 16 | 1.02675 | 1.11619 |
| 24 | 1.01451 | 1.00485 |
| 32 | 1.00411 | 0.99931 |

步骤0的130个模式已核对同输入SHA256。Order16/batch1/κ1e2/noU 原基线 min0.65398ms 明显异常，复测0.13136ms；原记录保留，因此该阶数汇总含此异常。GPU数据仅核对生成元数据，未证明与GPU输入逐字节相同。

仅排除该异常条目后，Order16/noU 的其余 15 个模式几何速度比为 1.01055，原始基线文件未改写。

此前 Order8 batch1024/2048 比4096更慢的现象在步骤0未复现：κ1e8 max sweeps为9/9/11，不能断言其旧运行的根因。最终同条件的时间如下：

| batch | withU ms | noU ms | withU/noU max sweeps |
|---:|---:|---:|---|
| 1024 | 0.310220 | 0.279640 | 9/9 |
| 2048 | 0.554680 | 0.499940 | 9/9 |
| 4096 | 0.998780 | 0.900680 | 11/11 |

完整240组与按 shape、batch、cond 分组的表格见 [CSV对比](csv-before-after.md)、[逐组CSV](csv-before-after.csv)、[分组CSV](csv-group-summary.csv)，冻结基线见 [步骤0对比](step0-vs-final.csv)。

原CSV、Task3中间版CSV和报告均已保存；只更新支持案例的四个NPU单元，其他字段和不支持案例保持一致。审计确认480模式全部收敛、每模式10个有效样本、GPU/NPU比值与新时间一致。

## 可追溯记录

- [最终源码、二进制、备份与精度清单](final-order8-verification.json)
- [本地/候选/生产/CSV 哈希复核](delivered-state-verification.json)
- [选定源码差异](selected-source-changes.diff)
- [最终设备验证日志](final-order8-validation_log.log)
- [CSV完整性审计](csv-audit.json)
- [Order8组合审计](order8-task3-audit.json)，原始JSON在 `order8-task3-gate/`
- Task3独立消融在 `task3-resumed-evidence/`，Task2在 `task2-paired-summary.json`
- [步骤0原始表](baseline-table.csv) 和 `baseline-results.json`

安装前远端完整归档：`/home/zhushengrui/project/BatchedGesvdj_before_order8_final_20261210T115157Z.tar.gz`，SHA256 `d459ef80a443cec312bcf722acaace8a3fa6227ad89142305e6d1078fe29b265`。旧build另外保留，所有已有 `/tmp/batched_gesvdj_*` 备份均未删除或覆盖。
