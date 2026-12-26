# 复数 Jacobi 的 FP16 预处理实测

在 910B3 上，先对 B 的副本进行少量 FP16 单边 Jacobi 扫描。按范数降序
排列并归一化各方向，再通过 FP32 交叉投影和 QR 生成第一组基。保留未量化的
B、V 和原始 A。精化阶段仍然刷新 A·V 并做完整收敛检查。
实现和缓冲区复用见 [分块协议](../../docs/BLOCKED_OPTIMIZATION.md)。

## 最终版对照

[fp16e](fp16e/SOURCE_MANIFEST.json) 的自动档只在相关性筛选通过后执行预处理。
短边 4096..8191 选 1 轮，8192 选 4 轮。默认参数仍为 0。
下表中每格耗时都是同一个程序、同一个输入的三次独立求解中位数。
自动档的总时间已经包含 `fp16_ms`。基线给 `--fp16-sweeps` 传入 0。

| 复高斯输入 | 关闭 ms | 自动 ms | 耗时下降 | FP16 轮数 | FP16 阶段 ms | 关闭时主求解轮数 | 自动时主求解轮数 |
|---:|---:|---:|---:|---:|---:|---|---|
| 4096 | [964.066](fp16e/timing-4096-random-s0-b2/metrics.json) | [935.418](fp16e/timing-4096-random-sauto-b2/metrics.json) | 2.97% | 1 | 85.496 | 16、16、16 | 15、15、15 |
| 8192 | [6422.107](fp16e/timing-8192-random-s0-b2/metrics.json) | [5401.650](fp16e/timing-8192-random-sauto-b2/metrics.json) | 15.89% | 4 | 1160.793 | 19、18、19 | 15、15、15 |

8192 阶最后一遍的 [关闭记录](fp16e/timing-8192-random-s0-b2/trace.csv)
与 [自动档记录](fp16e/timing-8192-random-sauto-b2/trace.csv)
经 [summarize_trace.py](../../tests/summarize_trace.py) 按端点求平均。
在包含低精度扫描的统计口径下，AIC 的 Apply 从 2369.88 降至 1396.49 ms，
Gram 从 1959.84 降至 1483.16 ms，等待从 834.94 增至 1215.50 ms。
AIV 的局部旋转从 1441.98 增至 1507.93 ms，等待从 3722.81 降至 2588.96 ms。
最后一遍两种配置的扫描计数合计均为 19 次，其中自动档的 4 次扫描只更新
低精度副本。短前缀的工作量小于完整扫描。各端点并发运行，计数器分项不能直接相加。

## 测量方法

2026-12-26，CANN 8.2.RC1，Release，单次 MIX 启动，20 AIC、40 AIV。
[最终版环境](fp16e/environment.txt) 的计时和精度验证使用物理卡 6（ACL 0）。
[调参版](fp16d/environment.txt) 在卡 6 比较开关，在卡 7（ACL 1）验证完整输出。
最终版最初在卡 7 验证时遇到并发负载，aclrtMalloc 返回 207001。
这次未启动求解，不计入统计。两张卡各自串行执行本项目的任务。
设备共享，结果只代表这些输入及当时的负载。
计时取 ACL 流事件，含半精度转换、排序、QR、刷新和主求解。主机采样、
上传下载、文件操作和 CPU 验证在计时外。主求解轮数含短前缀和粗阶段，
单独记录的 FP16 扫描不占用主求解预算。

```bash
./build/cgesvdj_main 0 8192 8192 input output \
  --block 32 --basis-steps 2 --initial-sweeps 0 --fp16-sweeps auto \
  --band-passes 5 --band-cycle on --pipeline on --coarse-sweeps 2 \
  --coarse-tolerance 1e-3 --coarse-hf32 on --tolerance 2e-6 \
  --compute-u off --compute-vh off --repeat 3
```

将 `auto` 换为 `0` 即得关闭预处理的对照。完整输出验证打开两侧向量，
每例执行一次。4096 阶随机输入用 NumPy 1.26.4 的 default_rng(20261226)
依次生成实部和虚部的 float32 标准正态矩阵。8192 阶沿用
[原随机输入](../cube-negative-imag-20261225/README.md)，第二个种子 20261227
按 4096 阶的相同方法生成。固定几何谱沿用
[生成脚本](../../tests/generate_optimization_inputs.py) 的保留输入。

## 精度检查

随机矩阵的参考谱用 CPU NumPy 1.26.4 将原 complex64 输入提升为 complex128
后运行 `np.linalg.svd(a, compute_uv=False)` 得到。固定谱用生成时指定的
奇异值作参考。大矩阵的向量质量由 [benchmark_retained.py](../../tests/benchmark_retained.py)
调用 [accuracy](../../tests/benchmark_compare.py) 检查，每组使用 16 个探针。
两侧等距性误差要求小于 5e-4，谱、正反向重构和左右三元组误差要求小于
8e-5，同时检查收敛标志、有限性、降序及非负性。表中等距性和三元组取两侧较大值。

| 输入 | FP16 轮数 | 相对谱误差 | 重构探针 | 等距性探针 | 三元组探针 |
|---|---:|---:|---:|---:|---:|
| [4096 随机](fp16e/verified-4096/4096x4096-cond4847.27/cgesvdj-0.result.json) | 1 | 4.67e-6 | 1.09e-5 | 3.89e-5 | 4.09e-5 |
| [8192 随机](fp16e/verified-8192/8192x8192-cond14094.3/cgesvdj-0.result.json) | 4 | 2.02e-6 | 6.29e-6 | 5.29e-5 | 5.22e-5 |
| [4096 条件数 100](fp16e/prescribed-4096/4096x4096-cond100/cgesvdj-0.result.json) | 0 | 3.20e-6 | 8.51e-6 | 3.87e-5 | 4.11e-5 |
| [4096 条件数 10000](fp16e/prescribed-4096/4096x4096-cond10000/cgesvdj-0.result.json) | 0 | 1.49e-6 | 4.96e-6 | 3.81e-5 | 4.18e-5 |
| [8192 条件数 100](fp16e/prescribed-8192/8192x8192-cond100/cgesvdj-0.result.json) | 0 | 6.87e-6 | 1.58e-5 | 5.58e-5 | 6.00e-5 |
| [8192 条件数 10000](fp16e/prescribed-8192/8192x8192-cond10000/cgesvdj-0.result.json) | 0 | 3.33e-6 | 8.93e-6 | 5.47e-5 | 5.92e-5 |

最终版通过 [16 项 CPU 测试](fp16e/unit.log) 和 [11 个 FP16 数值用例](fp16e/check_fp16.json)，
包括奇数宽高、1024 列外的尾块、秩亏、全零和重复调用。另检查了主求解
预算为零时的返回码以及无效参数拒绝。相同设备静态库的调参版通过
[29 个扩展用例](fp16d/check_blocked_extended.json)，含逐列路径、流水模式和缓存重置。

```bash
python3 tests/source_manifest.py --check
python3 -m unittest discover -s tests -p 'test*.py' -v
OPENBLAS_NUM_THREADS=4 python3 tests/check_fp16.py build/cgesvdj_main --device 0 --output fp16.json
```

## 如何选择轮数

PACO 的实数预处理用于估计初始方向。复数版本用 16 个等分区间中点列，
将归一化 Hermitian 内积的模平方在有效列对上取平均，再乘短边 K。
K 小于 512 直接跳过采样。4 个以上采样列的平方范数不超过样本最大值的
2⁻²⁰、峰值相关系数至少 0.999 或至多 1e-5 时跳过。得分大于 1.8
或小于 0.5 的输入也跳过。2048 阶的三次计时中位数从 241.27 ms
变为 239.93 ms，收益很小，故自动档只在 K 至少 4096 时启用。
0.5 是对弱相关输入的保守限制，未对整个阈值区间做系统搜索。

调参版 [fp16d](fp16d/SOURCE_MANIFEST.json) 使用相同的设备源码和 1e-3
试算阈值，自动档在 4096 阶选 1 轮、8192 阶选 2 轮。其余轮数
用显式参数测试。下表单位为 ms，取三次中位数。
最终版只调整了主机的 8192 阶自动档，两个版本的设备静态库 SHA-256 一致。

| 随机输入 | 0 轮 | 1 轮 | 2 轮 | 4 轮 |
|---|---:|---:|---:|---:|
| 4096 | 962.94 | 941.71 | 953.73 | 980.92 |
| 8192 | 6427.52 | 5861.30 | 5649.73 | 5439.91 |

8192 阶第二个种子单次复核中，0、2、3、4 轮依次耗时 6363.09、5620.02、
5516.82、5386.98 ms。相同规模的固定几何谱不适合照搬此参数。条件数 100
和 10000 时，强制 2 轮分别从 5341.56、4540.44 ms 增至 5507.68、
5042.51 ms。自动档依据相关性跳过两例。

较早的 [fp16a](fp16a/SOURCE_MANIFEST.json) 未排序试算方向，4096 阶随机
矩阵上反而变慢。[fp16b](fp16b/SOURCE_MANIFEST.json) 增加排序和归一化，
并增大半精度分块。[fp16c](fp16c/SOURCE_MANIFEST.json) 将试算阈值从
1e-2 降到 1e-3。早期试验均在物理卡 7 执行，不与物理卡 6 的时间混算。
