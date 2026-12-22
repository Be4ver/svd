# 910B3 自适应方案的实测数据

[技术报告](../../ADAPTIVE_REPORT.html) · [求解器用法](../../README.md) · [复测入口](../../tests/benchmark_adaptive.py)

所有数据来自本轮在 server 的同一台 Ascend 910B3 上对合成 FP32 输入的测量。逻辑设备号为 1，对应物理卡 7。使用 CANN 8.2.RC1 和 NumPy 1.26.4。主性能测试请求薄 U 和 Vᵀ。表中时间均以 ms 表示。实验没有固定整机负载或频率。

## 数据集与配对

| 文件 | 行数 | 用途 |
|---|---:|---|
| [pilot.csv](pilot.csv) | 376 | 选轮和选基次数初筛，7 种形状，各 5 个谱族。每组保留一次热运行 |
| [wider.csv](wider.csv) | 57 | 1024 至 8192 阶高斯输入，扩展到 4 轮。每组保留一次热运行 |
| [gemm.csv](gemm.csv) | 96 | 12 个校准输入 × 4 个后端 × 2 个顺序。固定选基两步和 FP16 轮数 |
| [release_samples.csv](release_samples.csv) | 344 | 39 个输入的主对照加 8 组 hybrid。每组按正、逆顺序分别预热一次并记录两遍 |
| [release.csv](release.csv) | 86 | 上表按 case、tag 分组的逐列中位数和完整分解精度。每组校验一次 U、σ、Vᵀ，另一顺序核对 σ 摘要 |
| [reuse.csv](reuse.csv) | 108 | 9 个输入 × 结构化 FP32、独立空间 hybrid、复用空间 hybrid × 2 次调用 × 2 遍热运行 |
| [ablation.csv](ablation.csv) | 234 | 第一轮独立选轮比较。每例使用相同的选基步数和后端，对照固定 0、1 轮及自动上限 |
| [matched.csv](matched.csv) | 468 | 另一轮完整对照。39 个输入 × 固定 0 至 4 轮及自动档 × 2 个顺序，均先预热一次 |
| [matched_accuracy.csv](matched_accuracy.csv) | 195 | 同轮对照中每个输入、每个实际轮数返回的一个完整分解。按 case、q 及 digest 与计时表关联 |
| [request.csv](request.csv)、[request2.csv](request2.csv) | 各 156 | 常驻进程每次请求只求解一遍。两次实验的输入和首个方案顺序相反。每个输入每个方案共 4 条请求延迟 |
| [kernel.csv](kernel.csv) | 28 | 三角 Gram 与稠密 Gram 的同精度逐元素对照。各运行 3 遍并抽查 FP64 点积 |
| [shape_policy.csv](shape_policy.csv) | 1 | 主机枚举 M、N 都在 1 至 8192 的全部有序尺寸，检查直接 QR、补齐宽度、手动后端回退和 61 个对齐短边的分组条件。只核对调度规则 |
| [edge.csv](edge.csv)、[final_edge.csv](final_edge.csv) | 各 48 | 两次边界回归结果相同，另有 8 项非法参数和非有限值检查。只有正常输入写入这两张表 |
| [cli.csv](cli.csv) | 20 | 全新 Release 构建直接执行命令行程序。编号 05 两种配置、28 三种配置，各 4 条热样本 |
| [cli_matched.csv](cli_matched.csv) | 12 | 正式 CLI 重放编号 05 的五个固定档和自动档，每档保留两个热样本 |
| [profile_pipe.csv](profile_pipe.csv)、[profile_repeat.csv](profile_repeat.csv) | 80、40 | 4096 阶编号 28 的逐核实测。首次整程序重放与 rot128 的第二次独立重放 |
| [profile_control.csv](profile_control.csv)、[profile_reruns.csv](profile_reruns.csv) | 14、4 | 采样与无分析器运行的收敛状态。profiled 为 1 时，求解时长含采集开销，不用于性能结论 |

### 输入与选项

- 初筛和后端比较使用种子 1381。初筛的 `c` 或后端对照的 `kind` 为 0 时使用高斯输入，正数为几何谱的目标条件数。`f`、`s`、`m`、`h` 分别代表普通 FP32、结构化 FP32、rot128 和 hybrid。例如 `h22` 表示 2 轮 FP16、2 步选基，最后一步用结构化 FP32。
- 其余性能表中 `case` 从 0 开始，对应 [CASES](../../tests/benchmark_adaptive.py)，随机种子为 7301 加编号。高斯为 `g`，等谱为 `ortho`，`flat` 为条件数为 3 的几何谱，`c2` 和 `c7` 为目标条件数 10² 和 10⁷ 的几何谱，`cluster` 为 1 和 10⁻⁵ 双簇。列分级输入 `d4`、`d7` 的列缩放跨度为 10⁴、10⁷，实际条件数见 `actual_cond`。`orthscaled` 为按二次幂分级的 Hadamard 矩阵。
- `legacy` 为原默认，`adaptive` 为联合决策。主表的 `ah--` 与 CLI 的 `hybrid` 均为联合决策加混合选基。主表中的混合对照使用独立编码空间。后续 `reuse.csv` 在同一进程交叉测试旧的 `private` 与发布候选的 `reuse`，并跟踪结构化 FP32。发布候选只在手动指定 rot128 或 hybrid 时使用混合精度乘法。自动配置不经过编码。
- `auto` 在两轮选轮对照中表示 `--plan adaptive`，各数字档是在同一计划上额外指定 `--fp16-sweeps`。旧实验中独立的 `--fp16-sweeps auto` 保留在原计划下。两个实验的选基策略不同。

## 字段和计算方法

| 字段 | 说明 |
|---|---|
| reason、score、max_cos、small | 决策分支、抽样相关性分数、最大绝对相关性、小范数列数。未抽样分数为 −1 |
| sw 或 q、cap、steps、high | 实际 FP16 sweep 数、允许上限、选基次数、FP32 sweep 数 |
| qr1、fp16 | 初始 QR 阶段（宽矩阵包含方向变换）、低精度 Jacobi |
| w、basis_qr、update、refresh | 所有选基矩阵乘、选基 QR、因子更新、补偿刷新 |
| stage2 | 上面四段的合计，汇总时避免重复相加 |
| pack、cube、mirror | 分块后端的 W 内部分段。cube 包括数据搬运、计算与写回。普通 FP32 只给出 W 总时间 |
| fp32、finish、total | 工作精度精化、排序回乘等收尾、从初始 QR 前到收尾后的流事件间隔 |
| policy、complete、completed | 每次调用的主机决策时间、额外向量补全时间和补全方向数。同一调用的热样本共享这两个时间 |
| wall、estimate、wall_estimate | 提交到同步与状态检查的墙钟时间。两种估算为 total 或 wall 的中位数加 policy 和 complete 的中位数 |
| resident_call_ms | 主对照整次调用含预热和两次热求解，两个热样本共用这个值。不能当作单次请求时间 |
| ms | 仅见请求表。从发送命令到常驻进程完成文件输出并读回指标。包括数据读写、分配和传输。预生成输入、运行时初始化、读谱校验不计 |
| res、ou、ov、srel | 相对重构 Frobenius 误差、两侧正交 Frobenius 误差除以 √K、奇异值谱的相对二范数误差 |
| max_srel、min_srel、smin | 对应每个参考值归一化后的最大相对偏差、最小奇异值的相对偏差及返回的最小奇异值 |
| digest | sigma.bin 的 SHA-256 前 16 个十六进制字符，用来复核测试重复性。摘要相同仅说明返回谱的校验值一致 |

逐列中位数之和与总时间中位数可有微差。原始样本对齐事件的误差门限为 0.01 ms。等权降幅按 1 − exp(mean(log(T新/T原))) 计算，合计降幅按 1 − ΣT新/ΣT原 计算。请求合并时先将两表堆叠，再对每个输入每个方案的 4 次调用取中位数。不要将两次实验的百分数直接平均。

## 复核

在工程根目录执行下列命令。第一条只需 Python 标准库，核对已保存的证据并输出报告中的主要数字。其余需要 CANN、NumPy 与已编译的程序。只想核对个别输入时，在性能命令末尾加 `--cases 5 28`。

```bash
python3 tests/verify_adaptive_evidence.py
g++ -std=c++17 -O2 -Wall -Wextra -Werror -Isrc tests/check_shape_policy.cpp -o check_shape_policy
./check_shape_policy
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
exe=./build/jacobi_svd_main
./build/check_triangular_gram 1
python3 tests/check_adaptive.py "$exe" --device 1 --csv check_edge.csv
python3 tests/benchmark_adaptive.py "$exe" --device 1 --output check_plans.csv
python3 tests/benchmark_adaptive.py "$exe" --device 1 --study ablation --output check_ablation.csv
python3 tests/benchmark_adaptive.py "$exe" --device 1 --study matched --output check_matched.csv
```

命令行复测对每个配置独立启动，输出未经聚合的设备时间和精度。在同一输入内按配置正序和逆序各执行一次。常驻测试复用了 ACL 运行时，测量边界与冷启动不同。全量测试包含多次 8192 阶 FP64 参考谱或重构检查，主机耗时与内存占用会明显高于设备求解。

## 逐核采集

在编号 28 的输入上分别选择 `structured-fp32` 和 `rot128`。设置 `--plan adaptive --fp16-sweeps 0 --basis-steps 2`。采集命令的前缀为 `msprof op --replay-mode=application --aic-metrics=PipeUtilization --kernel-name=mp_basis_mm --warm-up=0 --launch-count=2`，后接独立的私有输出目录和正式 CLI 命令。核计时使用 μs，MHz 取自 OpBasicInfo。管线比值沿用 PipeUtilization 的定义，每个核单独采集，多个管线可并行。

默认内核重放曾触发 QR 或投影完成检查，相关运行已排除。整程序重放后，首次 rot128 的次步出现平均核时间 5939.51 μs 大于任务时间 569.44 μs 的异常。保留原始记录，报告中的 rot128 两步都取自重采，结构化 FP32 取自首次整程序重放。无分析器的两组对照均正常收敛。异常的具体原因尚未确定。
