# 单矩阵 mixed Jacobi SVD

适用于 Ascend 910B3（20 AIC、40 AIV）。只处理一个实数 FP32 矩阵，M、N 均在 1 到 8192 之间。宽矩阵内部转置，输出仍对应原矩阵。

## 编译与运行

在 Linux 的本目录执行，示例假定逻辑设备号为 1，输入为 4096×320。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j6
./build/jacobi_svd_main 1 4096 320 ./input ./output --compute-u on --compute-vt on --repeat 1
```

位置参数依次为逻辑设备号、M、N、输入目录、输出目录。两个输出开关独立，默认 U 关闭、Vᵀ 开启。两者都关闭时只输出奇异值和指标。重复次数默认为 1。可通过下文的 `--basis-product` 和 `--basis-steps` 独立试验选基乘法与正交迭代次数。

输入文件为 `A_batch.bin`，按行连续存放 M×N 个 FP32 数，无文件头。请使用专用输出目录，程序会覆盖同名结果并清除已关闭的向量输出。令 K 为 M、N 中较小者。

| 输出 | 内容 |
|---|---|
| sigma.bin | K 个降序奇异值，FP32 |
| Q.bin | 薄 U，M×K，按行存放 FP32 |
| Vt.bin | 薄 Vᵀ，K×N，按行存放 FP32 |
| Q_order.bin | 请求任一向量时写入 0 到 K−1，int32，向量已经排序 |
| metrics.json | 收敛状态、各阶段轮数和耗时。单位为毫秒，排除输入上传和输出下载 |

正常收敛返回 0，运行错误返回 1，未收敛返回 2。全零输入在设备上直接生成零谱和所需的单位矩阵列或行。通用路径的全零输入记录 `prepare_ms` 和 `launch_ms`，`stream_ms` 为空。两边都不超过 32 的全零输入沿用小矩阵计时，Jacobi 轮数为 0。

## 一次调用只启动一个 kernel

原始 FP32 输入只上传一次。主机按形状、输出开关和命令行参数准备描述符与工作区，提交一次后等到整次求解结束才读回结果。两条路径互斥，`--repeat R` 在同一个 kernel 里循环，输出取最后一遍。通用路径的全零和非有限输入在检查后提前结束。

- **M、N 均不超过 32** 时使用 `mp_micro`。按长边向上对齐到 8、16、24 或 32。一个 AIV 在 UB 内完成输入检查、转置、补零、缩放、Givens QR、补偿投影、Jacobi、排序和零空间补全。
- **其他形状**使用 `blocked_jacobi_fused`，20 个 AIC 和 40 个 AIV 共同执行一个 MIX 任务。AIV 用 `DataCopyPad` 和 UB 清零处理尾块，用 `Mul` 按 2 的幂归一化，用 `Gather` 转置。设备读取采样结果，选择 FP16 扫描上限及投影步数，执行 QR、选基、补偿刷新、FP32 Jacobi、排序、向量回乘和缩放还原。发现极小尾值且请求短边向量时，在返回前完成额外的 Householder QR 和符号对齐。
- 选基和向量回乘使用片上 Cube 矩阵乘。补偿刷新将操作数展开为七层有符号 INT8 数字，每条反对角线对应一次完整 INT32 累加。打包路径并行计算七个输出平面，再由 AIV 合并。逐层路径复用一个平面。各阶段只在生产者完成后复用工作区。

`launch_ms` 是包含全部重复次数的 ACL 流事件间隔。`stream_ms` 在单次执行时记录该间隔，在多次执行时记录每一遍的设备计时器差值（910B3 上每毫秒 50000 个计数）。`prepare_ms` 和 `basis_completion_ms` 已计入设备时间，请勿重复相加。多次执行时 `operator_wall_ms` 为本次主机提交至同步的耗时均值。启动次数可以用 [msprof 回归测试](tests/check_single_launch.py) 独立核对。

[单次启动实测](evidence/single-launch/README.md)与[上一版多次启动记录](evidence/device/README.md)分别列出测量口径和结果。

## 联合自适应发布候选

默认使用 `--plan adaptive` 同时选择 FP16 预处理上限、选基步数和选基矩阵乘。适用于短边 K ≥ 512 且不走直接 QR 的通用路径。其余输入保留原流程。使用 `--plan legacy` 沿用原配置。两个计划均可单独指定 `--fp16-sweeps 0` 至 `4`、`--basis-steps 1` 至 `4` 和 `--basis-product`。手动设置只覆盖对应选项，选基次数仍受路径限制。

```bash
./build/jacobi_svd_main 1 4096 4096 ./input ./output --compute-u on --compute-vt on --plan adaptive
```

选轮使用输入较高方向的 16 个样本列。在近正交、明显分级、接近线性相关或相关性集中的输入上跳过 FP16。其他输入按短边选 1、2 或 4 轮上限，保留低精度早停。选基次数为 1 至 3 步。K ≥ 1024 且能被 128 整除时自动使用结构化 FP32，其余使用常规 FP32。规则和阈值见 [input_contract.hpp](src/input_contract.hpp)。设备用分块 FP32 归约取代主机 FP64 累加，临界值附近可能选择不同计划。FP32 收敛要求和补偿刷新保持不变。

在通用路径的 `metrics.json` 中查看 `plan`、`plan_reason`、`sample_small`、`sample_max_cos`、`fp16_score`、`fp16_cap` 和各遍的 `stage1_sweeps`。采样耗时已包含在 `prepare_ms` 中。`prepare_lane0_ticks` 记录 AIV 0 各阶段的设备计数器差值，包括两次跨核同步等待。固定次数覆盖时，`plan_reason` 仍描述输入特征，实际后端和轮数以各阶段记录为准。

以下为迁移前的历史选轮对照。910B3 上 39 个通用路径合成输入的设备耗时按输入等权的几何平均降幅为 14.84%。加入主机选轮和向量补全的求解估算降低 13.09%。两轮常驻文件调用合并后，按每个输入各计一次的总耗时降低 1.67%。灰度前应按真实形状、谱分布和服务调用方式复测。回退时指定 `--plan legacy` 并去掉其他覆盖选项。详见[技术报告 PDF](ADAPTIVE_REPORT.pdf)、[交互报告](ADAPTIVE_REPORT.html)和[实测记录](evidence/adaptive/README.md)。

## 自动选择

- 长边不超过 32 的所有形状使用单 AIV 专用内核。`logical_k` 为短边，`working_k` 为向上对齐的长边。此时 `metrics.json` 中的 `algorithm` 为 `aiv_givens_compensated`。
- 令 H = max(M, N)。矩形且 32 ≤ K ≤ 512 时，直接通过 R₀ᵀ 的 QR 初始化右基，做一次七层补偿右投影，保留三角因子进行 FP32 Jacobi 精化。工作宽度为 32 的倍数时采用打包投影，其余采用逐层投影。
- 其中 32 ≤ K ≤ 64 且 H > 64 时，工作宽度为 64。短边不足 64 时补零，按真实 K 修正最弱的八个方向并裁回原尺寸。只在请求短边向量时修正。仅原生 K = 64 且 H 按 64 对齐时，第二次矩形 QR 才尝试带数值检查的快速路径。
- 矩形且 192 ≤ K ≤ 512 时，FP32 精化前四轮采用反对角紧凑扫描，带宽为 max(1, ⌊块数/8⌋)，随后完整检查。其余 K ≥ 320 的分块求解保留原有的 ⌊块数/16⌋ 下限为 1 的带宽。64×64、320×320 等方阵不进入矩形优化。
- 原计划（`--plan legacy`）的其余通用流程先做 FP32 QR，默认一轮 FP16 初始迭代，再做投影、补偿刷新和 FP32 Jacobi 精化。K < 512 为 1 次投影，512 至 2047 为 3 次，2048 至 8191 为 4 次，8192 为 3 次。

可在 `metrics.json` 中核对 `logical_k`、`working_k`、`qr_seed`、`direct_factor`、`micro_finish`、`packed_projection` 及 `band_width`。全零输入和小矩阵另有独立的指标格式。

## FP16 预处理轮数

通用流程可选 `--fp16-sweeps 0` 至 `--fp16-sweeps 4` 精确控制预处理次数。0 跳过 FP16 Jacobi，第一步用 R₀R₀ᵀ 选基。正数强制执行指定轮数，方便做对照。选基步数、补偿刷新和 FP32 收敛判据保持不变。全零、小矩阵专用内核和直接 QR 初始化的矩形不执行这段预处理。

`--fp16-sweeps auto` 在原计划下为独立实验选项。在 1024 ≤ K ≤ 4096、实际选基后端为 FP32 且使用常规投影步数时，根据形状和输入行的相关性选择 0、1 或 2 轮。其他通用路径保留原默认设置。原计划省略该参数时不取样。使用 `--plan adaptive` 时，无论省略该选项还是指定 `auto` 都使用上面的联合决策。

通用路径在 `metrics.json` 中记录 `fp16_mode`、`fp16_sweeps`、`fp16_score`（未采样为 −1）。为兼容旧脚本，主机判断时间 `fp16_policy_ms` 保留为 0。每次求解的 `stage1_sweeps`、`stage1_active_pairs`、`stage1_fp16_ms` 分别为实测轮数、末轮活跃块对数和设备时间。无预处理时这三项为零，收敛以 FP32 阶段为准。

详见[轮数与精度实测](FP16_SWEEPS.md)和[可离线打开的分段对比页](FP16_SWEEPS.html)。

## 选基矩阵乘

将工作矩阵写成 A ≈ LB，L 的列正交。通用流程先用 FP16 Jacobi 得到近似右奇异向量 V̂，乘出 W = BV̂，再通过 QR 分解 W = ZR 得到正交基 Z。这个生成 W 的乘法就是本文所说的「选基矩阵乘」。理想情况下，BV̂ 的各列已经沿着 B 的左奇异向量，后面的 Jacobi 需要消去的行间相关性就很少。后续选基可使用 W = BBᵀ。更新 L ← LZ 和 B ← ZᵀB 保持乘积不变，补偿刷新会从原始输入重新计算相应的因子。最终奇异值来自 FP32 Jacobi。

矩形优化区间直接对 R₀ᵀ 做 QR 选右基，所以第一步 `w_ms` 是 0。此时仍需计算 AV，计时归入刷新阶段。

| `--basis-product` | 计算 W 的方式 |
|---|---|
| `fp32`（原计划默认） | AIC 直接计算完整的 FP32 行乘积，禁用 HF32。 |
| `rot128` | 使用两个 FP16 分量和 FP32 累加。首轮跳过 R₀ 的零块，后续轮对 B 编码一次，计算 BBᵀ 的上三角块并镜像。 |
| `structured-fp32` | 相同的三角和对称分块，直接读 FP32，作为区分精度和分块收益的对照。 |
| `hybrid` | 前面各步使用 rot128，最后一步使用结构化 FP32。只有一步时全程结构化 FP32。仅供显式对照。 |

三个分块后端用于有选基乘法且 K ≥ 512、K 能被 128 整除的输入。未对齐的尺寸使用补零后的完整 FP32 乘法。32 ≤ K ≤ 512 的矩形仍走直接 QR，方阵 K = 512 可手动指定分块后端。补偿刷新和正交基累积均在同一个 MIX 任务中执行。

通用求解路径在 K ≥ 512 时可指定 `--basis-steps 1` 至 `--basis-steps 4`，省略时沿用自动选择。减少次数可节省 QR 和更新开销，也可能增加最后的 Jacobi 轮数。先固定次数比较乘法后端，再在相同输入上比较次数。下例使用 4096 阶方阵，假定输入目录中已有对应的矩阵文件。

```bash
./build/jacobi_svd_main 0 4096 4096 ./input ./output --compute-u on --compute-vt on --repeat 5 --basis-product rot128 --basis-steps 4
```

通用路径的 `metrics.json` 用 `basis_requested`、`basis_product` 和 `basis_steps` 分别记录请求后端、实际后端和生成 W 的次数。直接 QR 的后端显示为 `none`。各步的 `projections[].product` 标明具体后端。分块乘法还记录 `reuse_pack`、`pack_ms`、`cube_ms` 和 `mirror_ms`，这些时间已计入 `w_ms`。小矩阵和全零输入仍有各自的指标格式。详见[选基乘法对照实验](BASIS_PRODUCT.md)。

## 零空间向量

行 Jacobi 由正交旋转累积长边向量，短边向量由旋转后的行归一化得到。对非零秩亏输入，零行不能归一化，极小行也可能只包含舍入噪声。程序在计算旋转判据时给平方范数设置下限，避免乘积下溢。小矩阵在 UB 内排除人工补零方向，并对弱方向做两遍修正 Gram–Schmidt 正交化。通用路径在最终回乘和写回时裁去补零，按需要在设备上打包弱谱对应的基、执行完整 Householder QR 并对齐符号。高矩阵和方阵补 Vᵀ 的行，宽矩阵补 U 的列。只输出薄分解约定的 K 个方向。

补全保留原始奇异值及已确定的主方向，不强制将小奇异值改成零。即使输入精确秩亏，FP32 结果也可能带有微小的非零尾值。零空间基不唯一，测试检查正交性、重构误差以及 AV₀ 和 AᵀU₀ 的残差，其中下标 0 表示零空间。

非零输入的 `metrics.json` 还记录了参与补全的方向数 `basis_completion_vectors` 和补全耗时 `basis_completion_ms`。这个数量不能用来推断矩阵的精确秩。补全只在需要短边向量且检测到极小尾值时执行。通用路径在每遍求解内部完成补全，单列最后一遍的补全时间。小矩阵在每次求解内完成，单列的 `basis_completion_ms` 为 0。

## 实测和回归

详见[短边优化、混合精度 GEMM 与秩亏实验](EXPERIMENTS.md)。默认采用自适应计划，保留七层补偿刷新。

在已加载 CANN 环境且装有 NumPy 的服务器上可直接测试。将设备号改为实际使用的逻辑设备号。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPACO_BUILD_TESTS=ON
cmake --build build -j6
./build/check_triangular_gram 0
python3 tests/check_single_launch.py ./build/jacobi_svd_main --device 0 --csv launch.csv
# 可选，验证接近 8192 的输入，需预留数 GB 显存和临时磁盘空间
OPENBLAS_NUM_THREADS=4 python3 tests/check_large_single.py ./build/jacobi_svd_main --device 0
OPENBLAS_NUM_THREADS=4 python3 tests/check_device.py ./build/jacobi_svd_main --device 0
OPENBLAS_NUM_THREADS=4 python3 tests/benchmark_device.py ./build/jacobi_svd_main --device 0 --csv device.csv
OPENBLAS_NUM_THREADS=8 python3 tests/check_adaptive.py ./build/jacobi_svd_main --device 0 --csv edge.csv
OPENBLAS_NUM_THREADS=8 python3 tests/benchmark_adaptive.py ./build/jacobi_svd_main --device 0 --cases 5 28 --output plans.csv
OPENBLAS_NUM_THREADS=8 python3 tests/benchmark_adaptive.py ./build/jacobi_svd_main --device 0 --study matched --cases 5 28 --output matched.csv
OPENBLAS_NUM_THREADS=4 python3 tests/check_rectangular.py ./build/jacobi_svd_main --device 0
OPENBLAS_NUM_THREADS=4 python3 tests/check_rank_deficient.py ./build/jacobi_svd_main --device 0
OPENBLAS_NUM_THREADS=4 python3 tests/check_basis_product.py ./build/jacobi_svd_main --device 0
OPENBLAS_NUM_THREADS=4 python3 tests/check_fp16.py ./build/jacobi_svd_main --device 0
OPENBLAS_NUM_THREADS=4 python3 tests/benchmark_fp16.py ./build/jacobi_svd_main --device 0 --shapes 2048x2048 --conditions 100 0 --settings 0 1 2 3 4 auto
python3 tests/benchmark_basis.py ./build/jacobi_svd_main --device 0 --rows 4096 --cols 4096 --steps 3 > basis.csv
```

`src/batch_qr` 中的底层 QR 组件由矩形求解复用。此工程没有批处理入口，也不依赖原工程目录。
