# cgesvdj 复数单边 Jacobi SVD

Ascend 910B3 上的单个 complex64 矩阵薄 SVD，满足 A≈U diag(sigma) Vᴴ。基于本仓库 `paco-mixed-only` 的混合启动、同步和 FP32 Cube 组件，参考服务器 `server` 上 `cgeqrf`、`cpotrf` 的复数实虚分离实现。

在 910B3 上使用 `--plan adaptive-v2` 可按形状、列相关性、收敛情况和输出需求选择执行路径。支持 1..8192 的复数方阵和矩形矩阵，输入与薄 SVD 输出格式不变。参见[4096、8192 阶与 PACO 的同卡对照](evidence/large-910b3-20261226/README.md)和[首版 v2 的形状分流测试](evidence/adaptive-v2-20261226/README.md)。

为兼容既有脚本，省略参数仍使用 `--plan adaptive`。该版本对短边 K≥512 的通用输入联合决定 FP16 预处理轮数和 QR 选基步数，并按形状选用 FP32 乘法后端。小矩阵、K=512 的非方阵以及显式关闭分块或选基的配置保留原流程。

分块路径由 AIC 生成 64×64 复数 Gram 并更新 B、V，AIV 求局部复数 Jacobi 旋转。采样、选基、跨轮流水和终检都在单个 MIX kernel 内完成。`--plan legacy` 恢复上一版本的参数行为。`--block 0` 显式使用逐列 AIV 路径。

2026-12-26 的[同卡对照](evidence/blocked-overlap-20261226/README.md)中，分块路径采用双槽写回和两对预取。使用下方 8192 阶配置并关闭向量文件输出时，条件数 100 和 10000 的 4096 阶 kernel 耗时中位数下降 19.57% 至 20.26%，8192 阶下降 12.73% 至 13.38%。每组各测三次，基线为本轮开始时的版本。

开启完整输出后，本轮 8192 阶条件数 100、10000 的复数与实数耗时比分别为 3.569、3.654，两侧输出均通过精度检查。每组在共享设备上各测一次，不能保证其他输入和负载下的时间上限。参数、历史对比与验证范围见 [优化报告](docs/OPTIMIZATION.md)。逐列路径的历史对比保留在 [对比报告](docs/COMPARISON.md)，接口见 [设计文档](docs/DESIGN.md)。

## 构建

在装有 CANN 8.2.RC1 的 Linux 服务器执行以下命令。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j6
```

工程无需其他目录的源文件，构建目标为 `cgesvdj_main`。测试依赖 Python 3 和 NumPy。

## 输入与输出

`input/A_batch.bin` 为 M×N 个行主序 complex64 数，无文件头。每个复数依次存放 FP32 实部、虚部，与 NumPy `np.complex64.tofile` 一致。

```bash
mkdir -p input
python3 - <<'PY'
import numpy as np
rng = np.random.default_rng(7)
a = (rng.normal(size=(65, 33)) + 1j*rng.normal(size=(65, 33))).astype(np.complex64)
a.tofile('input/A_batch.bin')
PY
./build/cgesvdj_main 1 65 33 input output --plan adaptive-v2
```

位置参数依次为 ACL 逻辑设备、M、N、输入目录、输出目录。示例设备号 1 对应本次服务器可见的物理 NPU 7，部署到其他环境时需核对映射。请使用专用输出目录，同名结果会覆盖。

令 K=min(M,N)。

| 文件 | 内容 |
|---|---|
| sigma.bin | K 个降序非负 FP32 奇异值 |
| U.bin | M×K 行主序 complex64 薄 U |
| Vh.bin | K×N 行主序 complex64 薄 Vᴴ，含共轭 |
| metrics.json | 收敛、扫描次数、弱列数、各遍 kernel 时间 |
| trace.csv | 最后一遍的每 AIC/AIV 计算、传输及等待计数 |

读取结果与重构示例如下。

```python
import numpy as np
m, n = 65, 33
k = min(m, n)
u = np.fromfile('output/U.bin', np.complex64).reshape(m, k)
s = np.fromfile('output/sigma.bin', np.float32)
vh = np.fromfile('output/Vh.bin', np.complex64).reshape(k, n)
reconstructed = (u * s) @ vh
```

## 参数

| 参数 | 默认值 | 含义 |
|---|---|---|
| --cores | 20 | 使用 1..20 个逻辑核，每核固定 1 AIC、2 AIV |
| --max-sweeps | 100 | 主求解的扫描上限，0 只做最终检查，单独指定的 FP16 预处理和 QR 仍会执行 |
| --tolerance | 1e-6 | 显著列间归一化相关性阈值 |
| --weak-relative | 1e-6 | 相对最大奇异值的弱方向补全阈值 |
| --refresh | on | 是否在前两轮后进行 Cube A·V 刷新 |
| --compute-u | on | 是否将 U 写入文件 |
| --compute-vh | on | 是否将 Vᴴ 写入文件，兼容别名 --compute-vt |
| --repeat | 1 | 完整独立求解次数，每遍各启动一次 kernel |
| --plan | adaptive | adaptive-v2 增加按形状、输入和输出分流。adaptive 联合选轮、选基和选择乘法。legacy 保留原参数行为 |
| --block | 自适应时 32，其余 0 | 0 为逐列路径，32 为配对两个 32 列块的路径 |
| --basis-steps | 自适应时 1..3，其余 0 | 手动设 1..4 步需要 block 32、20 核与 refresh on。0 关闭选基和联合计划 |
| --basis-product | 自适应时按形状，其余 fp32 | 可指定 fp32 或 structured-fp32，后者要求 K≥512 且为 128 的倍数，否则回退 fp32 |
| --fp16-sweeps | 自适应时 auto，其余 0 | 0 跳过，1..4 在联合计划内固定轮数，auto 使用设备建议上限并允许早停。正值要求启用 QR 选基 |
| --band-passes | 0 | 0..8 次较短 XOR 匹配前缀，之后恢复完整匹配，需要 block 32 与 refresh on |
| --band-cycle | off | 实验性轮换短前缀的 XOR mask，仍以完整匹配确认最终收敛 |
| --pipeline | 自适应时 on，其余 off | off 使用三次轮内屏障，round 使用一次，on 使用块完成版本连接相邻轮 |
| --skip-unchanged | on | 缓存无旋转块对的版本，块变化后失效 |
| --initial-sweeps | 自适应时 0，其余 2 | 分块路径刷新前的扫描数，取 0..8 |
| --local-sweeps | 1 | 每个局部 Gram 的 Jacobi 遍数，取 1..4 |
| --coarse-sweeps | 0 | 短前缀之后继续使用粗阈值的完整扫描数，取 0..8，最终恢复 tolerance |
| --coarse-tolerance | 1e-3 | 早期粗阶段阈值，实际使用其与 tolerance 的较大值 |
| --coarse-hf32 | off | 仅在粗阶段 Gram 使用 HF32，Apply、QR、刷新和最终精化保持 FP32 |

关闭输出文件开关可减少下载和文件 IO。`adaptive-v2` 还会跳过不需要的最终向量写出、补全及部分旋转累积。关闭的向量文件会从指定输出目录删除。

返回码 0 表示收敛，1 表示参数、IO、ACL 或设备错误，2 表示达到扫描上限仍未收敛。返回 2 时仍保存当前结果和 metrics。

输入 NaN/Inf 会被拒绝。主机按二次幂缩放输入，设备求解后恢复奇异值尺度。FP32 范围外的奇异值会报错。全零输入返回薄单位基。非零秩亏输入保持舍入级尾部奇异值，并补全弱方向，弱方向不唯一。

弱方向补全会影响低于指定阈值的真实尾部向量，约 1e-7 倍初始最大列范数以下的相对谱精度也受到 FP32 归约与判据下限限制。请同时检查重构、两侧正交性和三元组残差。

kernel_ms 为 ACL 流事件时间，排除输入打包、上传、下载与文件操作。repeat 的结果来自最后一遍，metrics 保存每遍记录。trace 中更细的统计口径见设计文档，不将计数器分项当作可直接相加的端到端耗时。

## adaptive-v2 选路

令 H=max(M,N)、K=min(M,N)。运行后可从 `metrics.json` 的 `route` 查看实际路径，`plan_reason` 表示采样分类，`adaptive_active` 表示是否启用了 16 列联合采样。形状直接决定的路径无需采样。

| 条件，按表中顺序选择 | route | 设备工作 |
|---|---|---|
| H≤32 | micro-aiv | 单 AIV 常驻 UB，复用 BatchedCgesvdj 的行旋转和环形排列 |
| 64≤K≤512 且 H≥2048 且 H≥4K | rect-qr | 对 A 或 Aᴴ 做一次复数 Householder QR，在紧凑 R 上求解 |
| 其余 192≤K≤512 的矩形 | blocked-basis | 一步 Gram 选基，刷新后分块精化 |
| 联合采样判定近正交 | direct-check | 跳过选基、初始刷新和粗扫描，以完整 FP32 扫描确认并修正 |
| 其他符合联合采样条件的输入 | joint | K 为不小于 1024 的 2 的幂且预算至少 12 时，先做 5 次轮换带状扫描（4096 阶方阵为 3 次）和最多 2 次粗扫描 |
| 其他默认形状 | column | 保留逐列求解 |

以上自动策略使用 20 核配置、`--refresh on`、正扫描预算且未开启内部调试。手动指定分块、选基、FP16、流水线、局部扫描、缓存或粗扫描选项时，沿用原计划对手动参数的解释，避免自动策略覆盖实验设置。微矩阵实际只启动一个 AIV。其余路径每遍求解仍只启动一次 MIX 内核。修改 ABI 后需完整重编译。

对于 `rect-qr`，长侧向量指高矩阵的 U 或宽矩阵的 Vᴴ。需要该向量时由原始输入与短侧向量重算长侧，并在剩余预算内按原容差精化。不需要时直接输出 R 的结果。微矩阵与批量版采用相同的行视图，高矩阵在打包时共轭转置。精确零或弱方向在主机端补全，未计入 ACL 事件时间。

### 4096 和 8192 阶方阵

在上述自动条件下，扫描预算至少 12 次时启用大方阵流水线。粗阶段分别限定在相距 12、32 个列块以内，精化和终检仍检查全部块对。AIC 预取下一轮的 Gram，AIV 在稀疏块对上直接构造互不相交的旋转。4096 阶采样为 concentrated 且评分低于 6 时执行 3 步选基。详见[配对、同步与精度保障](docs/BLOCKED_OPTIMIZATION.md#4096-和-8192-阶流水线)。

```bash
./build/cgesvdj_main 0 4096 4096 input output --plan adaptive-v2 --repeat 3
```

`metrics.json` 的 `large_pipeline` 和 `coarse_radius_blocks` 记录实际配置，`sweeps.csv` 记录最后一遍求解的逐轮耗时和活跃块对数。整次求解仍按 `runs[].kernel_ms` 计时。升级到 ABI 7 时请在新构建目录中重新编译主机与设备代码。

## 联合自适应与 FP16 预处理

只传入设备、尺寸和输入输出目录即可使用默认计划。短边 K≥512 时，除 K=512 的非方阵外，默认启用 20 核、block 32、零次初始扫描和异步流水线。显式选择其他核数、refresh off、block 0 或 basis-steps 0 时不启动联合计划。以下为对照测试使用的调优参数，终检阈值显式设为 2e-6。

```bash
./build/cgesvdj_main 1 8192 8192 input output \
  --plan adaptive --block 32 --initial-sweeps 0 \
  --band-passes 5 --band-cycle on --pipeline on --coarse-sweeps 2 \
  --coarse-tolerance 1e-3 --coarse-hf32 on --tolerance 2e-6
```

设备采样 16 列，以复内积的模估计相关性。近正交、分级明显、近似线性相关或相关性集中的输入跳过 FP16。其余输入在 K<1024 时最多做 1 轮，在 K=8192 时最多做 4 轮，其他尺寸最多做 2 轮。QR 使用 1 至 3 步。选基后端只在 K≥1024 且能被 128 整除时自动选择 structured-fp32，其余使用 fp32。手动指定 `--fp16-sweeps`、`--basis-steps` 或 `--basis-product` 只覆盖对应项。例外是显式指定 0 步 QR 会关闭整个联合计划。

`metrics.json` 记录 `adaptive_active`、`plan_reason`、`sample_small`、`sample_max_cos`、`fp16_score`、`fp16_cap`、`basis_steps`、`basis_product` 和实际利用对称性的 `structured_gram_steps`。每次执行分别记录 `probe_ms`、`fp16_sweeps`、`fp16_ms` 和主求解的 `sweeps`。联合计划的 `kernel_ms` 包含采样和预处理。实现见 [分块协议](docs/BLOCKED_OPTIMIZATION.md)，实测见 [联合计划对照](evidence/joint-adaptive-20261226/README.md)。

要复现[上一版本的 FP16 选轮](evidence/fp16-seed-20261226/README.md)，将上述命令的 `--plan adaptive` 换为 `--plan legacy --basis-steps 2 --fp16-sweeps auto`。此时由主机选轮，未显式开启时默认关闭 FP16。

## 验证

```bash
python3 -m unittest discover -s tests -p test_reference.py -v
python3 -m unittest discover -s tests -p test_benchmark_compare.py -v
python3 -m unittest discover -s tests -p test_blocked_math.py -v
OPENBLAS_NUM_THREADS=4 python3 tests/check_adaptive.py ./build/cgesvdj_main --device 1 --output adaptive.json
OPENBLAS_NUM_THREADS=4 python3 tests/check_fp16.py ./build/cgesvdj_main --device 1 --output fp16.json
OPENBLAS_NUM_THREADS=2 python3 tests/check_device.py ./build/cgesvdj_main --device 1 --suite smoke --csv smoke.csv
OPENBLAS_NUM_THREADS=2 python3 tests/check_device.py ./build/cgesvdj_main --device 1 --suite full --csv device.csv
OPENBLAS_NUM_THREADS=2 python3 tests/check_device.py ./build/cgesvdj_main --device 1 --suite large --csv large.csv
OPENBLAS_NUM_THREADS=2 python3 tests/check_extended.py ./build/cgesvdj_main --device 1 --csv extended.csv
OPENBLAS_NUM_THREADS=2 python3 tests/check_cli.py ./build/cgesvdj_main --device 1
OPENBLAS_NUM_THREADS=2 python3 tests/profile_device.py ./build/cgesvdj_main --device 1 --output profile
```

测试使用 complex128 NumPy SVD 作独立参考，检查奇异值、重构、U/Vᴴ 正交性、A V−U S 与 Aᴴ U−V S。覆盖复数相位、秩亏、零矩阵、1/2/7/20 核、奇数任务、重复调用、非收敛与非有限输入。CPU 参考代码仅供测试，算子不会调用 NumPy、LAPACK 或 CPU SVD。

原逐列路径已完成 64、512、4096、8192 阶和条件数 100、10000 的原生复数/实数对比。联合计划和其他优化路径的结果单独记录。

```bash
./build/cgesvdj_main 0 8192 8192 input output --plan legacy --block 32 --basis-steps 2 --band-passes 5 --band-cycle on --initial-sweeps 0 --pipeline on --coarse-sweeps 2 --coarse-tolerance 1e-3 --coarse-hf32 on --tolerance 2e-6
OPENBLAS_NUM_THREADS=2 python3 tests/check_blocked.py ./build/cgesvdj_main --device 1 --pipeline on --output blocked.json
OPENBLAS_NUM_THREADS=2 python3 tests/check_blocked_extended.py ./build/cgesvdj_main --device 1 --output extended-blocked.json
OPENBLAS_NUM_THREADS=4 python3 tests/check_delivery.py ./build/cgesvdj_main --device 0 --output delivery-smoke.json
python3 tests/profile_op.py --output private-profile -- ./build/cgesvdj_main 0 512 512 input-512 output-512 --block 32 --pipeline on
```

历史四倍目标的配置需要显式指定 `--plan legacy`。最终阈值为 2e-6，粗阶段阈值为 1e-3，只有粗阶段 Gram 启用 HF32。默认 tolerance 仍为 1e-6。64 阶推荐 `--block 0`，其余优化参数保持默认，避免分块和 QR 的小矩阵开销。

`profile_op.py` 使用 application replay，检查成功日志及有效 AIC/AIV PMU 表。插桩计时不进入性能对比。完整大尺寸采样可能失败，应检查 summary.json 的 valid 字段。
