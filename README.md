# Ascend 910B3 Jacobi SVD

[技术报告](TECHNICAL_REPORT.md)对照说明[单矩阵实现](TECHNICAL_REPORT.md#single)和[批量实现](TECHNICAL_REPORT.md#batch)，并给出[精度、性能与单次启动验证](TECHNICAL_REPORT.md#measure)及[复测步骤](TECHNICAL_REPORT.md#reproduce)。

**算法流程图**　[gesvdj](TECHNICAL_REPORT.md#flow-r) · [cgesvdj](TECHNICAL_REPORT.md#flow-c) · [batchedgesvdj](TECHNICAL_REPORT.md#flow-br) · [batchedcgesvdj](TECHNICAL_REPORT.md#flow-bc)

输入数值的有限性、峰值、缩放和分解前的相关性判定由各自的设备入口完成。主机按形状打包并执行输出后处理。可用 `python3 check_device_input.py --device 1 --invalid` 执行[设备输入专项](check_device_input.py)。

四个算子分别构建，均按原矩阵方向输出薄 SVD。令 `K = min(M,N)`，实数满足 `A ≈ U diag(σ) Vᵀ`，复数满足 `A ≈ U diag(σ) Vᴴ`。

| 算子 | 输入类型 | M、N 的范围 | 完整分解的向量文件 |
|---|---|---|---|
| [gesvdj](paco-mixed-only/README.md) | float32 | 1–8192 | `Q.bin` 是 U，另有 `Vt.bin` |
| [cgesvdj](cgesvdj/README.md) | complex64 | 1–8192 | `U.bin`、`Vh.bin` |
| [batchedgesvdj](BatchedGesvdj/README.md) | float32 | 1–32 | `Q.bin` 和 `Q_order.bin` 还原 U，另有 `Vt.bin` |
| [batchedcgesvdj](BatchedCgesvdj/README.md) | complex64 | 1–32 | `U.bin`、`Vh.bin` |

所有矩阵和向量的二进制数据文件均无文件头，按行连续存储，复数按实部、虚部交错。输入文件名为 `A_batch.bin`，单矩阵为 `[M,N]`，批量为 `[batch,M,N]`，同一批使用相同形状。输出的 `sigma.bin` 总是 FP32，默认非负降序，最后一维为 K。U 和 Vᴴ 的形状分别为 `[M,K]` 和 `[K,N]`，批量结果在最前面多一个 batch 维度。

## 每个请求只启动一次 kernel

四个程序均按形状在主机选择一个入口，每个有效求解请求只提交一次。单矩阵包括转置方向、QR、秩亏和只求谱的情况。批量程序将同一批所有矩阵交给这一条任务，包含宽度不同的尾批。`--repeat` 及批量复数版的 `--warmup` 均在设备内执行。`--jobs` 接收多条独立请求，每行各启动一次。`--plan-only` 只显示批量计划。

| 算子 | 单次请求选中的入口 |
|---|---|
| `gesvdj` | `mp_micro`、`mp_ring` 或 `blocked_jacobi_fused` |
| `cgesvdj` | `cgesvdj_micro` 或 `cgesvdj_kernel` |
| `batchedgesvdj` | `batched_gesvdj_square` 或 `batched_gesvdj_resident` |
| `batchedcgesvdj` | `batched_cgesvdj` |

`metrics.json` 中的 `kernel_launches` 应为 1。[启动检查](check_single_launch.py)另行执行 CANN `msprof`，遍历所有 `op_summary` 记录，要求每个请求恰好一条且名称匹配，再验证分解结果。`launch_ms` 是整次启动的 ACL 流事件时间，不含主机打包、传输、后处理和文件读写。单遍执行时，分解计时使用这个值。重复执行时按设备计数器采样，批量版使用每遍最慢 AIV 的时间，两种口径不宜直接混用。

## 构建和首次运行

目标为 20 个 AIC、40 个 AIV 的 Ascend 910B3。调优环境为 Linux aarch64、CANN 8.2.RC1（8.2.0.0.201）、CCEC clang 15.0.5、GCC 9.4.0、npu-smi 25.5.1。准备好 Ascend C、ACL、CMake 和 Python 3 + NumPy 后，在仓库根目录执行下列命令。设备号是 ACL 逻辑编号，请按实际可用设备调整。请保留根目录的共享头文件。四个工程通过相对路径使用[输入转换](svd_input.hpp)、[窄矩阵旋转](svd_narrow.hpp)、[环形配对](svd_ring.hpp)、[批量计时](svd_replay.hpp)、[会话管理](svd_session.hpp)、[批量后处理](batched_basis.hpp)、[小型复数矩阵布局](small_complex.hpp)、[块配对](svd_pairs.hpp)和[单向量归一化](svd_vector.hpp)。

```bash
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:$LD_LIBRARY_PATH
for op in paco-mixed-only cgesvdj BatchedGesvdj BatchedCgesvdj
do
    cmake -S "$op" -B "$op/build" -DCMAKE_BUILD_TYPE=Release
    cmake --build "$op/build" -j4
done
export OPENBLAS_NUM_THREADS=4
python3 verify.py --device 1 --suite smoke --also-values
python3 check_single_launch.py --device 1 --large --csv launches.csv
```

下列示例创建四份独立输入，全部显式请求左右向量。各程序接受 `--repeat N`，默认只计算一次。成功后请检查各自的 `metrics.json` 和进程退出码。

```bash
python3 - <<'PY'
from pathlib import Path
import numpy as np

rng = np.random.default_rng(42)
for name, shape, complex_input in [
    ("real", (513, 257), False), ("complex", (513, 257), True),
    ("batch-real", (41, 32, 17), False), ("batch-complex", (41, 32, 17), True)
]:
    folder = Path("demo") / name
    folder.mkdir(parents=True, exist_ok=True)
    x = rng.normal(size=shape).astype(np.float32)
    if complex_input:
        x = x + 1j * rng.normal(size=shape).astype(np.float32)
    x.tofile(folder / "A_batch.bin")
PY

paco-mixed-only/build/jacobi_svd_main 1 513 257 demo/real demo/real-out --compute-u on --compute-vt on
cgesvdj/build/cgesvdj_main 1 513 257 demo/complex demo/complex-out --compute-u on --compute-vh on
BatchedGesvdj/build/batched_gesvdj_main 32 17 41 --device 1 --input-dir demo/batch-real --output-dir demo/batch-real-out --compute-u
BatchedCgesvdj/build/batched_cgesvdj_main 32 17 41 --device 1 --input-dir demo/batch-complex --output-dir demo/batch-complex-out --compute-u
```

只求奇异值时，单矩阵将两个输出开关都设为 `off`，批量将 `--compute-u` 换成 `--values-only`。输入和输出应使用单独目录。输入须为有限值。极小奇异值的相对精度受 FP32 舍入、下溢和弱方向补全影响，只有可由 FP32 表示的谱才能写入文件。

## 连续处理多个输入

当同一个算子需要处理多个形状或多个输入目录时，可用 `--jobs` 让进程在同一个逻辑设备上复用 ACL 上下文和流。普通单次调用的参数保持不变。标准输入每行一项任务，各参数用制表符分隔，省去可执行文件名。程序直接解析参数，不执行 shell 命令。

```bash
{
    printf '1\t513\t257\tdemo/complex\tdemo/u-and-v\n'
    printf '1\t513\t257\tdemo/complex\tdemo/values\t--compute-u\toff\t--compute-vh\toff\n'
} | cgesvdj/build/cgesvdj_main --jobs
```

每项任务结束后，标准输出另起一行写 `SVD_RESULT`、制表符、退出码。遇到首个非零退出码即停止处理。文件及中间工作区按任务独立释放，关闭标准输入后进程退出并释放 ACL 资源。

## 对照和回归

[verify.py](verify.py) 使用固定随机种子。每组输入生成一条 JSON，记录每次设备时间、设备中位数、整次进程耗时以及该组最差误差。`--baseline` 指向另一棵以相同目录结构构建的工作树时，两个版本使用相同输入和独立输出。`speedup` 是基线与当前设备中位数之比。不要将包括文件读写、设备初始化、传输和多次执行的 `process_ms` 当作单次内核耗时。

```bash
python3 verify.py --device 1 --suite stress --reuse --also-values > stress.jsonl
python3 verify.py --device 1 --suite bounds --reuse --also-values > bounds.jsonl
python3 verify.py --device 1 --suite all-small --reuse --also-values > all-small.jsonl
python3 verify.py --device 1 --suite all-batched --reuse --also-values > all-batched.jsonl
python3 verify.py --device 1 --suite all-stress --reuse --also-values > all-stress.jsonl
python3 verify.py --device 1 --suite vectors --reuse --also-values > vectors.jsonl
python3 verify.py --device 1 --suite narrow --reuse --also-values --also-sides > narrow.jsonl
python3 verify.py --device 1 --suite dependent --reuse --also-values --also-sides > dependent.jsonl
python3 verify.py --device 1 --suite completion --reuse --also-values > completion.jsonl
python3 verify.py --device 1 --suite collinear --reuse --also-values > collinear.jsonl
python3 verify.py --device 1 --suite throughput --reuse --repeat 1 > throughput.jsonl
python3 verify.py --device 1 --suite rectangular --reuse --also-values > rectangular.jsonl
python3 verify.py --device 1 --suite tiles --reuse --also-values > tiles.jsonl
python3 verify.py --device 1 --suite large --repeat 3 > large.jsonl
python3 verify.py --device 1 --suite smoke --repeat 5 --ops cgesvdj --baseline /path/to/other-build > comparison.jsonl
```

- `--reuse` 为当前版本按算子复用进程，报告每项的 `request_ms`，首项包含 ACL 初始化。对照版本仍使用单次进程。加上 `--warmup 2 --repeat 5` 可丢弃最初 2 个设备样本并保留后续 5 个。
- `all-small` 遍历两个单矩阵算子 M、N 均不超过 32 的全部形状。
- `bounds` 覆盖长边 8192 的宽高矩阵、分流边界、秩亏、非整块尺寸，以及批量尾块和多波次。`all-batched` 对两种类型各遍历 1,024 种形状，每个批次包含随机、零、单位、相关、缩放和分级样本。
- `stress` 覆盖秩一、重复行列、整体放缩 2 的 ±100 次幂、相差 15 个数量级的列和重复奇异值。两个单矩阵算子各 90 组，批量算子各 13 组。
- `all-stress` 将六类压力输入应用于所有 1 至 32 的行列组合。单矩阵每个算子 6,144 组，批量版每个算子 3,072 组，分别使用 batch 8、10 和 12。
- `vectors` 检查实数和复数行向量、列向量，覆盖 1 至 8192 的 15 个长度、零、极小值、极大值和可表示的次正规数。
- `narrow` 覆盖 1236 组窄矩阵及其转置。`dependent` 的 52 组输入含采样外重复列、退化谱、基数进位边界和缺失的内部坐标。`completion` 的 38 组输入覆盖矩形 QR 和正交补。`collinear` 含 45 组严格共线、接近秩一和仅采样列共线的输入。
- `--also-sides` 分别验证只求左侧向量或只求右侧向量，检查正交性、特征方程和输出文件清理。单侧特征方程相对残差的门限为 `2e-4`。
- `rectangular` 检查高、宽两种方向的投影，包含常数列和随机正负号长列。`tiles` 覆盖 64 和 128 对齐边界、长边为 8192 的非整块矩阵及四类退化输入。
- `large` 包括 4096、8192 阶随机方阵、8192×8191 和 8191×8192，以及两个带已知谱的 8192 阶样本。需要预留数 GiB 显存、主存及临时磁盘空间，可通过 `--scratch` 指定临时目录的父目录。
- K ≤ 512 使用 FP64 或 complex128 参考谱、完整重构、两组三元组关系和两侧正交性。K > 512 使用 16 列双精度随机探针检查正向和伴随重构、两组三元组关系、左右等距性，对有解析谱的输入另查谱误差。探针是抽查，无法代替完整残差或逐个奇异值的误差界。
- 可给任意测试加 `--full-large`，对 K > 512 以双精度分块核对全部重构项和两侧奇异向量关系，并计算 `‖UᴴU−I‖F/√K`、`‖VᴴV−I‖F/√K`。这项测试的主机耗时远高于探针检查，不计入设备样本。大尺寸随机输入的参考谱需要另行生成，见[大矩阵对照](cgesvdj/tests/benchmark_large.py)。
- 相对谱误差、重构和三元组误差的门限为 `8e-5`，正交性为 `5e-4`。`--also-values` 还检查仅求谱与完整分解的一致性和过期向量文件。测试对每个矩阵独立归一化，避免大幅值矩阵掩盖小幅值样本。

## 910B3 本次验证

将输入预计算移入原有 kernel 后，四个算子共通过 13,490 组常规输入、37,124 次求解，每次请求均报告一次启动。另有 71 个有效输入专项和 28 个非法输入拒绝用例通过。CANN `msprof` 独立检查了 8 个入口的 48 个请求，每个请求均只有一条设备任务，包括两个单矩阵算子的 8192×8192 输入。大矩阵本轮使用随机探针。各版本的[复测范围、计时中位数与精度约束](TECHNICAL_REPORT.md#measure)分开列出。

## 910B3 历史基线

以下结果来自[设备预计算迁移前的 f68f0bd](https://github.com/Be4ver/svd/commit/f68f0bd565818f3a235a2ed1ab211bbc36c6392d)。新版本将输入准备计入设备启动时间，迁移后的验证见[技术报告](TECHNICAL_REPORT.md#measure)。

使用上述环境和同一台机器，旧版为早期优化前的工作区版本。求完整薄 SVD，实数使用 `adaptive`，复数使用 `adaptive-v2`。下面的高斯输入在两个版本上逐字节相同。每版交替跑 3 个新进程，每次 `--repeat 1`，取 ACL 流事件耗时的中位数。这些时间不含主机打包、数据传输或文件读写。

| 算子 | 形状 | batch | 旧版 ms | f68f0bd ms | 用时变化 |
| --- | --- | --- | --- | --- | --- |
| gesvdj | 4096×4096 | 1 | 235.60 | 228.23 | 降低 3.1% |
| gesvdj | 8192×8192 | 1 | 1759.25 | 1720.33 | 降低 2.2% |
| cgesvdj | 4096×4096 | 1 | 718.74 | 572.08 | 降低 20.4% |
| cgesvdj | 8192×8192 | 1 | 4908.65 | 4125.06 | 降低 16.0% |

下面是连续处理批量输入时的 ACL 流事件耗时。每组丢弃前 3 个样本，取后 11 个的中位数。旧版在进程内发起多次计算，迁移前版本使用 `--jobs`，每次请求单独启动一次。两版均执行完整分解。在 32 阶、batch 320 时，实数与复数的设备时间分别增加了 3.2% 和 3.7%。

| 算子 | 形状 | batch | 旧版 ms | f68f0bd ms | 用时变化 |
| --- | --- | --- | --- | --- | --- |
| batchedgesvdj | 16×16 | 640 | 0.3909 | 0.3236 | 降低 17.2% |
| batchedgesvdj | 32×17 | 321 | 1.9874 | 0.6848 | 降低 65.5% |
| batchedgesvdj | 32×32 | 320 | 0.5189 | 0.5357 | 增加 3.2% |
| batchedgesvdj | 32×32 | 2241 | 3.5140 | 3.4390 | 降低 2.1% |
| batchedcgesvdj | 16×16 | 640 | 0.5499 | 0.4656 | 降低 15.3% |
| batchedcgesvdj | 32×17 | 321 | 0.5110 | 0.5332 | 增加 4.4% |
| batchedcgesvdj | 32×32 | 320 | 1.3799 | 1.4313 | 增加 3.7% |
| batchedcgesvdj | 32×32 | 2241 | 9.9824 | 9.7923 | 降低 1.9% |

另以独立进程测量每版的首个请求，使用相同输入，每版 11 次取中位数。32×32、batch 320 的实数用时从 1.176 ms 增至 1.316 ms，复数从 2.066 ms 增至 2.155 ms。首次请求受固定启动开销影响，这两组在预热后仍出现回退。

36 套回归共 26,182 组输入，覆盖 87,508 次求解。所有请求都记录了 1 次启动。70 组独立的 CANN `msprof` 测试覆盖 8 个入口和 100 遍核内重复，每组都只有一条设备任务。两个批量版各遍历了 1,024 种形状，另各测了 240 组不同阶数、批量和目标条件数的输入，最大批量为 16,384。

实数和复数单矩阵各做了 10 组大尺寸双精度全量复核，包含 4096 和 8192 阶方阵、8192×8191、8192×4096 及其转置。最大相对重构误差分别为 `4.69e-6` 和 `1.98e-5`。数值测试按代表性输入抽查，未在设备上穷举全部 8192² 种单矩阵形状。
