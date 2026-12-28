# BatchedCgesvdj

面向 Ascend 910B3 的批量 `complex64` 薄 SVD，支持 `1 ≤ M,N ≤ 32` 和正整数批量。采用 [BatchedGesvdj](../BatchedGesvdj/README.md) 的 AIV 常驻面板、循环配对和命令行约定。独立构建，实数算子不需要重新编译。

设 `K = min(M,N)`，每个矩阵满足 `A ≈ U diag(σ) Vᴴ`。所有复数均为行主序、实部和虚部交错的两个 FP32 数，与 NumPy `complex64` 兼容。输出直接给出排列一致的薄因子。

## 在服务器上运行

在仓库根目录执行。示例使用 ACL 逻辑设备 1，部署时根据可见设备选择。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:$LD_LIBRARY_PATH
cmake -S BatchedCgesvdj -B BatchedCgesvdj/build -DCMAKE_BUILD_TYPE=Release
cmake --build BatchedCgesvdj/build -j6
exe=BatchedCgesvdj/build/batched_cgesvdj_main

mkdir -p demo/input
python3 - <<'PY'
import numpy as np
rng = np.random.default_rng(7)
shape = (81, 17, 23)
a = rng.normal(size=shape) + 1j * rng.normal(size=shape)
a.astype(np.complex64).tofile('demo/input/A_batch.bin')
PY
"$exe" 17 23 81 --device 1 --input-dir demo/input --output-dir demo/out --compute-u
python3 - <<'PY'
import numpy as np
a = np.fromfile('demo/input/A_batch.bin', np.complex64).reshape(81, 17, 23)
s = np.fromfile('demo/out/sigma.bin', np.float32).reshape(81, 17)
u = np.fromfile('demo/out/U.bin', np.complex64).reshape(81, 17, 17)
vh = np.fromfile('demo/out/Vh.bin', np.complex64).reshape(81, 17, 23)
residual = (u * s[:, None, :]) @ vh - a
print(np.linalg.norm(residual) / np.linalg.norm(a))
PY
```

### 输入和输出

位置参数依次为 `M N batch`。输入为 `--input-dir` 下的 `A_batch.bin`，形状为 `[batch,M,N]`。默认输入、输出目录分别为 `input` 和 `output`。文件无头，长度必须精确匹配，各分量须为有限值。

| 文件 | 类型和形状 | 生成条件 |
|---|---|---|
| `sigma.bin` | FP32 `[batch,K]`，非负 | 总是 |
| `Vh.bin` | complex64 `[batch,K,N]`，已共轭转置 | 默认及 `--compute-u` |
| `U.bin` | complex64 `[batch,M,K]` | `--compute-u` 或其别名 `--compute-q` |
| `metrics.json` | 调度、收敛、整次启动和每遍设备时间、最后一次各阶段计数 | 成功完成 |

`--values-only` 只导出奇异值和指标，不能与计算 U 的选项组合。复数接口不输出实数版的 `B_rot.bin`、`Q_order.bin` 等中间量。请使用独立的输出目录。成功后会替换同名结果并清理本次不需要的旧向量文件。输入错误、设备错误或未收敛时程序非零退出，不发布部分批次。

| 参数 | 默认值 | 用途 |
|---|---|---|
| `--device` | 0 | ACL 逻辑设备号 |
| `--sort` / `--no-sort` | 降序 | 同步排列奇异值与左右向量，或保留 Jacobi 行序 |
| `--max-sweeps` | 80 | 1 至 200，包含最后一次无旋转扫描 |
| `--tol` | 5e-7 | 归一化行内积阈值，1e-8 至 1e-2。过小可能导致 FP32 迭代不收敛 |
| `--panel-width` | 0 | 自动分配。手动指定正数时固定宽度并关闭尾批拆分，上限见下文 |
| `--warmup` / `--repeat` | 0 / 1 | 同一次启动内预热 0 至 100 次、计时 1 至 100 次 |
| `--plan-only` | 关闭 | 只检查参数和打印调度，无需初始化设备 |

## 计算和数据流

[主机打包](panel.hpp)只转换布局。[AIV](kernel.cpp)逐矩阵检查有限性、归约峰值并按二的幂缩放。缩放指数追加在各面板的范数记录之后。宽矩阵和方阵取 `X=A/scale`，高矩阵取 `X=Aᴴ/scale`。只旋转 K 行。奇数 K 追加一个零行，列数按 8 个 FP32 对齐。有效数据的实部、虚部分成两个平面，行内按需追加从单位阵开始的变换 H。

[设备内核](kernel.cpp)计算 `B=HX`。对行 x 和 y，令 `a=xxᴴ, b=yyᴴ, g=xyᴴ, d=(b-a)/2`。若 `|g| > tol·√a·√b`，计算

```text
t = sign(d) g / (|d| + sqrt(d² + |g|²)),   sign(0) = 1
c = 1 / sqrt(1 + |t|²),   s = c t
x' = c x − s y
y' = c y + conj(s) x
```

每对共用缩放因子，比较缩放后的 |g|² 和 tol²ab，避免为门限单独开方。最后一轮省去下一轮才会使用的范数递推。K=1 时直接计算范数并输出。一次扫描覆盖每对行且恢复原行序。整个面板一轮无旋转才判定收敛。最终得到各行范数和按需归一化的 B。高矩阵取 `U=(B/σ)ᴴ, Vᴴ=H`，其他矩阵取 `U=Hᴴ, Vᴴ=B/σ`，式中 σ 为恢复缩放前的行范数。[主机后处理](../small_complex.hpp)恢复奇异值的尺度并做排序。对缩放后范数不超过 2⁻³⁰ 的行，设备给相对判定的分母设置下限，避免消去误差导致反复旋转。主机用[两遍复数投影](../batched_basis.hpp)修正这些方向，并为缺失的向量补全基。保留所有正范数，不按相对阈值截断。极端条件数下，FP32 舍入、平方下溢仍可能影响最小奇异值。超出 FP32 上界的奇异值会报错。

### 工程实现

主机用 AArch64 NEON 交错加载、4×4 转置和符号取反完成实虚分离与共轭打包，并行处理较大批次。恢复谱时用双精度处理设备返回的指数。每个线程只处理自己的连续面板区间，完成全部写入后才交给 ACL 或文件流。

- 使用 [实数版的 AIV-only 启动方式](../BatchedGesvdj/square_kernel.cpp)。一个请求只启动一次 `batched_cgesvdj`，使用 `min(40, 主组面板数)` 个 AIV，覆盖最多 20 核 × 2 AIV。每个 worker w 独占 `w + j·workers` 号面板，尾部补零。无 AIC 工作、共享队列和跨核等待。
- [面板布局](contract.hpp)为 `[实虚, 行对两侧, 对号, 矩阵, 列]`。每个 AIV 同时处理最多 128 个独立行对，UB 共 45,776 个 FP32 字。一般宽度上限为 `min(128/(order/2), 9216/(order*row_length))`，除法向下取整。两个复数面板交替读写，计算内积时用目标面板存放乘积，旋转写回时完成下一轮的排列。B 和 H 使用相同角度。
- 32×32 完整分解通常取宽度 4，batch 161～240 使用宽度 5 或 6。此时在额外的一个实数平面中暂存更新后的复数 x 行，原位更新 y，再完成环形置换。手动宽度上限为 6。对于多轮 32×32 分解，[主机调度](panel.hpp)可为剩余矩阵单独选择较窄的面板。`--plan-only` 显示总面板数、主宽度和尾批信息，`metrics.json` 的 `tail_width` 为 0 表示未拆分。
- 排序模式下，32 阶方阵先在 UB 中进行[复数 Givens QR](qr.hpp)，然后按反对角线次序配对。其余形状直接进入 Jacobi 迭代。宽面板每次稠密扫描开始时计算真实行范数平方，之后按 `a -= Re(conj(t) g)`、`b += Re(conj(t) g)` 更新并用 Gather 重排。最终输出范数始终从 B 重新计算。8、16、24 和 32 列的对齐归约参考[实数版分块归约](../BatchedGesvdj/small_rotation.hpp)。
- 阶数补齐到 32 时，宽度 1～8 均可在剩余旋转较少时转入[稀疏收尾](sparse.hpp)。内积直接跨过附加的 H 区域读取 B，循环移位跨界时分两段读取，无需在 UB 复制整块复数面板。每次检查全部循环距离，在同一矩阵中只旋转互不相交的行对。每次复查均计入扫描上限，若仍未收敛则回到稠密扫描，同一面板最多进入一次稀疏路径。仅当全量检查无活动行对时才报告收敛。
- `--values-only` 跳过 H、向量归一化、向量 GM 输出及其回传。默认模式下只有高矩阵需要累积 H。主机每个打包暂存区上限 32 MiB。整批输入在启动前传到设备，结果在同步后分块读回。`chunks` 是主机分块次数。尾批通过调整同一块 UB 的面板宽度执行。单遍执行时，AIV 读完自己的面板后可将向量写回原位置。多遍执行时额外保留原始输入。批量上限受可用内存和显存限制。
- MTE2 从 GM 读入私有 UB 后由本 AIV 的 `PIPE_ALL` 保证 Vector 可见。每次扫描用 [V_S 事件](../BatchedGesvdj/small_rotation.hpp)交给 Scalar 检查旋转数。归一化后等 Vector 完成，再由 MTE3 写出。写回和状态分别排空才复用 UB。每块状态预填无效值，按面板号和 worker 号核验。ACL 流同步完成后主机才能读取或开始下一次复用。

## 验证和性能复现

[单次启动检查](../check_single_launch.py) 会验证 `msprof` 导出的全部算子行，包括 batch=2241 的 32×32 完整分解。这个请求同时有主机分块、短尾、预热和多次重复。

```bash
g++ -std=c++17 -O2 -pthread BatchedCgesvdj/tests/host.cpp -o /tmp/bcj_host
/tmp/bcj_host
export OPENBLAS_NUM_THREADS=1
python3 BatchedCgesvdj/tests/check_device.py --binary "$exe" --device 1 --csv device.csv
python3 BatchedCgesvdj/tests/benchmark.py --binary "$exe" --device 1 --csv benchmark.csv
```

可为设备验证加 `--quick`。上面的 `benchmark.py` 仅比较复数面板宽度。

### 同形状、同批量耗时对比

```bash
cmake -S BatchedGesvdj -B BatchedGesvdj/build -DCMAKE_BUILD_TYPE=Release
cmake --build BatchedGesvdj/build -j6
python3 BatchedCgesvdj/tests/compare_real.py --binary "$exe" \
    --real BatchedGesvdj/build/batched_gesvdj_main --device 1 \
    --warmup 3 --repeat 11 --csv comparison.csv --check
```

默认用 8、16、24、32 阶方阵，batch 为 640。可用 `--cases 32x32x161 32x32x241 17x23x81` 指定更多规格。三种模式依次对应 `--compute-u`、默认输出、`--values-only`。FP32 输入取复数高斯矩阵的实部。默认保留两版已有容差，可用 `--tol 5e-7` 统一指定。提供 `--baseline <旧复数程序>` 可另测优化前后加速比。

`launch_ms` 是覆盖整次提交的 ACL 事件间隔。只有一遍时 `kernel_ms` 使用该间隔，多遍时使用每遍最慢 AIV 的设备计时，剔除预热后取中位数。各 AIV 独占相同的面板，重复间无全局屏障。任何一项 `complex_ms / real_ms > 3` 都会使 `--check` 返回非零。主机打包、传输、排序、文件读写不计入内核时间。
