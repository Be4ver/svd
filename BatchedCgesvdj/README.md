# BatchedCgesvdj

面向 Ascend 910B3 的批量 `complex64` 薄 SVD，支持 `1 ≤ M,N ≤ 32` 和正整数批量。采用 [BatchedGesvdj](../BatchedGesvdj/README.md) 的 AIV 常驻面板、循环配对和命令行约定。独立构建，实数算子不需要重新编译。

设 `K = min(M,N)`，每个矩阵满足 `A ≈ U diag(σ) Vᴴ`。所有复数均为行主序、实部和虚部交错的两个 FP32 数，与 NumPy `complex64` 兼容。输出直接给出排列一致的薄因子。

## 在服务器上运行

在仓库根目录执行。示例使用 ACL 逻辑设备 0，部署时根据可见设备选择。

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
"$exe" 17 23 81 --device 0 --input-dir demo/input --output-dir demo/out --compute-u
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
| `metrics.json` | 调度、收敛、每次 kernel 时间、最后一次各阶段计数 | 成功完成 |

`--values-only` 只导出奇异值和指标，不能与计算 U 的选项组合。复数接口不输出实数版的 `B_rot.bin`、`Q_order.bin` 等中间量。请使用独立的输出目录。成功后会替换同名结果并清理本次不需要的旧向量文件。输入错误、设备错误或未收敛时程序非零退出，不发布部分批次。

| 参数 | 默认值 | 用途 |
|---|---|---|
| `--device` | 0 | ACL 逻辑设备号 |
| `--sort` / `--no-sort` | 降序 | 同步排列奇异值与左右向量，或保留 Jacobi 行序 |
| `--max-sweeps` | 80 | 1 至 200，包含最后一次无旋转扫描 |
| `--tol` | 5e-7 | 归一化行内积阈值，1e-8 至 1e-2。过小可能导致 FP32 迭代不收敛 |
| `--panel-width` | 0 | 自动分配，可设 1 至 `floor(64/ceil(K/2))` 进行对照 |
| `--warmup` / `--repeat` | 0 / 1 | 每个分块预热 0 至 100 次、计时 1 至 100 次 |
| `--plan-only` | 关闭 | 只检查参数和打印调度，无需初始化设备 |

## 计算和数据流

[主机打包](panel.hpp)按矩阵选择二的幂作为缩放因子。宽矩阵和方阵取 `X=A/scale`，高矩阵取 `X=Aᴴ/scale`。只旋转 K 行。奇数 K 追加一个零行，列数按 8 个 FP32 对齐。有效数据的实部、虚部分成两个平面，行内按需追加从单位阵开始的变换 H。

[设备内核](kernel.cpp)计算 `B=HX`。对行 x 和 y，令 `a=xxᴴ, b=yyᴴ, g=xyᴴ, d=(b-a)/2`。若 `|g| > tol·√a·√b`，计算

```text
t = sign(d) g / (|d| + sqrt(d² + |g|²)),   sign(0) = 1
c = 1 / sqrt(1 + |t|²),   s = c t
x' = c x − s y
y' = c y + conj(s) x
```

每对使用共同的缩放系数保护平方项。一次扫描覆盖每对行且恢复原行序。整个面板一轮无旋转才判定收敛。最终得到各行范数和按需归一化的 B。高矩阵取 `U=(B/σ)ᴴ, Vᴴ=H`，其他矩阵取 `U=Hᴴ, Vᴴ=B/σ`，式中 σ 为恢复缩放前的行范数。[主机后处理](postprocess.hpp)恢复奇异值的尺度、排序并对精确零范数做两遍正交投影以补全基。保留所有正范数，不按相对阈值截断。极端条件数下，FP32 舍入、平方下溢仍可能影响最小奇异值。超出 FP32 上界的奇异值会报错。

### 工程实现

- 使用 [实数版的 AIV-only 启动方式](../BatchedGesvdj/square_kernel.cpp)。每块启动 `min(40, panels)` 个 AIV，覆盖最多 20 核 × 2 AIV。每个 worker w 独占 `w + j·workers` 号面板，尾部补零。无 AIC 工作、共享队列和跨核等待。
- [面板布局](contract.hpp)为 `[实虚, 行对两侧, 对号, 矩阵, 列]`。每个 AIV 同时处理最多 64 个独立行对，两个面板交替读写，UB 共 40,976 个 FP32 字。复用 [WholeReduceSum、Brcb、MulAddDst 和环形写回](../BatchedGesvdj/square_rotation.hpp) 的做法，行旋转和下一轮排列合并，B 和 H 共用一组角度。
- `--values-only` 跳过 H、向量归一化、向量 GM 输出及其回传。默认模式下只有高矩阵需要累积 H。每个输入和向量输出的设备缓冲区各不超过 32 MiB。分块复用 ACL 内存和事件，每块每次重复只启动一个 kernel。
- MTE2 从 GM 读入私有 UB 后由本 AIV 的 `PIPE_ALL` 保证 Vector 可见。每次扫描用 [V_S 事件](../BatchedGesvdj/small_rotation.hpp)交给 Scalar 检查旋转数。归一化后等 Vector 完成，再由 MTE3 写出。写回和状态分别排空才复用 UB。每块状态预填无效值，按面板号和 worker 号核验。ACL 流同步完成后主机才能读取或开始下一次复用。

## 验证和性能复现

```bash
g++ -std=c++17 -O2 BatchedCgesvdj/tests/host.cpp -o /tmp/bcj_host
/tmp/bcj_host
export OPENBLAS_NUM_THREADS=1
python3 BatchedCgesvdj/tests/check_device.py --binary "$exe" --device 0 --csv device.csv
python3 BatchedCgesvdj/tests/benchmark.py --binary "$exe" --device 0 --csv benchmark.csv
```

可为设备验证加 `--quick`。见[真机结果和计时口径](evidence/README.md)。
