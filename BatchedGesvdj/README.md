# BatchedGesvdj

计算同形状 FP32 矩阵的薄 SVD，1 ≤ M,N ≤ 32，batch ≥ 1。主机接口兼容原有行 Jacobi 的 Q 文件约定。完整构建命令见[仓库首页](../README.md)。

```bash
exe=BatchedGesvdj/build/batched_gesvdj_main
"$exe" 32 17 41 --plan-only
"$exe" 32 17 41 --device 1 --input-dir input --output-dir output --compute-u --repeat 3
"$exe" 32 17 41 --device 1 --input-dir input --output-dir values --values-only
```

输入为行主序 `input/A_batch.bin`，形状 `[batch,M,N]`。文件必须精确匹配大小且元素有限。令 `K=min(M,N)`。默认降序输出 `sigma.bin`、`Vt.bin`、`B_rot.bin` 和 `metrics.json`。`--compute-q` 与 `--compute-u` 等价，额外返回 `Q.bin` 和 `Q_order.bin`。`--values-only` 只写谱和指标，与求 Q 互斥。

| 文件 | 形状 | 意义 |
|---|---|---|
| `sigma.bin` | [batch,K] | FP32 奇异值 |
| `Vt.bin` | [batch,K,N] | 与谱对应的右奇异向量，按行存放 |
| `B_rot.bin` | [batch,M,N] | 排序前的旋转结果 Q·A |
| `Q.bin` | [batch,M,M] | 未排序的左侧行变换 |
| `Q_order.bin` | [batch,K] | int32，每个输出方向在 Q 中的行号 |

在 Python 中还原薄 U 时先取行再转置。以下代码对应上面的完整输出命令。

```python
import numpy as np
from pathlib import Path

b, m, n = 41, 32, 17
k = min(m, n)
out = Path("output")
q = np.fromfile(out / "Q.bin", np.float32).reshape(b, m, m)
order = np.fromfile(out / "Q_order.bin", np.int32).reshape(b, k)
u = q[np.arange(b)[:, None], order].transpose(0, 2, 1)
s = np.fromfile(out / "sigma.bin", np.float32).reshape(b, k)
vt = np.fromfile(out / "Vt.bin", np.float32).reshape(b, k, n)
reconstructed = (u * s[:, None, :]) @ vt
```

## 调度和同步

每个 AIV 在私有 UB 内按整数幅值位求峰值，同时检查输入是否有限。每核状态行的第 7 个字记录非法输入，主机同步后先核对 40 行状态，再读取结果。

每个请求只选一个入口、启动一次 kernel。`--repeat` 在设备内循环，始终从同一份原始输入重算，各 AIV 固定拥有自己的矩阵和计时行。`metrics.json` 中 `launch_ms` 为 ACL 事件测得的整次启动时间。单遍时 `stream_ms` 使用这个时间，多遍时每个元素为该遍最慢 AIV 的设备计时。`--plan-only` 只计算调度，不启动设备。

- [通用入口](resident_kernel.cpp)启动 40 个 AIV，每个 AIV 在 UB 内处理自己的矩阵，独占状态和计时记录。无矩阵的 AIV 也写出完成状态。直接路径无需 Cube 队列、GM 中间 B、Gram、旋转或 Q 工作区。M=1 时直接计算范数和向量。
- [方阵入口](square_kernel.cpp)处理默认策略下的 16、24、32 阶方阵。对自动排序的矩形输入，先将短边放到行方向。若短边至少为 13 且填充后行列阶数相同，或行阶数为 24、列宽为 32 且 batch 大于 40，也会选用[补零 QR](small_path_contract.hpp)。只读写真实行列。QR 初始化后进行稠密扫描和稀疏收尾。这三种尺寸默认都省去 QR 前的行排序。`--row-permutation` 和 `--no-row-permutation` 可显式控制，最终谱排序由 `--sort` 或 `--no-sort` 独立控制。
- 默认按奇异值排序。若转置能减小补齐后的行阶数，或高矩阵只有一列，完整分解和只求谱都使用转置输入，见 `transposed_input`。显式调度、固定扫描和行序诊断保留输入方向。`--plan-only` 可在不读文件、不初始化设备的情况下显示调度。
- 对转置后的高矩阵，设备行变换给出原矩阵的 Vᵀ，主机按行缩放恢复 B。请求 Q 时保留原薄 U 的方向，用带符号的 Householder 反射补全余下的行。在 AArch64 上，NEON 每次处理四个互相独立的矩阵，弱方向和尾批走标量路径。32 阶保留 `--order32-route direct` 和 `auto` 这两个等价选项。
- 主机对每个矩阵使用固定大小的索引区，按奇异值和原始行号排序。对至多为最大奇异值 1e-9 倍的行使用[两遍双精度投影](../batched_basis.hpp)，优先保留原始非零方向，仅对缺失或线性相关的方向选取单位向量补全。奇异值保持不变。高矩阵在 `--no-sort` 下仍选出 K 个有效方向，并按原 Jacobi 行号输出。

`--device` 默认 0，`--max-sweeps` 默认 200，`--tol` 默认为 FP32 epsilon，`--repeat` 默认 1。未收敛时返回 2，固定扫描诊断请另查 `converged`。可用 `metrics.json` 中的 `schedule`、`launch_aic`、`launch_aiv` 和 `l2_plan` 核查所选路径。

## 回归

在仓库根目录执行。方阵验证同时检查旋转结果、可选向量、退化输入和调度元数据。

```bash
python3 -m unittest discover -s BatchedGesvdj/tests
python3 check_single_launch.py --ops batchedgesvdj --device 1 --csv launches-real.csv
python3 BatchedGesvdj/tests/square_validation.py --candidate "$exe" --artifacts artifacts/batched-real --device 1
python3 verify.py --device 1 --ops batchedgesvdj --suite all-batched --reuse --also-values
```
