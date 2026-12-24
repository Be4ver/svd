# cgesvdj 复数单边 Jacobi SVD

Ascend 910B3 上的单个 complex64 矩阵薄 SVD，满足 A≈U diag(sigma) Vᴴ。基于本仓库 `paco-mixed-only` 的混合启动、同步和 FP32 Cube 组件，参考服务器 `server` 上 `cgeqrf`、`cpotrf` 的复数实虚分离实现。

默认保留逐列 AIV 路径。显式指定 `--block 32` 可启用分块路径，由 AIC 生成 64×64 复数 Gram 并更新 B、V，AIV 求局部复数 Jacobi 旋转。它支持 QR 选基、未变化块对缓存和跨轮流水线，全部在一个 MIX kernel 内完成。默认使用 20 AIC、40 AIV，输入尺寸为 1..8192。

8192 阶在条件数 100、10000 的同卡复测中，复数与实数耗时中位数之比分别为 3.828、3.971，完整输出均通过精度检查。共享设备上各测三个正式样本，不能保证其他输入和负载下的时间上限。参数、结果与验证范围见 [优化报告](docs/OPTIMIZATION.md)。逐列路径的历史对比保留在 [对比报告](docs/COMPARISON.md)，接口见 [设计文档](docs/DESIGN.md)。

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
./build/cgesvdj_main 1 65 33 input output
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
| --max-sweeps | 100 | 应用旋转的总扫描上限，0 仅检查初始正交性 |
| --tolerance | 1e-6 | 显著列间归一化相关性阈值 |
| --weak-relative | 1e-6 | 相对最大奇异值的弱方向补全阈值 |
| --refresh | on | 是否在前两轮后进行 Cube A·V 刷新 |
| --compute-u | on | 是否将 U 写入文件 |
| --compute-vh | on | 是否将 Vᴴ 写入文件，兼容别名 --compute-vt |
| --repeat | 1 | 完整独立求解次数，每遍各启动一次 kernel |
| --block | 0 | 0 为逐列路径，32 为配对两个 32 列块的路径 |
| --basis-steps | 0 | 0..4 次 QR 选基，需要 block 32、20 核与 refresh on |
| --band-passes | 0 | 0..8 次较短 XOR 匹配前缀，之后恢复完整匹配，需要 block 32 与 refresh on |
| --band-cycle | off | 实验性轮换短前缀的 XOR mask，仍以完整匹配确认最终收敛 |
| --pipeline | off | off 使用三次轮内屏障，round 使用一次，on 使用块完成版本连接相邻轮 |
| --skip-unchanged | on | 缓存无旋转块对的版本，块变化后失效 |
| --initial-sweeps | 2 | 分块路径刷新前的扫描数，取 0..8 |
| --local-sweeps | 1 | 每个局部 Gram 的 Jacobi 遍数，取 1..4 |
| --coarse-sweeps | 0 | 短前缀之后继续使用粗阈值的完整扫描数，取 0..8，最终恢复 tolerance |
| --coarse-tolerance | 1e-3 | 早期粗阶段阈值，实际使用其与 tolerance 的较大值 |
| --coarse-hf32 | off | 仅在粗阶段 Gram 使用 HF32，Apply、QR、刷新和最终精化保持 FP32 |

关闭输出文件开关可减少下载和文件 IO，内部仍累积求解所需的两侧向量。关闭的向量文件会从指定输出目录删除。

返回码 0 表示收敛，1 表示参数、IO、ACL 或设备错误，2 表示达到扫描上限仍未收敛。返回 2 时仍保存当前结果和 metrics。

输入 NaN/Inf 会被拒绝。主机按二次幂缩放输入，设备求解后恢复奇异值尺度。FP32 范围外的奇异值会报错。全零输入返回薄单位基。非零秩亏输入保持舍入级尾部奇异值，并补全弱方向，弱方向不唯一。

弱方向补全会影响低于指定阈值的真实尾部向量，约 1e-7 倍初始最大列范数以下的相对谱精度也受到 FP32 归约与判据下限限制。请同时检查重构、两侧正交性和三元组残差。

kernel_ms 为 ACL 流事件时间，排除输入打包、上传、下载与文件操作。repeat 的结果来自最后一遍，metrics 保存每遍记录。trace 中更细的统计口径见设计文档，不将计数器分项当作可直接相加的端到端耗时。

## 验证

```bash
python3 -m unittest discover -s tests -p test_reference.py -v
python3 -m unittest discover -s tests -p test_benchmark_compare.py -v
OPENBLAS_NUM_THREADS=2 python3 tests/check_device.py ./build/cgesvdj_main --device 1 --suite smoke --csv smoke.csv
OPENBLAS_NUM_THREADS=2 python3 tests/check_device.py ./build/cgesvdj_main --device 1 --suite full --csv device.csv
OPENBLAS_NUM_THREADS=2 python3 tests/check_device.py ./build/cgesvdj_main --device 1 --suite large --csv large.csv
OPENBLAS_NUM_THREADS=2 python3 tests/check_extended.py ./build/cgesvdj_main --device 1 --csv extended.csv
OPENBLAS_NUM_THREADS=2 python3 tests/check_cli.py ./build/cgesvdj_main --device 1
OPENBLAS_NUM_THREADS=2 python3 tests/profile_device.py ./build/cgesvdj_main --device 1 --output profile
```

测试使用 complex128 NumPy SVD 作独立参考，检查奇异值、重构、U/Vᴴ 正交性、A V−U S 与 Aᴴ U−V S。覆盖复数相位、秩亏、零矩阵、1/2/7/20 核、奇数任务、重复调用、非收敛与非有限输入。CPU 参考代码仅供测试，算子不会调用 NumPy、LAPACK 或 CPU SVD。

默认逐列路径已完成 64、512、4096、8192 阶和条件数 100、10000 的原生复数/实数对比。优化路径单独记录，不能用历史精度证据替代优化后的检查。

```bash
./build/cgesvdj_main 0 8192 8192 input output --block 32 --basis-steps 2 --band-passes 5 --band-cycle on --initial-sweeps 0 --pipeline on --coarse-sweeps 2 --coarse-tolerance 1e-3 --coarse-hf32 on --tolerance 2e-6
OPENBLAS_NUM_THREADS=2 python3 tests/check_blocked.py ./build/cgesvdj_main --device 1 --pipeline on --output blocked.json
OPENBLAS_NUM_THREADS=2 python3 tests/check_blocked_extended.py ./build/cgesvdj_main --device 1 --output extended-blocked.json
OPENBLAS_NUM_THREADS=4 python3 tests/check_delivery.py ./build/cgesvdj_main --device 0 --output delivery-smoke.json
python3 tests/profile_op.py --output private-profile -- ./build/cgesvdj_main 0 512 512 input-512 output-512 --block 32 --pipeline on
```

四倍目标使用上述显式配置，最终阈值为 2e-6，粗阶段阈值为 1e-3，只有粗阶段 Gram 启用 HF32。默认参数保持逐列路径与 tolerance 1e-6。64 阶推荐 `--block 0`，其余优化参数保持默认，避免分块和 QR 的小矩阵开销。

`profile_op.py` 使用 application replay，检查成功日志及有效 AIC/AIV PMU 表。插桩计时不进入性能对比。完整大尺寸采样可能失败，应检查 summary.json 的 valid 字段。
