# cgesvdj

在 Ascend 910B3 上分解一个 complex64 矩阵。M、N 各自允许 1 至 8192，令 K 为短边、H 为长边。构建环境及多任务调用见[仓库首页](../README.md)。

```bash
cmake -S cgesvdj -B cgesvdj/build -DCMAKE_BUILD_TYPE=Release
cmake --build cgesvdj/build -j4
exe=cgesvdj/build/cgesvdj_main
"$exe" 1 513 257 input output --compute-u on --compute-vh on --repeat 3
"$exe" 1 513 257 input values --compute-u off --compute-vh off
```

前五个位置参数为 ACL 逻辑设备号、M、N、输入目录和输出目录。程序从 `A_batch.bin` 读取 M×N 个按行连续、实虚交错的复数。默认输出 `U.bin`（M×K）、`Vh.bin`（K×N，已经共轭转置）、`sigma.bin`（K 个降序 FP32）、`metrics.json` 和 `trace.csv`。两个向量开关相互独立。可用 `(u * sigma) @ vh` 恢复输入。使用 `--compute-vt` 也会得到 Vᴴ。正常完成返回 0，错误返回 1，未收敛返回 2。

## 一次启动

默认 `adaptive-v2` 下每个请求发射一个 Ascend C kernel。`micro-aiv` 使用 `cgesvdj_micro`，其余路径使用 `cgesvdj_kernel`。后者在同一 MIX 任务里执行采样、可选的 QR、Gram 计算、Jacobi 更新、排序及弱方向补全。`--repeat N` 在设备上从同一输入执行 N 遍，矩形 QR 需要的原始数据保留在显存中。`--jobs` 的每行是一个独立请求。

主机负责文件读写、布局转换和结果还原。[设备输入阶段](src/device_input.hpp)检查有限性、求峰值、缩放、统计列能量并决定短侧是否刷新。微型入口使用[共享 AIV 预处理](../svd_device_input.hpp)。微型路径复用[复数面板后处理](../small_complex.hpp)。MIX 路径在 AArch64 上使用 NEON 完成实虚分离、4×4 转置和左向量解包。长边记为 H。宽矩阵先解 Aᴴ，再交换两侧并共轭转置。

| 触发条件，按选择顺序 | `route` | 设备工作 |
|---|---|---|
| H ≤ 32、K=1 或满足 [Narrow](../small_complex.hpp) | `micro-aiv` | 单 AIV 驻留。单向量求范数，其他情况按尺寸选成对旋转或环形配对 |
| [DirectBlock](src/block_policy.hpp) 选中的 32 ≤ K ≤ 512 矩形 | `direct-block` | 跳过选基，直接使用 FP32 块 Jacobi |
| H ≥ 2048，H ≥ 4K，64 ≤ K ≤ 512，或同样长宽比且短侧输出、H ≥ 4096、512 < K ≤ 2048 | `rect-qr` | 分解 R，再按需对原矩阵做 AV 刷新。只求谱或短侧向量且无需精化时省去刷新 |
| 168 ≤ K < 512，或 K=512 且 H>K | `blocked-basis` | 一次复 QR 选基和分块精化 |
| 512 阶方阵或 K>512 | `joint`、`direct-check`、`rank-one` | 16 列采样决定预处理。跳过选基时仍全量检查。秩一分支先验证全部列 |
| 其他尺寸 | `column` | 逐列复 Jacobi，分段累加复内积 |

只请求短侧向量时，M≥N 输出 Vᴴ，M<N 输出 U。手动调度可改变分流，完整条件见 [Parse](src/main.cpp)。`--tolerance` 默认 1e-6，`--max-sweeps` 默认 100。大矩阵普通路径按 `--weak-relative`（默认 1e-6）标记弱方向，保留计算得到的谱。补全会对这些方向的奇异三元组产生与弱阈值同量级的绝对扰动。详见[数值约定](docs/DESIGN.md)与[分块同步](docs/BLOCKED_OPTIMIZATION.md)。

## 计时和回归

`metrics.json` 中 `launch_ms` 为整次 ACL 事件间隔。`runs[].kernel_ms` 在单遍时使用此间隔，多遍时使用单遍设备计时。`host_pack_ms` 单列 MIX 路径的打包耗时。`trace.csv` 保存最后一遍的各核计数，可重叠的阶段不能直接求和。开启大矩阵预取时还会生成 `sweeps.csv`。

```bash
python3 -m unittest discover -s cgesvdj/tests
python3 cgesvdj/tests/check_cli.py "$exe" --device 1
python3 cgesvdj/tests/check_v2.py "$exe" --device 1 --output check-v2.csv
python3 cgesvdj/tests/check_large_pipeline.py "$exe" --device 1
python3 check_single_launch.py --ops cgesvdj --device 1 --large --csv launches-complex.csv
python3 verify.py --ops cgesvdj --device 1 --suite dependent --also-values --also-sides --reuse
```
