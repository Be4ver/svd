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

位置参数依次为逻辑设备号、M、N、输入目录、输出目录。两个输出开关独立，默认 U 关闭、Vᵀ 开启。两者都关闭时只输出奇异值和指标。重复次数默认为 1。

输入文件为 `A_batch.bin`，按行连续存放 M×N 个 FP32 数，无文件头。请使用专用输出目录，程序会覆盖同名结果并清除已关闭的向量输出。令 K 为 M、N 中较小者。

| 输出 | 内容 |
|---|---|
| sigma.bin | K 个降序奇异值，FP32 |
| Q.bin | 薄 U，M×K，按行存放 FP32 |
| Vt.bin | 薄 Vᵀ，K×N，按行存放 FP32 |
| Q_order.bin | 请求任一向量时写入 0 到 K−1，int32，向量已经排序 |
| metrics.json | 收敛状态、各阶段轮数和耗时。stream_ms 为每次设备流事件间隔，单位为毫秒，排除输入上传和输出下载 |

正常收敛返回 0，运行错误返回 1，未收敛返回 2。全零输入直接生成零谱及所需的单位矩阵列或行，设备计时数组为空。

## 自动选择

- 8、16、24、32 阶方阵优先使用单 AIV 专用内核，在片上完成 Givens QR、补偿投影、Jacobi 迭代和排序。此时 `metrics.json` 中的 `algorithm` 为 `aiv_givens_compensated`。
- 令 H = max(M, N)。矩形且 32 ≤ K ≤ 512 时，直接通过 R₀ᵀ 的 QR 初始化右基，做一次七层补偿右投影，保留三角因子进行 FP32 Jacobi 精化。工作宽度为 32 的倍数时采用打包投影，其余采用逐层投影。
- 其中 32 ≤ K ≤ 64 且 H > 64 时，工作宽度为 64。短边不足 64 时补零，按真实 K 修正最弱的八个方向并裁回原尺寸。只在请求短边向量时修正。仅原生 K = 64 且 H 按 64 对齐时，第二次矩形 QR 才尝试带数值检查的快速路径。
- 矩形且 192 ≤ K ≤ 512 时，FP32 精化前四轮采用反对角紧凑扫描，带宽为 max(1, ⌊块数/8⌋)，随后完整检查。其余 K ≥ 320 的分块求解保留原有的 ⌊块数/16⌋ 下限为 1 的带宽。64×64、320×320 等方阵不进入矩形优化。
- 其余通用流程先做 FP32 QR，最多一轮 FP16 初始迭代，再做投影、补偿刷新和 FP32 Jacobi 精化。K < 512 为 1 次投影，512 至 2047 为 3 次，2048 至 8191 为 4 次，8192 为 3 次。

可在 `metrics.json` 中核对 `logical_k`、`working_k`、`qr_seed`、`direct_factor`、`micro_finish`、`packed_projection` 及 `band_width`。全零输入和小方阵另有独立的指标格式。

## 选基与零空间向量

将工作矩阵写成 A ≈ LB，L 的列正交。通用流程先用 FP16 Jacobi 得到近似右奇异向量 V̂，乘出 W = BV̂，再通过 QR 分解 W = ZR 得到正交基 Z。这个生成 W 的乘法就是本文所说的「选基矩阵乘」。理想情况下，BV̂ 的各列已经沿着 B 的左奇异向量，后面的 Jacobi 需要消去的行间相关性就很少。后续选基可使用 W = BBᵀ。更新 L ← LZ 和 B ← ZᵀB 保持乘积不变，补偿刷新会从原始输入重新计算相应的因子。最终奇异值来自 FP32 Jacobi。

矩形优化区间直接对 R₀ᵀ 做 QR 选右基，所以第一步 `w_ms` 是 0。此时仍需计算 AV，计时归入刷新阶段。

行 Jacobi 由正交旋转累积长边向量，短边向量由旋转后的行归一化得到。对非零秩亏输入，零行不能归一化，极小行也可能只包含舍入噪声。程序在计算旋转判据时给平方范数设置下限，避免乘积下溢。输出时先去掉工作区补零，再通过设备上的完整 Householder QR 补齐短边的正交基。高矩阵和方阵补 Vᵀ 的行，宽矩阵补 U 的列。只输出薄分解约定的 K 个方向。

补全保留原始奇异值及已确定的主方向，不强制将小奇异值改成零。即使输入精确秩亏，FP32 结果也可能带有微小的非零尾值。零空间基不唯一，测试检查正交性、重构误差以及 AV₀ 和 AᵀU₀ 的残差，其中下标 0 表示零空间。

非零输入的 `metrics.json` 还记录了参与补全的方向数 `basis_completion_vectors` 和补全耗时 `basis_completion_ms`。这个数量不能用来推断矩阵的精确秩。补全只在需要短边向量且检测到极小尾值时执行，位于最后一次求解的输出阶段。该耗时单独统计，包含补全所需的设备计算、额外传输和符号对齐，不计入每轮的 `stream_ms`。

## 实测和回归

详见[短边优化、混合精度 GEMM 与秩亏实验](EXPERIMENTS.md)。默认构建保留原有 FP32 矩阵乘与七层补偿刷新。

在已加载 CANN 环境且装有 NumPy 的服务器上可直接测试。将设备号改为实际使用的逻辑设备号。

```bash
OPENBLAS_NUM_THREADS=4 python3 tests/check_rectangular.py ./build/jacobi_svd_main --device 0
OPENBLAS_NUM_THREADS=4 python3 tests/check_rank_deficient.py ./build/jacobi_svd_main --device 0
```

`src/batch_qr` 中的底层 QR 组件由矩形求解复用。此工程没有批处理入口，也不依赖原工程目录。
