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

先统一为 H×K 的高矩阵，H=max(M,N)。宽矩阵的两个输出开关在内部互换，输出时再映射回原方向。主机只提交一次，`--repeat N` 在设备内重算，输出取最后一遍。`--jobs` 中的每一行各提交一次。通用路径检测到全零时直接结束，非有限输入会报错。

| 路径 | 条件与实现 |
|---|---|
| `mp_micro` | K=1 时[直接求范数](../svd_vector.hpp)。其余符合[窄矩阵条件](../small_complex.hpp)的输入可由单 AIV [逐对旋转](../svd_narrow.hpp)。H≤32 的其余小矩阵用[补偿 Givens](src/mp_micro_device.hpp) |
| `mp_ring` | 适合并行配对的窄矩阵在 UB 内[环形轮换](../svd_ring.hpp)，每轮同步更新所有互不冲突的行对 |
| `blocked_jacobi_fused` | [通用 MIX](src/blocked_jacobi_fused.cpp)覆盖其余形状，20 个 AIC 和 40 个 AIV 共同完成输入检查、分解、刷新和输出 |

`launch_ms` 是 ACL 流事件测得的整次执行间隔。单遍时 `stream_ms` 使用这个间隔。重复时用设备 SYS_CNT 记录每一遍，910B3 每毫秒 50000 个计数。`prepare_ms`、`basis_completion_ms` 等子阶段已计入设备时间。`operator_wall_ms` 记录通用路径主机提交到同步的每遍平均时间。`kernel_launches` 记录本次请求的发射数，可用[独立检查](../check_single_launch.py)比对 `msprof`。

## 计算路径

向量、窄面板和环形路径由[共享 AIV 预处理](../svd_device_input.hpp)在同一次启动中检查有限性、计算峰值、缩放并按需写入单位阵。主机按返回指数还原谱。

- [矩形策略](src/rectangular_policy.hpp)在窄矩阵分流之后执行。当 H>K、2≤K≤512 且满足 K≥32 或 H>64 时，可直接从 R₀ᵀ 的 QR 提取右基，再计算 AV。H>64 且 K≤64 时将短边补至 64，在一个面板内完成精化，最后裁去虚拟方向。实际逻辑维度不变。
- 通用路径将 A 写为 LB。可先用 FP16 Jacobi 近似右奇异向量 V̂，构造 W=BV̂，以 QR 得到正交基 Z。后续迭代可直接用 W=BBᵀ，更新 L←LZ、B←ZᵀB。补偿刷新重新利用原输入或 R₀，最终由 FP32 Jacobi 给出谱和向量。
- 对 K>512 的高矩阵，原始 QR 给出 A=Q₀R₀。通常在 K×K 的 R₀ 坐标中做投影和累积，最后仅在需要长侧向量时乘 Q₀。若样本显示强相关或 R₀ 主元过弱，则改由原始 A 刷新，避免初始 QR 舍入影响零空间。
- [设备采样](src/input_contract.hpp)使用 16 列的小 Gram 估计相关性和集中程度，选择 FP16 上限和选基次数。样本近正交时可跳过选基，所有真实方向仍进入 FP32 检查。对于样本高度共线的候选，[秩一分支](src/rank_one.hpp)分区验证每个元素的主元交叉乘积。要求主元足够大且两个 FP32 乘积完全一致。通过后直接计算唯一非零奇异值和首向量，按需用 Householder 反射补全其余方向。任何分区未通过时恢复普通路径。
- 自动 FP32 分块在 K<1024 时使用 16 列，1024≤K<6656 时使用 32 列，其余使用 64 列。带状前缀之后仍检查完整匹配。跳过未改变的块对时同时检查两个行块的版本。扫描活动计数由 40 个 AIV 分区写出，统一读回，AIC 在读取停止状态前使对应的缓存行失效。

## 投影与精度

[投影编码](src/mp_projection_device.hpp)使用 6 层以 256 为基数的有符号 INT8 数位。遇到 +128 将本位改写为 −128 并向前传递进位。按重要性保留前 6 条反对角线，普通投影从 28 个数位乘积减至 21 个。每个点积用 INT32 累加，最后用 FP32 Horner 合并。[编译期检查](src/projection_contract.hpp)约束 8192 长度下的整数累加范围。满足布局条件的短右乘将数位打包处理。

[分块相关性判定](src/jacobi_floor.hpp)把归一化 Gram 对角元的分母下限设为 2⁻⁴⁸，普通、稀疏和预检查使用相同边界。旋转仍读取原始 Gram 元素。较小面板保留 2⁻⁶³ 的保护值。零空间补全针对需要的短侧向量，保留已计算的非负谱。`basis_completion_vectors` 记录被补全的方向数，不能据此认定代数秩。重根和零奇异值的向量允许不同正交基。

对于使用矩形 QR 种子且请求长侧向量的通用路径，若只剩部分弱方向，设备会检查长侧向量 Z 的正交性。取 `ZᵀZ−I` 的弱方向对应行，保留下三角并将对角线减半，得到 L。用 `Z(I−L)ᵀ` 修正弱方向的一阶正交误差。强方向保持不变，奇异值不截断。此步骤复用投影和补全结束后的工作区，在原有 kernel 内完成。

## 手动对照

默认使用 `--plan adaptive`。通用路径在 K≥512 时可设置 `--basis-steps 1..4`，`--fp16-sweeps auto|0..4` 控制种子阶段。手动分块乘法要求有选基乘法且 K≥512、K 能被 128 整除。自动调度在 K≥1024 时还可通过补齐使用结构化 FP32。完整参数见[入口](src/main.cpp)。

| `--basis-product` | 选基乘法 |
|---|---|
| `fp32` | 直接计算完整 FP32 行乘积，关闭 HF32 |
| `structured-fp32` | 利用 R₀ 的三角结构和 BBᵀ 的对称性，直接读 FP32 |
| `rot128` | 用两个 FP16 分量和 FP32 累加，首轮跳过零块，后续轮镜像上三角结果 |
| `hybrid` | 最后一轮使用结构化 FP32，此前使用 rot128 |

## 回归

从仓库根目录执行。下面的测试分别检查实际启动数、矩形、退化方向和最大尺寸。`--large` 包含 8192 阶完整向量的设备跟踪，需预留足够的临时磁盘空间。

```bash
exe=paco-mixed-only/build/jacobi_svd_main
python3 check_single_launch.py --ops gesvdj --device 1 --large --csv launches.csv
python3 paco-mixed-only/tests/check_rectangular.py "$exe" --device 1
python3 paco-mixed-only/tests/check_rank_deficient.py "$exe" --device 1
python3 paco-mixed-only/tests/check_weak_long.py "$exe" --device 1 --output weak-long.jsonl
python3 paco-mixed-only/tests/check_large_single.py "$exe" --device 1
python3 verify.py --device 1 --ops gesvdj --suite dependent --reuse --also-values --also-sides
```
