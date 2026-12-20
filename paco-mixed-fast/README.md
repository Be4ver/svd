# Ascend 910B3 单边 Jacobi SVD

本独立工程从 `paco-mixed-vlow` 分支开发，保留独立 FP32、FP16 和原来的 `mixed-toms25` 接口。新增 `--precision mixed` 面向中高条件数的实矩阵。输入为 FP32，输出降序奇异值，可分别选择生成薄 U 和 Vᵀ。原 `paco-mixed-q-ns` 及 V_low 工程可独立构建，作为对照。

**默认启用块对负载均衡。** 在已发布的均衡版本中，与同一程序的静态分配相比，2128 个 batch=1 输入的热态设备时间合计减少了 10.00%（U、σ、Vᵀ）和 9.70%（仅 σ）。其中 1200 个输入的 FP32 精化采用逐轮均衡，输出完整因子时全部提速。小矩阵主要在 sweep 之间轮换，部分输入略慢。用 `--pair-schedule static` 可恢复原分配。

**当前开发版** 的 `mixed` 支持高矩阵和宽矩阵。非零输入始终先做 FP32 QR。默认保留输入行序，显式传 `--qr-row-order norm` 才按行范数降序排列再做 QR。宽矩阵分解 Aᵀ，排序作用于原始列。种子方向和最终奇异值各自的降序排列独立于输入排序。

使用 `--precision mixed --preset aspect --no-b-rot` 可试用按形状选择的优化组合。按需追加 `--compute-u --compute-vt on` 或 `--compute-vt off`。预设保留用户显式指定的排序和迭代参数，不使用输入条件数、测试编号或计时来挑选路径。下方报告区分了已有实机计时和开发阶段的模拟验证。

**高矩阵实测。** 同一构建在 244 个短边为 64 或 320 的高矩阵上，完整输出与仅 σ 的几何平均加速比分别为 2.995× 和 3.245×。原先任一种输出落后的 53 个输入全部扭转，最低为 2.089× 和 2.317×。参考[同一构建的复测结果](docs/DEVICE_VALIDATION.md#同一发布构建的重点复测)及[单张对照表导出命令](docs/DEVICE_VALIDATION.md#把单张和批量计时写回同一表)。

**批量小方阵实测。** 使用 `cmake/AspectBatch.cmake`，在 910B3 上对 240 个配置逐批复核。对照同输入 GPU 测量，完整因子与仅 σ 分别有 240/240 和 240/240 个中位数领先，几何平均 2.981× 和 3.184×。最低为 1.102× 和 1.312×。这些结论限于该组输入和当前计时口径。

- [输入排序、行序恢复、长宽比优化和显存复用约定](docs/ASPECT.md)
- [新版实机结果、精度边界与构建命令](docs/DEVICE_VALIDATION.md)
- [条件数分析、精度和复测进度](docs/ASPECT_REPORT.md) · [上一版低于 GPU 的用例](evidence/aspect/baseline/below_gpu.csv)

- [块对负载均衡、实机对照与复现方法](docs/BALANCE.md)
- [按形状和条件数查看本次实测](docs/balance-report.html) · [同一行对照 GPU 与 NPU](evidence/balance/full/gpu_vs_npu.csv) · [逐核 Cube 时间](evidence/balance/profiles/cube.svg)
- [原版实机测量、精度和瓶颈](docs/REPORT.md)
- [算法与数值边界](docs/ALGORITHM.md)
- [AIC/AIV 分工、缓冲区和同步](docs/CONTRACT.md)
- [复现基准和 msprof op](docs/REPRODUCE.md)
- [每个输入一行的对照表](evidence/comparisons.csv) · [逐项数据](evidence/campaign/summary.csv) · [配对加速比](evidence/campaign/speedups.csv) · [阶段时间](evidence/campaign/stages.csv)
- [高矩阵与非 2 次幂](evidence/shapes/summary.csv) · [核级测量](evidence/profiles/observed.csv) · [分阶段耗时与等待](evidence/profiles/breakdown.svg)
- [全浮点矩阵乘法版](evidence/float/summary.csv) · [单次进程结果](evidence/process.json) · [严格阈值原对照](evidence/strict/summary.csv) · [扩大点积复核范围](evidence/extended/summary.csv)

在原版静态调度的算法对照中，同一台 910B3 计算 U、σ、Vᵀ，12 个 1024 到 8192 阶中高条件数方阵上，混合版相对原 FP32 的**热态设备加速比为 1.50–3.40 倍，中位数 2.14 倍**，最大单值相对误差 5.35×10⁻⁶。比较统一使用 2.5ε₃₂。单次进程有额外开销，1024 阶时可能更慢。

要求保留原 FP32 的 1ε 判停时，建议使用下文的扩大复核范围构建。在同一组 12 个输入上，原独立 FP32 通过 4 项，开启扩展复核的独立 FP32 和混合版各通过 11 项。8192 阶聚簇谱在 100 轮内没有收敛。不要用未收敛的因子替代正式输出。

## 选用哪个入口

| 参数 | 适用场景 | 计算路径 |
|---|---|---|
| `--precision mixed` | 推荐用于中高条件数，尤其要保留小奇异值时 | FP32 QR、1 轮无 Q 的 FP16 Jacobi、正交迭代、一次分片重投影、FP32 Jacobi 精化 |
| `--precision mixed`，编译时 `-DSVD_FLOAT_PROJECTION=ON` | 只用 FP16、FP32 做矩阵乘法且重视小奇异值时 | 仍做重投影，数位矩阵乘积与累加都用 FP32，耗时与显存更高 |
| `--precision mixed --no-refresh` | 侧重整体重构、允许丢失小奇异值精度时 | 省去重投影，极小奇异值的相对误差可能很大 |
| `--precision fp32` | 直接 FP32 单边 Jacobi，兼容批量和宽矩阵 | 自动判断 QR 预处理，默认保留非零小奇异值方向 |
| `--precision fp32-iter` | 需要全 FP32 的三角预处理与精化 | FP32 种子和正交迭代，`--omit-seed` 可移除种子 |
| `--precision fp16` | 允许较大误差，需降低工作矩阵存储量 | 核内按块缩放 B，FP16 保存 B、Q 和旋转，Gram 累加和局部参数用 FP32 |
| `--precision mixed-toms25` | 检查原 V_low 接口 | 共享本工程优化内核。复现原始基线时请使用原工程二进制 |

`mixed` 的重投影在设备上将两个 FP32 操作数展开成七层有符号 INT8 数位，经 INT32 累加恢复 FP32 结果。此处的整数乘法用于减小抵消误差，最终奇异值仍由 FP32 单边 Jacobi 得到。全浮点矩阵乘法版的数位提取仍用整数作临时舍入，投影矩阵乘法采用 FP32。`--no-refresh` 在两种构建中均可关闭重投影。

## 块对调度

`--pair-schedule auto` 为默认值，按各 Jacobi 阶段的精度、每轮块对数和 AIC 数独立选择。小任务用 `sweep` 在相邻 sweep 之间轮换负责的核，大任务用 `balanced` 在全部轮次和 sweep 之间连续分配。两者只适用于核内流水模式，与 `--r-accumulate`、`--pipeline-jobs` 分段和 `--no-overlap` 互斥。使用 `--pair-schedule static` 可以恢复每轮从 0 号核分配的方式。查看 `metrics.json` 的 `stage1_pair_schedule` 和 `stage3_pair_schedule` 可确认实际选择，直接 FP16 和 FP32 使用后一个字段。

对于 batch=1 的 8、16、24、32 阶方阵，若关闭 B_rot 且使用默认算法控制，开发版 `mixed` 会选择单 AIV，直接在 UB 内完成 QR、补偿投影和精化。显式指定 `--pair-schedule`（包括 `auto`）或 `--micro off` 可使用通用分块算法。[16 个小矩阵的长复测](evidence/balance/small/summary.csv)记录了上版分块实现的调度差异。

推荐在空的构建目录用 `cmake -S . -B build-batch -C cmake/AspectBatch.cmake -DCMAKE_BUILD_TYPE=Release`，然后 `cmake --build build-batch -j4`。该配置同时启用形状优化与批内分组。24、32 阶分组共享 QR 波前，每次扫描刷新范数，只有最终谱尾通过检查才允许省去补偿投影。需要固定补偿时追加 `-DSVD_MICRO_ADAPTIVE=OFF`。

对于同阶的批量小方阵，可使用 `--precision mixed --preset aspect --no-b-rot` 或 `--precision mixed --micro on --no-b-rot`。每个矩阵单独缩放，最多用 40 个 AIV。默认逐个判停。编译时同时启用 `-DSVD_GROUP_MICRO_BATCH=ON -DSVD_MICRO_PAIR_SUFFIX=ON` 后，同一 AIV 的多个矩阵可共享向量指令，整组在同一轮判停。每次重复内各矩阵的状态分别保存。见[批量和分段 QR 的数据约定](docs/ASPECT.md)。

## 可选输出

开发版支持在 `mixed`、`fp32-iter`、独立 `fp32` 和 `fp16` 中分别选择 U 和 Vᵀ。默认写出 σ、Vᵀ、B_rot，旧命令仍可使用。`mixed-toms25` 保留原来的输出规则。

| 目标 | 追加参数 |
|---|---|
| U、σ、Vᵀ | `--compute-u --compute-vt on --no-b-rot` |
| 仅 σ | `--compute-vt off` |
| U、σ | `--compute-u --compute-vt off` |
| σ、Vᵀ | `--compute-vt on --no-b-rot` |

关闭最终 Vᵀ 会同时关闭 B_rot，跳过右向量归一化、写回及相关结果重构。选用 FP16 种子时，初始右基仍用于内部迭代。独立路径的 Q 是全行变换，薄 U 按 `Q[Q_order, :].T` 读取。仅求 σ 时不写 Q_order。输出目录应由单次任务独占，程序会移除上次调用留下的已禁用输出。用 `metrics.json` 的 `compute_vt` 和 `b_rows` 检查实际输出。

开发版须在同一源码树中重新编译主机和设备核，独立路径 `--no-b-rot` 仅为范数申请临时空间。避免混用历史内核。旧版调度对照保留在 [evidence/balance](evidence/balance)，当时的二进制 SHA-256 见[清单](SOURCE_MANIFEST.json)的 `balance_binaries_sha256`。

## 在 server 编译

测试环境为 CANN 8.2.RC1、Ascend 910B3、20 AIC / 40 AIV。以下命令从工程根目录执行。依赖见 [requirements.txt](requirements.txt)。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/dcmi:$LD_LIBRARY_PATH
export OPENBLAS_NUM_THREADS=12 OMP_NUM_THREADS=12
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DSVD_BUILD_HOST_TESTS=ON -DSVD_BUILD_PROJECTION_PROBE=ON
cmake --build build -j8
ctest --test-dir build --output-on-failure
python3 -m unittest discover -s tests
```

`server` 上的当前工程保存在 `/home/zhushengrui/project/svd-balance-910b3.VwsQe8`。直接使用已有程序时，将下文的 `build/jacobi_svd_main` 替换成 `bin/jacobi_svd_main`。旧版全浮点矩阵乘法及严格阈值程序在 `/home/zhushengrui/project/svd-fast.Nxfp0w/bin/`，复现历史结果时可使用 `jacobi_svd_main_float` 或 `jacobi_svd_main_strict`。若希望这些构建使用新调度，需用当前源码重新编译。

## 从一个样本开始

`server` 上的 ACL 逻辑 1 对应物理卡 7。脚本在每个设备进程启动前检查空闲状态。同一块卡上串行执行测量，更换机器时先核对映射。

```bash
work=$(mktemp -d /dev/shm/jacobi-run.XXXXXX)
python3 tests/benchmark_fast.py --binary build/jacobi_svd_main \
  --input-root "$work/inputs" --generated "$work/inputs" --out "$work/comparison" \
  --cases kappa1e8_1024 --modes fp32 fp16 mixed --repeat 4 --sweeps 100
cat "$work/comparison/summary.csv"

# 对同一个样本保留所有分解因子
python3 scripts/check_npu7_idle.py && \
  build/jacobi_svd_main 1 1024 1024 1 40 100 --precision mixed --compute-u \
  --input-dir "$work/inputs/kappa1e8_1024/input" --output-dir "$work/factors"
```

位置参数按顺序为设备、行数 m、列数 n、批量、AIV 数、最大 sweep 数。常规 `mixed` 支持批量 1、`1 ≤ m,n ≤ 8192`。高矩阵可通过 `--preset aspect --no-b-rot` 和 packed 投影使用分段 QR，支持 8192<m≤32768、128≤n≤512 且两边按 64 对齐。另有默认关闭的[分块方阵试验](docs/ASPECT.md#超过-8192-阶的方阵)，以 `-C cmake/Aspect.cmake -DSVD_TILED_SQUARE=ON` 构建后，可用 `--square-tiles 4 --square-stripes 8` 测试 12288 和 16384 阶方阵。批量大于 1 仅支持上述 8、16、24、32 阶小方阵。`fp32-iter` 和 `mixed-toms25` 仍要求批量 1、1≤n≤m≤8192。三者要求逻辑设备 1、40 个 AIV（或 0 自动），输入为有限 FP32。主机在启动前按最大绝对元素做归一化。默认重投影使用二的整数次幂，避免一般除法引入额外的输入扰动。单矩阵全零输入走单位因子分支，不参与迭代计时。批内的全零成员走本核单位阵路径并恢复零奇异值，计入批量时间。

### 输入和结果

文件均按行主序存放，无文件头。`A_batch.bin` 为连续 `[batch,m,n]` 的 FP32。令 `k=min(m,n)`，下表省略独立路径的批次维。

| 文件 | 类型及形状 | 含义 |
|---|---|---|
| `sigma.bin` | FP32，k | 降序非负奇异值 |
| `Vt.bin` | FP32，k×n | 右奇异向量的转置 |
| `Q.bin` | FP32，m×k 或 m×m | 仅 `--compute-u` 时提供。当 `q_layout=thin_u` 时直接为 U。独立 FP32/FP16 路径需用 `U=Q[order,:].T` |
| `Q_order.bin` | INT32，k | 排序索引。薄 U 接口为恒等顺序。独立路径仅计算 U 时写出 |
| `B_rot.bin` | FP32，b_rows×n | 独立路径为 Q A。迭代路径计算 U 时为 U diag(σ) Vᵀ。省略 U 时，宽矩阵返回按 σ 排列的 diag(σ) Vᵀ，其余形状返回未重排的 n×n 旋转结果。关闭 Vᵀ 时不写此文件 |
| `metrics.json` | JSON | 收敛状态、实际轮数、块大小、阶段耗时和每轮运行记录 |

可用 [verify](tests/validate_mixed.py) 读取结果并按正确的 Q 布局验证。迭代路径正常收敛返回 0，达到轮数上限仍未收敛返回 2。输入或设备错误返回 1。固定轮数用于微基准，退出码为 0 仍要查看 `converged`。全零特例输出零奇异值和单位方向，`stream_ms` 为空。

### 常用调节项

- `--tol` 控制最终旋转判定。直接 FP32 和新迭代路径默认 `2.5 × ε₃₂ = 2.98023223876953125e-7`，与原程序默认值有差异。性能对照显式传入相同阈值。独立 FP16 默认 `--fp16-tol 0.001`，显式的 `--tol` 优先。
- `-DSVD_EXTENDED_GRAM_REFINEMENT=ON` 在编译时扩大近阈值点积的复核范围。这会增加部分块的求解成本，`--tol` 的默认值不变。[严格阈值试验](docs/REPORT.md)单独报告，未合入主表。
- `--projection-steps 1..8` 设置正交迭代次数。普通迭代默认 k<512 时为 1，512≤k<2048 或 k≥8192 时为 3，其余为 4。`--refresh-after N` 指定第 N 步后重投影，默认第 1 步。此参数和 `--no-refresh` 互斥。
- `--qr-row-order norm|none` 对照 QR 前排序与原始行序，`--qr-q thin|full` 切换内部 Q 的生成方式。长矩阵默认按补齐尺寸选择薄 Q。有关 `--left-basis`、`--tall-seed`、`--tall-product`、`--tall-final` 和 `--micro` 的适用条件见[参数表](docs/ASPECT.md)。
- `--mp-fp16-max-sweeps` 设置种子轮数上限，新迭代路径默认为 1。种子无需达到最终收敛阈值。`--mp-fp16-block` 与 `--mp-fp32-block` 单独控制种子与精化的块大小。
- `--block auto|16|32|64` 设置块大小。独立 FP16 默认 core-local 调度下启用块缩放，`--fp16-plain` 对照原半精度格式。`--repeat` 在同一进程重复计算。`--fixed-sweeps` 只适合评估固定工作量。
- 新迭代路径默认启用精化阶段的未变块对跳过，`--mp-skip-unchanged-pairs off` 可关闭。独立 FP32 可用 `--skip-unchanged-pairs` 开启。启用时最多支持 256 个行块。最终参数、实际轮数和收敛信息以各次 `metrics.json` 为准。
