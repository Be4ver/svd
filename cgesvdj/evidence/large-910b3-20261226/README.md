# 910B3 大方阵复数 Jacobi SVD 对照

在同一张 Ascend 910B3 上，与首版 `adaptive-v2` 相比，4096 阶的三组输入耗时下降 24.3% 至 27.2%，8192 阶下降 5.0% 至 8.4%。六组复数求解时间均低于同阶 `paco-mixed-only` 的 3.5 倍。最接近目标上限的是 4096 阶、条件数 10000 的输入，三次中位数 545.2 ms，目标上限 554.4 ms。

## 完整薄 SVD 耗时

单位为毫秒，均为三次设备计时的中位数。降幅按相同 complex64 输入上的两版耗时计算。表中 PACO 使用实数 FP32，末列为新版复数耗时除以 PACO 耗时。

| 阶数 | 输入 | PACO | 首版 v2 | 新版 v2 | 耗时降幅 | 相对 PACO |
|---:|---|---:|---:|---:|---:|---:|
| 4096 | 条件数 10000 | 158.4 | 719.8 | 545.2 | 24.3% | 3.44× |
| 4096 | 条件数 100 | 206.1 | 846.0 | 615.6 | 27.2% | 2.99× |
| 4096 | 高斯随机 | 233.4 | 946.3 | 716.7 | 24.3% | 3.07× |
| 8192 | 条件数 10000 | 1252.4 | 4174.3 | 3965.3 | 5.0% | 3.17× |
| 8192 | 条件数 100 | 1518.6 | 4875.4 | 4467.0 | 8.4% | 2.94× |
| 8192 | 高斯随机 | 1761.1 | 5302.3 | 4937.8 | 6.9% | 2.80× |

[逐组汇总与阶段计时](comparison.csv)可通过 `python3 summarize.py` 重新生成。脚本核对两版复数输入 SHA-256、计时中位数、每次收敛状态、精度结果和最后一遍完整精扫的活跃数。

| 尺寸 | PACO 与首版 v2 | 新版 v2 |
|---|---|---|
| 4096 | [原始记录](base4096/summary.csv) | [原始记录](new4096/summary.csv) |
| 8192 | [原始记录](base8192/summary.csv) | [原始记录](new8192/summary.csv) |

### 计时和输入

- 设备为物理卡 6、进程可见编号 0，CANN 8.2.RC1。20 个 AIC 和 40 个 AIV 执行 MIX 内核。详见[环境与二进制哈希](environment.txt)。
- 基线复数算子为 [d9cbdc0](https://github.com/Be4ver/svd/commit/d9cbdc053547c735101afa819ebf51a8b0d90650)。两版均用 `--plan adaptive-v2`，输出 U、σ、Vᴴ，保持默认容差 1e-6 和默认弱方向阈值。计时取各遍 ACL 事件 `kernel_ms`。
- PACO 使用 [单次启动版本](https://github.com/Be4ver/svd/tree/e3761dc4d7ab77c9e2f860b07133d0c1bd8d7756/paco-mixed-only)，核对了服务器构建目录中的源文件，差异仅为两行注释。运行 `--plan adaptive --compute-u on --compute-vt on`。三遍求解在一个内核内进行，取各遍 `stream_ms`，其中已包含准备工作。另存 `launch_ms_per_solve` 作为 ACL 事件均值参考。
- 每次测量都保留第一次执行。同卡串行执行各算子，基线和新版分阶段测量。各计时排除主机打包、上传下载、文件读写及精度验证。服务器为共享环境，3.5 倍是这些输入上的实测目标，耗时会受其他负载、谱分布和样本数量影响。
- 固定条件数测试采用相同几何奇异值谱、独立实数和复数正交基。高斯对照使用服务器保留的复数样本，并取其实部作为实数输入。高斯两侧的实测条件数不同，4096 阶约为 4847（复）、7418（实），8192 阶约为 14094（复）、62829（实）。每个目录的 `input.json` 给出输入哈希与参考谱来源。

## 哪些改动有效

1. 4096 阶每轮只有 64 个块对，平均每个 AIC 仅负责 3.2 个块对。按 XOR 掩码最高位分配槽，保留原来每对的方向，在末尾两个 Apply 之前预取下轮 Gram。邮箱把 epoch 与跳过或旋转状态一起发布。4096 阶条件数 10000 的最后一次执行中，20 个 AIC 的平均显式等待由 [313.6 ms](base4096/4096-cond10000/v2/trace.csv) 降至 [156.0 ms](new4096/4096-cond10000/new/trace.csv)。
2. 4096 和 8192 阶的粗扫描半径分别为 12、32 个列块。粗阶段跳过的块对没有收敛证书，后续 FP32 完整匹配会检查它们。4096 阶采样为中等集中时多做一步 QR，减少后续旋转。对于相互独立的稀疏枢轴，AIV 在 UB 内一次构造至多 12 个复数旋转。
3. 8192 阶的剩余时间主要花在大矩阵计算。条件数 10000 时，[新版 trace](new8192/8192-cond10000/new/trace.csv) 的 AIC 平均 Gram、Apply 和选基时间分别约为 1226、1053、1115 ms。与 [旧版 trace](base8192/8192-cond10000/v2/trace.csv) 相比，等待减少约 79 ms，Gram 减少约 114 ms。后续可优先研究减少 Gram 和 Apply 的数据搬运。各计数取最后一遍，同步时间可能重叠，不能直接相加估计加速空间。

可查看 [4096 阶逐轮记录](new4096/4096-cond10000/new/sweeps.csv)、[8192 阶逐轮记录](new8192/8192-cond10000/new/sweeps.csv)和[协议说明](../../docs/BLOCKED_OPTIMIZATION.md#4096-和-8192-阶流水线)。

## 精度检查

每组对最后一次完整输出执行 [16 个固定随机探针](../../tests/benchmark_compare.py)，检查重构、伴随重构、双侧等距性与奇异三元组。额外检查谱有限、非负、降序和相对谱误差。条件数已知时使用转为单精度前的预设谱，高斯样本按实际文件用 complex128 或 float64 的 NumPy SVD 求参考谱。重构、谱、三元组相对误差门限为 8e-5，等距性门限为 5e-4。探针只估计误差，未逐元素形成完整的 8192 阶重构矩阵。

六组新版输出全部通过。最大相对谱误差为 8.80e-6，重构和伴随重构探针的最大误差分别为 1.98e-5 和 1.99e-5。双侧等距性探针误差最大为 2.82e-5，奇异三元组探针误差最大为 3.38e-5。

[4096 阶](new4096/4096-cond10000/new/accuracy.json)及 [8192 阶](new8192/8192-cond10000/new/accuracy.json)条件数 10000 的重构探针相对误差分别为 4.71e-6 和 1.05e-5。单个最小奇异值的相对误差会波动，8192 阶此项从旧版的 2.50e-6 增至 2.09e-5，整体谱误差为 4.18e-6。

[采样盲区测试](direct.log)在两个尺寸的单位阵中加入三对非采样列的复相关，强虚部枢轴落在跨块位图的第 63 位。每个尺寸重复三次，均触发旋转并收敛，受影响列的最大元素误差为 1.20e-7 以内。

[24 组 v2 设备回归](v2checks.csv)中 23 组收敛，零扫描预算用例按预期报告未收敛。对实际输入进行 complex128 参考计算，最大相对谱误差 2.43e-6，最大相对重构误差 4.92e-6。另有 [13 组原计划兼容性检查](prior.json)和 [18 项单元测试](unit.log)通过。

## 复现

分别构建实数 PACO、首版 v2 和当前版本，设置环境变量 `PACO`、`V2` 指向前两者可执行文件。进入当前版本的 `cgesvdj` 目录，使用空的输入和报告目录。下列命令生成两种固定条件数的实数和复数输入。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j6
export OPENBLAS_NUM_THREADS=4
for n in 4096 8192
do
    python3 tests/generate_optimization_inputs.py --size "$n" --conditions 10000 100 \
        --kinds real complex --output "data/inputs-$n"
done
python3 tests/benchmark_large.py "$PACO" "$V2" ./build/cgesvdj_main \
    --inputs data --output report --device 0 --repeat 3
python3 tests/check_large_pipeline.py ./build/cgesvdj_main --device 0
python3 tests/check_v2.py ./build/cgesvdj_main --device 0
python3 tests/check_adaptive.py ./build/cgesvdj_main --device 0
python3 -m unittest discover -s tests
```

以上命令默认将三种算子写入同一报告目录。分开测量时使用 `--sizes 4096` 或 `--sizes 8192`，配合 `--solvers real v2` 和 `--solvers new` 指定对应目录。追加高斯输入时传入 `--gaussian DIR`，在 `DIR/N/input` 放复数文件，在 `DIR/N/real` 放实数文件。各目录包含行主序 `A_batch.bin`、`spectrum.npy` 和含 size、kind、condition、input_sha256 的 `input.json`。原始大矩阵留在服务器，仓库只保留元数据与测量结果。
