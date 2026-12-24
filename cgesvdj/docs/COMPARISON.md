# 与 paco-mixed-only 的对比

## 实测结论

2026 年 12 月 24 日在 Ascend 910B3 的 ACL 逻辑设备 1、物理 NPU 7 完成全部 8 组 shape/条件数对比，32 次正式调用和 8 次预热均收敛且通过配置的精度检查。两个工程独立编译，复数路径使用实部、虚部均非零的 complex64 输入，实数路径使用 float32 输入。

当前 cgesvdj 大方阵耗时显著高于本地 paco-mixed-only。以下为当前默认实现的实测，包含算法路径与收敛扫描数的差异，不能解释为复数算术本身的固有成本。

## 设备耗时

时间单位为毫秒。64 与 512 阶取三次正式调用中位数，4096 与 8192 阶为单次正式调用。T_c/T_s 为复数与实数耗时比，反向加速比 T_s/T_c 大于 1 才表示 cgesvdj 更快。

| shape | 目标条件数 | cgesvdj ms | paco-mixed-only ms | T_c/T_s | T_s/T_c |
|---|---|---|---|---|---|
| 64×64 | 100 | 3.027 | 2.713 | 1.116 | 0.896354 |
| 64×64 | 10000 | 3.717 | 2.615 | 1.421 | 0.703632 |
| 512×512 | 100 | 121.205 | 10.953 | 11.066 | 0.090363 |
| 512×512 | 10000 | 158.946 | 9.740 | 16.319 | 0.061279 |
| 4096×4096 | 100 | 41074.863 | 206.775 | 198.645 | 0.005034 |
| 4096×4096 | 10000 | 51872.109 | 160.555 | 323.079 | 0.003095 |
| 8192×8192 | 100 | 359058.906 | 1521.067 | 236.057 | 0.004236 |
| 8192×8192 | 10000 | 502523.500 | 1247.744 | 402.746 | 0.002483 |

完整有效位见 [comparison.csv](../evidence/comparison-native/results/comparison.csv) 与 [summary.json](../evidence/comparison-native/results/summary.json)。原始 8 组结果均保留，补测单独保存，避免混用采样。

## 精度与扫描数

以下列出复数结果。小尺寸谱参考来自舍入后输入的 complex128 SVD，大尺寸谱参考为构造谱。重构和正交性使用下文的 16 个高斯探针，正交列取两侧较大值。

| shape | 目标条件数 | 复数扫描数 | 实数 FP32 扫描数 | 实数 FP16 扫描数 / 选基步数 | 复数整体谱误差 | 复数重构探针 | 复数正交探针最大值 |
|---|---|---|---|---|---|---|---|
| 64×64 | 100 | 10 | 7 | 1 / 1 | 1.72e-7 | 1.42e-6 | 2.09e-6 |
| 64×64 | 10000 | 14 | 6 | 1 / 1 | 1.25e-7 | 1.36e-6 | 2.34e-6 |
| 512×512 | 100 | 14 | 10 | 0 / 2 | 2.38e-7 | 5.33e-6 | 6.75e-6 |
| 512×512 | 10000 | 20 | 9 | 0 / 2 | 2.15e-7 | 4.71e-6 | 7.92e-6 |
| 4096×4096 | 100 | 18 | 14 | 0 / 2 | 6.13e-7 | 2.65e-5 | 2.42e-5 |
| 4096×4096 | 10000 | 25 | 12 | 0 / 2 | 3.97e-7 | 2.05e-5 | 2.30e-5 |
| 8192×8192 | 100 | 20 | 14 | 0 / 3 | 9.36e-7 | 4.84e-5 | 4.22e-5 |
| 8192×8192 | 10000 | 28 | 12 | 0 / 3 | 5.25e-7 | 3.59e-5 | 3.87e-5 |

实数结果也全部通过同一组外部精度检查，各项指标见原始汇总。8192 阶、条件数 10000 的复数最小奇异值相对构造谱误差为 5.82e-5，整体谱误差与最小奇异值相对误差的含义不同。

## 性能解释与测量限制

复数版本逐列对在 AIV 上计算共轭内积并直接旋转 B、V，Cube 只在前两轮后执行一次四实乘刷新。基线的 adaptive 路径使用 QR 选基、结构化 FP32 乘法、三角化后的 Jacobi 和补偿刷新。当前实测中，512、4096、8192 阶基线的 FP16 扫描数均为 0，因此这些大尺寸差距不能只用 FP16 与 FP32 的区别解释。

设备 trace 支持逐列对路径为主要耗时来源。4096 阶、条件数 100 的 AIV 平均 pipeline 时间约 37.940 秒，Vector 屏障等待约 2.970 秒，AIC 刷新最大约 0.0139 秒。8192 阶同条件数对应约 337.761、20.522 和 0.158 秒。pipeline 包含约 16.522 / 157.825 秒的列对传输及其完成等待。上述为端点统计，不能跨端点相加或当作纯指令占用率。

这是共享服务器测试，未取得独占设备。4096 阶、条件数 10000 的复数调用期间，物理 NPU 7 上出现其他 batch_bench 任务。为避免继续启动本任务的后续调用，曾短暂停止本任务的 Python 协调进程，子求解进程保持运行，因此该次进程墙钟时间还受到协调进程暂停影响。8192 阶、条件数 100 的复数调用也检测到其他任务。原始占用记录见 [environment-during.txt](../evidence/comparison-native/environment-during.txt) 和 [environment-8192.log](../evidence/comparison-native/environment-8192.log)。其他用例也没有独占承诺，大尺寸单次计时不能构成稳定的吞吐统计结论。

4096 阶、条件数 10000 使用原始 SHA-256 一致的输入再独立求解一次，两次调用均通过。复数补测为 51278.852 ms，实数为 160.098 ms，耗时比为 320.297，复数设备时间较首次降低约 1.14%。补测结果见 [results-recheck/summary.json](../evidence/comparison-native/results-recheck/summary.json)。每 10 秒采样的 [environment-recheck.log](../evidence/comparison-native/environment-recheck.log) 中，NPU 7 只观察到本次 cgesvdj 进程，采样间隙仍不能排除其他短任务。主表保留首次完整实验，补测单独保存。

## 矩阵与配置

| 方阵尺寸 | 目标条件数 | 预热调用 | 正式调用 |
|---|---|---|---|
| 64×64 | 100、10000 | 每算子 1 次 | 每算子 3 次 |
| 512×512 | 100、10000 | 每算子 1 次 | 每算子 3 次 |
| 4096×4096 | 100、10000 | 0 次 | 每算子 1 次 |
| 8192×8192 | 100、10000 | 0 次 | 每算子 1 次 |

每个尺寸分别为实数与复数路径生成两组高斯随机矩阵的 FP64 QR 正交基或酉基，以相同几何衰减奇异值构造稠密矩阵，再分别舍入为 float32 与 complex64。同一路径的各条件数复用该尺寸的两组基。复数输入的实部、虚部均非零，输入元数据记录虚部的 Frobenius 范数占比。两路径的 shape、目标条件数与构造谱相同，矩阵元素独立生成。

两算子均请求两侧奇异向量，使用 20 AIC、40 AIV。每次进程调用只求解一次，显式指定 `--repeat 1`。按样本交替执行顺序，排除预热数据后取设备时间中位数。大尺寸默认仅一次正式采样，其统计代表性有限，可增加 `--large-samples` 和 `--large-warmups`。

paco-mixed-only 使用本地基线默认的 adaptive 计划，包含其 FP16、QR 与补偿刷新。cgesvdj 使用默认 FP32 复数 Jacobi 与 Cube 刷新。两者保留默认收敛判据，基线为 2.5 倍 FP32 机器精度，cgesvdj 为 1e-6。因此该实验衡量当前两套实现的默认配置表现。

## 计时与精度

设备时间取 ACL 流事件，cgesvdj 对应 `runs[0].kernel_ms`，基线对应 `launch_ms`。均排除文件操作和主机上传下载。另存完整进程墙钟时间，包含进程初始化、主机处理和 IO。实数基线的设备准备、缩放与复数版本的主机打包范围有差异，解释设备时间时需同时查看进程墙钟和两套设计。

512 阶及以下分别使用舍入后实数输入的 NumPy float64 SVD、复数输入的 complex128 SVD 作谱参考。input.json 中小尺寸 spectrum_reference 的通用文字写作 float64，实际代码按输入类型提升为 float64 或 complex128。大尺寸保留构造谱，并分别记录 float32/complex64 舍入相对于构造矩阵的 Frobenius 误差，约为 2.5e-8。未运行大尺寸 CPU SVD，大尺寸的逐奇异值误差以构造谱为参考，不能当作舍入后矩阵精确谱误差。

每次求解检查有限性、排序、非负性和退出码，并用 16 个固定种子的独立高斯探针计算重构、伴随重构、两侧正交与两侧三元组残差。探针结果是随机估计，不等同于完整谱范数。默认判定要求整体谱和残差小于 8e-5，两侧正交探针小于 5e-4。最小奇异值相对误差单独报告，不设置高相对精度承诺。

## 运行

两个工程分别按各自 README 构建后，在 Linux 服务器运行以下命令。请使用新的结果目录，工具会保留原始命令、二进制 SHA-256、矩阵 SHA-256、每次 metrics、trace、奇异值和误差记录。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
OPENBLAS_NUM_THREADS=16 python3 cgesvdj/tests/benchmark_compare.py \
  cgesvdj/build-final/cgesvdj_main \
  paco-mixed-only/build/jacobi_svd_main \
  --device 1 --sizes 64 512 4096 8192 --conditions 100 10000 \
  --output comparison-defaults
```

`comparison.csv` 和 `summary.json` 保存每个尺寸/条件数的对比。`complex_over_real_time` 为 T_cgesvdj/T_sgesvdj，`real_over_complex_time` 为反向加速比 T_sgesvdj/T_cgesvdj。后者大于 1 表示复数实现更快。`records.jsonl` 保存每次调用及其成功、失败或超时状态。只有已经完成的实测才会写入结果。

本次实际命令保存在 [run_compare.sh](../evidence/comparison-native/run_compare.sh)，[configuration.json](../evidence/comparison-native/results/configuration.json) 记录两个可执行文件 SHA-256。实数基线从本地 CMakeLists.txt 与 src 独立上传共 85 个文件并重新编译，文件哈希见 [baseline-source-manifest.json](../evidence/comparison-native/baseline-source-manifest.json)。复数可执行文件为此前完整 178 用例回归通过的 build-final 产物，源码未改动。
