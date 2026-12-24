# 与 paco-mixed-only 的对比

## 当前状态

对比脚本已完成，CPU 数据生成和误差诊断测试通过。服务器连接恢复后已开始重新编译本地实数基线。按用户澄清，复数路径使用非零虚部的原生复数输入。4096×4096 与 8192×8192 的精度及收敛性仍待本次实测验证。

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

512 阶及以下分别使用舍入后实数输入的 NumPy float64 SVD、复数输入的 complex128 SVD 作谱参考。大尺寸保留构造谱，并分别记录 float32/complex64 舍入相对于构造矩阵的 Frobenius 误差。大尺寸的逐奇异值误差以构造谱为参考，不能当作舍入后矩阵精确谱误差。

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
