# 原生复数与实数对比证据

2026 年 12 月 24 日在 Ascend 910B3 完成。设备、计时口径、矩阵构造及性能解释见[对比报告](../../docs/COMPARISON.md)。本目录保存完整实验和补测的原始文本记录，不包含体积较大的矩阵文件或可执行文件。

## 完整实验

- [运行脚本](run_compare.sh)与[配置及二进制哈希](results/configuration.json)。
- [设备环境](environment.txt)、[基线编译日志](baseline-build.log)、[基线源文件哈希](baseline-source-manifest.json)。基线共 85 个文件，已与本地 paco-mixed-only 逐项核对。
- [完整日志](benchmark.log)和[退出码](supervisor.exit)，退出码为 0。
- [32 次正式调用及 8 次预热](results/records.jsonl)，40 次均收敛且通过配置的外部精度检查。
- [完整 CSV](results/comparison.csv)与[JSON 汇总](results/summary.json)，共 8 组尺寸/条件数。

results 下每个配置目录保留 input.json、参考谱、每次求解的 metrics.json、trace.csv、result.json、奇异值 CSV、stdout 和 stderr。input.json 包含矩阵 SHA-256。复数矩阵实部、虚部均非零。小尺寸实际使用 complex128 或 float64 CPU SVD，大尺寸保留构造谱并使用 16 个高斯探针检查。

## 补测

- [补测脚本](recheck.py)与[顺序启动脚本](run_recheck.sh)。脚本先等待完整实验进程退出，再使用原始 SHA-256 一致的 4096 阶、条件数 10000 输入。
- [补测配置](results-recheck/configuration.json)、[调用记录](results-recheck/records.jsonl)、[汇总](results-recheck/summary.json)。
- [补测日志](recheck.log)与[退出码](recheck.exit)，两次调用通过，退出码为 0。
- [补测设备占用日志](environment-recheck.log)，每 10 秒采样，采样时未观察到同卡其他任务。

主实验与补测分开汇总，未选择性替换主实验数据。补测的复数与实数耗时比约 320.30。

## 共享环境与证据边界

[4096 阶占用快照](environment-during.txt)和 [8192 阶监测记录](environment-8192.log)显示其他 batch_bench 任务曾使用物理 NPU 7。[暂停后快照](environment-after-pause.txt)与[实验后快照](environment-after.txt)也保留在此目录。未终止或修改其他任务。

64 与 512 阶各算子预热 1 次后正式运行 3 次，报告中位数。4096 与 8192 阶各算子无预热，正式运行 1 次。两个算子保留各自默认收敛判据与算法路径，设备时间排除主机文件处理，详细范围见报告。

构造谱没有替代舍入后矩阵的精确谱，随机探针也不等同于完整残差矩阵或正交性谱范数。原始 178 个完整数值回归用例及 profiler 记录位于本目录上一级。
