# 验证记录

## 环境

验证于 2026 年 12 月 24 日在服务器 `server` 完成。设备为 Ascend 910B3，ACL 逻辑设备 1 对应物理 NPU 7。CANN、Ascend C、runtime 为 8.2.RC1 / 8.2.0.0.201，CCEC 为 clang 15.0.5，主机 GCC 9.4.0，Python 3.9.2，NumPy 1.26.4。完整版本输出见 [environment.txt](environment.txt)。

最终代码在全新 `build-final` 目录完成 AIC、AIV 与主机编译，见 [build.log](build.log)。本地源代码哈希见 [SOURCE_MANIFEST.json](../SOURCE_MANIFEST.json)，使用 `python3 tests/source_manifest.py --check` 可复核。

## 最终测试结果

| 测试 | 结果 | 覆盖 |
|---|---|---|
| CPU 数学与调度 | 4 个测试通过 | 共轭符号、等范数旋转、列对完备性、稠密一维补空间 |
| 本地对比工具 | 2 个测试通过 | 条件谱生成可复现、实数与复数探针误差诊断 |
| NPU full | 158 个数值用例通过 | 150 个矩阵用例，8 个核数/刷新组合 |
| NPU large | 5 个数值用例通过 | 1024×320、320×1024、512×512、8192×3、3×8192 |
| NPU extended | 15 个数值用例通过 | 条件数 1e6/1e8、额外种子、秩亏、8191 尾块、Fourier 弱方向 |
| CLI | 通过 | 4 个向量输出组合、覆盖后清除关闭文件、未收敛返回码、非法参数、尺寸/文件错误、NaN/Inf、谱溢出 |
| msprof | 通过 | 一个 cgesvdj MIX 任务，KernelLaunchWithHandle 计数为 1 |
| 本地静态检查 | 通过 | Ruff、Python 编译、源文件哈希 |

最终版本共通过 178 个数值用例。完整数值结果见 [full 集](final-device.csv)、[large 集](large-final.csv)、[extended 集](extended-final.csv)与[汇总](final-summary.json)。核数测试覆盖 1、2、7、20 个 AIC，各对应 2、4、14、40 个 AIV，分别开启与关闭 Cube 刷新，且每组合完整求解 4 次。扩展集每用例完整求解 3 次。

full 最终回归使用 4 个独立进程分片执行，结果分别为 46、38、37、37 个通过。每个进程各用专用临时输入/输出目录。该回归用于功能验证，其时间受并发影响。large、CLI 和 profiler 在 full 全部分片退出后顺序执行。

参考为 NumPy complex128 SVD。检查 sigma 降序、非负、有限，以及以下指标。

- 重构相对误差 `||U S Vh−A||F / ||A||F`。
- 奇异值整体相对误差 `||s−s_ref||2 / ||s_ref||2`。
- 两侧正交误差 `||Uᴴ U−I||2` 与 `||Vh Vhᴴ−I||2`。
- 两侧三元组相对残差 `||A V−U S||F / ||A||F` 与 `||Aᴴ U−V S||F / ||A||F`。

测试上限为普通范围重构、谱与三元组误差 8e-5，正交误差 5e-4。次正规数输入使用 2e-3 的重构/谱/三元组上限，以容纳 FP32 输出量化。上述整体谱误差不能解释为每个极小奇异值的相对误差保证。

## 最终大尺寸数据

原始数据见 [large-final.csv](large-final.csv)。下列时间为 ACL kernel 事件，排除打包、上传、下载与文件输出。

| 尺寸 | 重构相对误差 | U 正交误差 | Vᴴ 正交误差 | 扫描数 | kernel 毫秒 |
|---|---|---|---|---|---|
| 1024×320 | 3.64e-6 | 1.42e-5 | 7.20e-6 | 9 | 36.88 |
| 320×1024 | 3.62e-6 | 7.12e-6 | 1.35e-5 | 9 | 36.66 |
| 512×512 | 5.22e-6 | 1.72e-5 | 1.02e-5 | 12 | 102.46 |
| 8192×3 | 1.34e-7 | 2.43e-7 | 1.36e-7 | 3 | 0.98 |
| 3×8192 | 9.06e-8 | 1.28e-7 | 7.49e-8 | 2 | 2.06 |

这些是功能测试中的单次计时，未做独占环境的统计性能实验，也未与实数基线或 GPU 比速。

## 开发中修复

早期版本的累计旋转范数漂移由每轮正列缩放与倒数平方根 Newton 修正减轻。Cube 刷新移到前两轮后，最终正交性由后续 Jacobi 精化保障。

扩展条件数测试发现固定 0.25 的正交补候选范数门限可能拒绝稠密、低余维补空间。最终采用 0.5/sqrt(H) 门限，并加入 81 阶 Fourier 基、一个 1e-8 弱方向的设备回归。该用例最终通过，重构误差 8.67e-11，两侧正交误差分别为 2.26e-7 与 0，完整求解重复 3 次。

## 原始记录的下载状态

功能与 profiler 检查均已在服务器返回成功。下载期间服务器 SSH 端口 20016 与 Ping 间歇失去响应。恢复连接时已补齐全部数值 CSV、分片退出码与 full、extended、large、CLI、CPU 原始日志。

profiler 导出 CSV、[端点 trace](profile-final/trace.csv)、[metrics](profile-final/metrics.json)与[摘要](profile-final/summary.json)也已补齐。API 统计确认 KernelLaunchWithHandle 计数为 1，op_summary 对应一个 MIX_AIC 任务，Block Dim 为 20，Mix Block Dim 为 40。当前证据下载状态记录于 [final-run-status.json](final-run-status.json)。

服务器工程保留在 `/home/zhushengrui/cgesvdj-20261224.Uj4K0c/cgesvdj`。最终产物位于 `build-final`，分片为 `device-final-0` 至 `device-final-3`，扩展集为 `extended-final`，profiler 位于 `profile-final`。

带 `pre-fix-` 前缀的记录来自候选门限修复前的回归，仅保留开发历史，不用于证明最终完整源码的数值结果。

## 与实数基线对比

用户追加要求对比 64、4096、8192 阶等方阵及不同条件数。独立对比工具及两项 CPU 检查已完成，按澄清使用原生复数与原生实数输入，详见[对比方案与状态](../docs/COMPARISON.md)。

## 范围限制

- 已实测最大方阵为 512×512，最大长边为 8192。8192×8192 尚未验证，接口接受该尺寸并不构成该尺寸的性能或稳定性实测结论。
- 当前为 FP32 复数单边 Jacobi 实现，未迁移实数基线的 FP16、QR 与 INT8 补偿加速。
- 弱方向补全保留奇异值，替换低于默认 sigma_max×1e-6 的方向。极小谱分量不保证高相对精度。
- per-endpoint trace 的 Vector 等待与列对 MTE 计时已实现，MIX 等待未单独插桩。AIC 的 MTE、Cube、Fixpipe 细分占用需查看 profiler 导出数据。
