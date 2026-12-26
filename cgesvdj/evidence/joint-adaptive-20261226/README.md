# PACO 联合自适应的复数移植

2026-12-26 在 Ascend 910B3、CANN 8.2.RC1 上使用 Release 构建。
交付版本为独立实验目录 `joint2`。[环境记录](joint2/environment.txt) 包含
编译器、可执行文件和源码清单的 SHA-256。工作区与[真机源码清单](joint2/SOURCE_MANIFEST.json)
一致，ABI 5。选择规则和同步协议见[分块协议](../../docs/BLOCKED_OPTIMIZATION.md)。

## 同卡性能对照

基线为上一版 `fp16e`，由主机选择 FP16 轮数，固定两步 QR 和普通 FP32 乘法。
新版按 PACO 的规则联合选择三项，结构化后端还使用了更大的对齐分块。
两版在物理卡 6（ACL 0）上先后运行，使用相同复数输入、20 AIC、40 AIV、
零次初始扫描、相同流水线和 2e-6 最终阈值。每组关闭向量文件写出，
同一进程独立求解三次。表中为 ACL 流事件耗时中位数，含新版设备采样、
试算、QR、刷新和精化。主机打包、旧版主机选轮、主机与设备间传输和文件操作在计时外。
设备共享，数字只代表这些输入和当时负载。

| 输入 | 上版 ms | 联合计划 ms | 耗时下降 | 新版 FP16 上限 / QR 步数 |
|---|---:|---:|---:|---:|
| 4096 随机 | [946.14](fp16e/jointbase-4096-random/metrics.json) | [921.06](joint2/adaptive-4096-random/metrics.json) | 2.65% | 2 / 2 |
| 4096 条件数 100 | [823.91](fp16e/jointbase-4096-100/metrics.json) | [793.24](joint2/adaptive-4096-100/metrics.json) | 3.72% | 0 / 2 |
| 4096 条件数 10000 | [714.51](fp16e/jointbase-4096-10000/metrics.json) | [684.69](joint2/adaptive-4096-10000/metrics.json) | 4.17% | 0 / 2 |
| 8192 随机 | [5416.72](fp16e/jointbase-8192-random/metrics.json) | [5062.86](joint2/adaptive-8192-random/metrics.json) | 6.53% | 4 / 3 |
| 8192 条件数 100 | [5343.49](fp16e/jointbase-8192-100/metrics.json) | [4545.90](joint2/adaptive-8192-100/metrics.json) | 14.93% | 0 / 3 |
| 8192 条件数 10000 | [4558.34](fp16e/jointbase-8192-10000/metrics.json) | [4067.35](joint2/adaptive-8192-10000/metrics.json) | 10.77% | 0 / 3 |

六组均选择 structured-fp32。固定几何谱根据输入相关性判断为 concentrated，
跳过 FP16。两组随机矩阵的第一次交叉投影使用完整实乘，此后利用实对称性。
每次求解的选轮上限、实际轮数和采样耗时均可从表内链接查看。

## 选基的开销

[首版联合计划](joint1/adaptive-8192-random/metrics.json) 按规则选择三步 QR，
在 8192 阶随机输入上的中位数为 5527.37 ms。最终版继续使用三步 QR，
将对齐时的基变换和 A·V 刷新改为 128 分块，非对齐情形保持 64 分块。
这次对照同时包含联合决策和乘法实现的变化。不能把全部收益归于自动选轮。

用 [summarize_trace.py](../../tests/summarize_trace.py) 统计同一随机输入最后一次
求解的每个 AIC 平均时间。各端点并行运行，分项不能直接相加。

| 版本 | 选基 ms | 分块 Gram ms | 分块 Apply ms | AIC 等待 ms |
|---|---:|---:|---:|---:|
| [上版](fp16e/jointbase-8192-random/trace.csv) | 1076.18 | 1505.82 | 1396.76 | 1210.36 |
| [首版联合计划](joint1/adaptive-8192-random/trace.csv) | 1499.13 | 1433.19 | 1178.52 | 1185.66 |
| [最终联合计划](joint2/adaptive-8192-random/trace.csv) | 1146.54 | 1422.51 | 1177.26 | 1176.54 |

## 完整输出精度

另在物理卡 6 上各做一次完整 U、Σ、Vᴴ 求解。随机矩阵参考谱为 NumPy
complex128 SVD，固定几何谱使用生成时指定的奇异值。沿用[上轮的保留输入](../fp16-seed-20261226/README.md)，
每个输入的 SHA-256 和参考谱来源保存在对应目录的 complex-input.json。
[验证程序](../../tests/benchmark_compare.py) 检查收敛、有限、降序、非负性、
谱误差和 16 个探针。谱误差、正反向重构和左右三元组误差均须低于 8e-5，
两侧等距性误差须低于 5e-4。下表的等距性和三元组取两侧较大值。

| 输入 | 相对谱误差 | 重构探针 | 等距性探针 | 三元组探针 |
|---|---:|---:|---:|---:|
| [4096 随机](joint2/gaussian-4096/4096x4096-cond4847.27/cgesvdj-0.result.json) | 3.82e-6 | 9.07e-6 | 3.92e-5 | 4.04e-5 |
| [4096 条件数 100](joint2/prescribed-4096/4096x4096-cond100/cgesvdj-0.result.json) | 3.21e-6 | 8.50e-6 | 3.87e-5 | 4.10e-5 |
| [4096 条件数 10000](joint2/prescribed-4096/4096x4096-cond10000/cgesvdj-0.result.json) | 1.48e-6 | 4.99e-6 | 3.81e-5 | 4.21e-5 |
| [8192 随机](joint2/gaussian-8192/8192x8192-cond14094.3/cgesvdj-0.result.json) | 2.28e-6 | 6.76e-6 | 5.01e-5 | 5.07e-5 |
| [8192 条件数 100](joint2/prescribed-8192/8192x8192-cond100/cgesvdj-0.result.json) | 9.06e-6 | 2.03e-5 | 5.16e-5 | 5.32e-5 |
| [8192 条件数 10000](joint2/prescribed-8192/8192x8192-cond10000/cgesvdj-0.result.json) | 4.17e-6 | 1.05e-5 | 5.44e-5 | 5.54e-5 |

物理卡 7 上的 [13 组联合计划用例](joint2/check_adaptive.json) 每组重复两次，
覆盖强虚部相关、分级、近正交、固定谱、非方阵、尾块、独立覆盖和回退。
[11 组旧版 FP16 回归](joint2/check_fp16.json) 和 [16 个 CPU 测试](joint2/unit.log)
也均通过。SSH 中断期间已启动的测试继续在服务器完成，重连后已核对结果。

## 复现

在 cgesvdj 目录构建后执行。下列命令使用新版本和计时配置。

```bash
python3 tests/source_manifest.py --check
python3 -m unittest discover -s tests -p 'test*.py' -v
OPENBLAS_NUM_THREADS=4 python3 tests/check_adaptive.py build/cgesvdj_main --device 1 --output check_adaptive.json
OPENBLAS_NUM_THREADS=4 python3 tests/check_fp16.py build/cgesvdj_main --device 1 --output check_fp16.json
./build/cgesvdj_main 0 8192 8192 input output \
  --plan adaptive --block 32 --initial-sweeps 0 --band-passes 5 --band-cycle on \
  --pipeline on --coarse-sweeps 2 --coarse-tolerance 1e-3 --coarse-hf32 on \
  --tolerance 2e-6 --compute-u off --compute-vh off --repeat 3
```

上版二进制用 `--basis-steps 2 --fp16-sweeps auto` 替换 `--plan adaptive`。
新版也可用 `--plan legacy --basis-steps 2 --fp16-sweeps auto` 复现该参数策略。
完整输出测试使用 `--compute-u on --compute-vh on --repeat 1`。
