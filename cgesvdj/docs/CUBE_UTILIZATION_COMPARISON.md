# cgesvdj 与 paco-mixed-only 的 Cube 利用率对比

## 结论

用户预期是复数版本的计算量与通信量之比更高，因此 AIC Cube 利用率应明显更高。现有 `msprof op` 证据不支持这个判断。

在同一 shape 和条件数的两份 512×512 `msprof op` 采集中，复数 cgesvdj 的 Cube 绝对时间确实增加了约 2.99 倍，但 AIC 端点总时间增加约 3.53 倍，所以 Cube 占比反而下降了 0.269 个百分点。

| 512×512，条件数 10000 | cgesvdj complex | paco-mixed-only real | complex / real |
|---|---:|---:|---:|
| AIC 时间，μs | 41488.735 | 11736.617 | 3.535× |
| AIC Cube 时间，μs | 612.394 | 204.891 | 2.988× |
| AIC Cube 利用率 | 1.476% | 1.745% | 0.846× |
| AIC Scalar 利用率 | 31.732% | 48.805% | 0.650× |
| AIC MTE1 利用率 | 0.665% | 1.895% | 0.351× |
| AIC MTE2 利用率 | 0.870% | 2.778% | 0.313× |
| AIC Fixpipe 利用率 | 1.063% | 3.922% | 0.271× |
| AIV Vector 利用率 | 12.049% | 12.092% | 0.996× |
| AIV Scalar 利用率 | 9.666% | 23.330% | 0.414× |

这里的 Cube 利用率是 `PipeUtilization.csv` 的端点比例，不是理论 FLOP 占比。不同管线可以重叠，所有比例不能相加为 100%。

## 大尺寸 cgesvdj 的完整 MIX kernel

最终有效的完整求解采集如下。它使用 20 个 AIC 和 40 个 AIV，数据来自同一最终配置的 `msprof op` application replay。

| shape | AIC Cube | AIC Scalar | AIC MTE1 | AIC MTE2 | AIC Fixpipe | AIV Vector |
|---|---:|---:|---:|---:|---:|---:|
| 4096×4096 | 33.09% | 49.13% | 15.72% | 23.95% | 13.91% | 25.07% |
| 8192×8192 | 36.45% | 32.17% | 20.90% | 13.27% | 17.97% | 15.86% |

8192×8192 的正常运行 trace 还显示 AIV 平均显式等待约 2.932 s，AIC 平均显式等待约 0.619 s。AIC 端点的 Gram、Apply、QR 选基和刷新范围分别约为 1.440 s、1.671 s、1.045 s 和 3.266 s。等待与传输、局部事件会扩大 AIC/AIV 端点总时间，因此仅增加复数乘加数量不会自动转化为更高的 Cube 占比。

## paco-mixed-only 的阶段级参考

本地 `paco-mixed-only` 保留了 4096 阶选基矩阵乘的逐核 `PipeUtilization`。这个文件不是整次 SVD 的单 kernel profile，因此只作为阶段级参考。

| paco-mixed-only 阶段 | AIC Cube | AIC Scalar | AIC MTE1 | AIC MTE2 | AIC Fixpipe |
|---|---:|---:|---:|---:|---:|
| structured-fp32，step 1 | 98.78% | 4.10% | 41.70% | 64.62% | 38.05% |
| structured-fp32，step 2 | 99.52% | 3.71% | 42.07% | 67.52% | 15.47% |

这说明 paco 的结构化 FP32 选基乘法专门把 AIC 工作集中到 Cube。它不能直接代表 paco-mixed-only 的完整 SVD 利用率。当前本地没有同口径、同 shape 的 paco-mixed-only 完整 8192 `PipeUtilization` 文件。

## 为什么复数版本没有得到更高 Cube 利用率

从 512×512 的直接对比看，复数版本的 Cube 时间增加了，但 MTE1、MTE2 和 Fixpipe 的绝对时间没有按同样比例增加，AIC 总时间主要被更长的标量、控制和同步范围拉长。对大矩阵，cgesvdj 还包含复数 Gram、旋转参数处理、B/V 双更新、QR 选基和 AIV 协作等待。这些阶段都会增加端点经过时间，部分工作没有映射为 Cube 指令。

因此当前瓶颈更接近“Cube 工作已经增加，但 AIC/AIV 管线没有被 Cube 工作持续占满”。对 8192×8192，下一步优化优先级应放在以下位置

1. 减少 AIV 等待 Gram 和 Apply 发布的空转时间。
2. 降低 AIC Scalar、版本轮询和局部同步开销。
3. 提高 Gram/Apply 阶段的 Cube 连续工作长度，减少小 tile、Fixpipe 和 MTE 间隙。
4. 重新采集 paco-mixed-only 的完整 8192 profile 后再做最终的整算子利用率结论。

## 证据路径

- 512 直接对比的 cgesvdj profile  
  [`profile-current-512/PipeUtilization.csv`](../evidence/current-lapack-test-20261225/profile-current-512/raw/OPPROF_20261225065512_KIHCVDQEALKDNDVJ/PipeUtilization.csv)
- 512 直接对比的 paco-mixed-only profile  
  [`profile-real-512/PipeUtilization.csv`](../evidence/current-lapack-test-20261225/profile-real-512/raw/OPPROF_20261225065756_HJITIZAFJIRGTZAO/PipeUtilization.csv)
- 4096 完整 cgesvdj profile  
  [`profile-4096/summary.json`](../evidence/optimization-20261224/delivery-validation/profile-4096/summary.json)
- 8192 完整 cgesvdj profile  
  [`profile-8192/summary.json`](../evidence/optimization-20261224/delivery-validation/profile-8192/summary.json)
- 8192 cgesvdj trace  
  [`trace-8192.csv`](../evidence/cube-resident-opt-20261225/trace-8192.csv)
- paco-mixed-only 阶段级 profile  
  [`profile_pipe.csv`](../../paco-mixed-only/evidence/adaptive/profile_pipe.csv)

`msprof op` 的 application replay 会扰动运行时间。本文只使用 PMU 管线比例做部件诊断，性能结论仍以未挂 profiler 的 ACL stream event 计时为准。

