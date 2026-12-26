# cgesvdj 分块优化报告

## 2026-12-26 PACO 联合计划

默认联合选择 FP16 轮数、QR 步数和 FP32 选基后端。结构化后端在对齐时
对基变换和刷新使用 128 分块。与上一版 `fp16e` 的主机自动选轮对照，
三次 kernel 时间中位数在 4096 阶下降 2.65% 至 4.17%，8192 阶下降
6.53% 至 14.93%。四组固定几何谱及两组随机矩阵的完整输出均通过
原精度门限。实测范围、复现命令和逐次记录见
[联合自适应对照](../evidence/joint-adaptive-20261226/README.md)。

## 2026-12-26 FP16 预处理

在下述分块路径上增加 `--fp16-sweeps auto`。独立构建的同一个程序在 910B3
物理卡 6 上对比开启、关闭预处理，保持相同的两次选基和 2e-6 最终阈值。
4096 阶复高斯矩阵的三次耗时中位数从 964.066 ms 降到 935.418 ms，
8192 阶从 6422.107 ms 降到 5401.650 ms。两者分别选择 1、4 轮 FP16。
完整输出使用独立 complex128 参考谱和 16 个探针检查。
两个规模的条件数 100 和 10000 几何谱样本均触发跳过。
采样规则及复测记录见 [FP16 预处理对照](../evidence/fp16-seed-20261226/README.md)。

## 2026-12-26 块间流水线同卡复测

本次调整了 Gram 操作数的搬入和释放顺序，让 Apply 的每个 L0C 槽容纳
一整个复数分片，并在异步流水线中提前计算两对 Gram。主机按 16 行转换输入和 U。
默认路径、收敛阈值、工作区和 ABI 保持不变。

以本轮起始代码为基线，关闭向量文件输出时，三次 kernel 耗时中位数在
4096 阶下降 19.57% 至 20.26%，8192 阶下降 12.73% 至 13.38%。
完整输出的同卡单次实数对照中，8192 阶条件数 100 和 10000 的耗时比分别为
3.569 和 3.654，4096 阶分别为 4.028 和 4.466。
详见[本轮对照、精度与性能计数器](../evidence/blocked-overlap-20261226/README.md)。

## 2026-12-24 验收结果

8192×8192 原生复数 SVD 在条件数 100、10000 的本轮测试中达到四倍目标，
复数与 paco-mixed-only 的耗时中位数之比分别为 **3.828、3.971**。
每组各三个正式样本，两侧奇异向量完整输出，全部通过独立精度检查。
条件数 10000 相对四倍门限的余量约为 0.7%，共享设备上的波动可能超过该余量。
这是所测输入与负载下的结果，无法保证任意输入的时间上限。

输入为实部、虚部均非零的 complex64 稠密矩阵。8192 阶条件数 10000 输入的
虚部范数占比约为 0.775。没有使用虚部为零的替代输入。

本轮最终配置如下，优化通过显式参数启用。

~~~bash
./build/cgesvdj_main 0 8192 8192 input output \
  --block 32 --basis-steps 2 --band-passes 5 --band-cycle on \
  --initial-sweeps 0 --pipeline on --local-sweeps 1 \
  --coarse-sweeps 2 --coarse-tolerance 1e-3 --coarse-hf32 on \
  --tolerance 2e-6
~~~

最终相关性阈值选为 2e-6，早期粗阶段为 1e-3。只有粗阶段 Gram 使用 HF32，
Apply、QR、刷新与最终 Gram 均为 FP32。默认逐列路径和 tolerance 1e-6 保持可用。
外部精度门槛在整个调优过程中保持不变。

## 同轮完整对比

测试于服务器 UTC 2026 年 12 月 24 日执行，对应用户本地上海时间
2026 年 12 月 25 日。环境为 CANN 8.2.RC1、Ascend 910B3、逻辑设备 0、
物理 NPU 6。两算子均使用 20 AIC、40 AIV，实数使用 adaptive 计划。
表内为 ACL stream event 的 kernel 时间中位数，排除主机打包、H2D、D2H
和文件 IO。T_c/T_s 为复数相对实数的耗时比，T_s/T_c 为反向加速比。

| shape | 条件数 | cgesvdj ms | paco-mixed-only ms | T_c/T_s | T_s/T_c |
|---|---|---|---|---|---|
| 64×64 | 100 | 3.034 | 2.936 | 1.033 | 0.9676 |
| 64×64 | 10000 | 3.886 | 2.643 | 1.470 | 0.6801 |
| 4096×4096 | 100 | 902.874 | 206.715 | 4.368 | 0.2290 |
| 4096×4096 | 10000 | 773.453 | 159.810 | 4.840 | 0.2066 |
| 8192×8192 | 100 | 5810.985 | 1518.074 | 3.828 | 0.2612 |
| 8192×8192 | 10000 | 4972.651 | 1252.218 | 3.971 | 0.2518 |

4096 阶沿用上述 8192 阶配置，没有单独做 shape 调优，其耗时比仍高于四倍。
64 阶使用 block 0、默认 tolerance 1e-6，其余参数默认，每组一个预热和
三个正式样本。大尺寸每组直接测三个正式样本，没有单独预热。
共 36 次正式调用和 4 次小矩阵预热全部通过。服务器为共享环境，未取得独占
设备，也未终止无关任务。样本数不足以给出稳定的尾延迟或置信区间。

完整命令、矩阵哈希、metrics、trace、奇异值和逐次误差见
[最终验证证据](../evidence/optimization-20261224/delivery-validation)。
[汇总 JSON](../evidence/optimization-20261224/delivery-validation/validation-summary.json)
与 comparison-all.csv 可由证据根目录的 summarize_delivery.py 重新生成。

| 二进制 | SHA-256 |
|---|---|
| cgesvdj 最终构建 | ff017f7bb9cbf58e8f7ae6c34b99208ec62e66567c53ca17488cf984dadae72e |
| paco-mixed-only | 8835a845c4f41cb0bf32a6f8d2c58dd60c3c9fa64ece3daae451dadbf4135752 |

最终构建从新目录 delivery-source 编译，30 个源码和测试文件的哈希逐一
匹配 SOURCE_MANIFEST.json。构建日志、清单与占用快照保存在验证证据中。

## 主要优化

- 配对两个 32 列块。AIC 生成 64×64 复数 Gram 并更新 B、V，AIV 求局部复数 Jacobi 变换。
- 适配服务器 cgeqrf 的原生复数 Householder QR，在设备内选基并同时更新 B、V。
- Gram 使用三个实乘，共享实虚输入读取并在 L1 双缓冲预取。Apply 使用四个实乘与 64×128 输出 tile。
- 私有 Gram-ready、rotation-ready epoch 重叠 AIC 与 AIV，块完成版本连接相邻轮的依赖。
- 缓存没有旋转的块对检查，块修改即失效，粗阶段与严格阶段的认证隔离，独立调用重置。
- 初始化后复用输入存储为长侧输出，8192 阶减少约 512 MiB HBM 分配。repeat 在计时外恢复输入。
- 省去刷新前会被覆盖的末尾只检查扫描，允许初始零次扫描。
- 首次 QR 前没有初始扫描且 K=Kpad 时直接复制提取的 Qᴴ 更新单位 V。补零短边保留通用乘法。
- 最后一步 QR 后马上刷新 B，省去该步会被覆盖的 B 更新，V 更新始终完整执行。
- 轮换短 XOR 前缀，早期粗阈值降低精化开销，随后恢复严格阈值与完整块对覆盖。粗阶段不能声明最终收敛。

buffer、tile、所有权、参与集合和同步协议见 [分块协议](BLOCKED_OPTIMIZATION.md)。
仍保持单个 MIX kernel，不调用 CPU SVD。

## 阶段计时与当前瓶颈

下表使用正常、未经过 profiler 重放的条件数 10000 首个正式样本。
单位为秒，每列为对应引擎端点的经过时间均值。

| 阶数 | AIC Gram | AIC Apply | AIC QR | AIC 显式等待 | AIV 局部旋转 | AIV 显式等待 |
|---|---|---|---|---|---|---|
| 4096 | 0.154 | 0.204 | 0.128 | 0.259 | 0.200 | 0.417 |
| 8192 | 1.440 | 1.678 | 1.034 | 0.616 | 0.796 | 2.937 |

8192 阶的 AIC 更新与 Gram 仍占主要计算范围，QR 约占总事件时间的五分之一。
AIV 的显式等待明显多于局部旋转计算，单独增加局部 Jacobi 遍数未带来最佳收益。
这些范围包含传输、队列事件和循环控制开销。不同 AIC、AIV 并发，不能将不同
端点的时间相加作为总耗时。AIC finalize_ticks 记录完整 QR 选基阶段，
AIV 同名字段保留弱方向补全含义。

阶段摘要见 delivery-validation/stage-summary.json。较早通过精度检查的
QR 3 步候选在 8192 阶条件数 10000 约为 6.779 秒，本轮为 4.973 秒，
耗时减少约 26.6%。两者来自不同轮次，正式复实比使用各自同轮基线。

## msprof op

按用户建议采集 PipeUtilization。CANN 8.2.RC1 使用 application replay，
输出父目录权限为 0700。tests/profile_op.py 保存命令、二进制哈希、日志
和 CSV，并检查成功日志及有效 AIC/AIV PMU 行。退出码零本身不足以认证成功。

最终配置的 4096、8192 阶完整求解均采集成功，valid=true，各包含 20 行 AIC
与 40 行 AIV。以下为未加权端点均值。

| 指标 | 4096 阶 | 8192 阶 |
|---|---|---|
| AIC Cube | 33.09% | 36.45% |
| AIC MTE1 | 15.72% | 20.90% |
| AIC MTE2 | 23.95% | 13.27% |
| AIC Fixpipe | 13.91% | 17.97% |
| AIC Scalar | 49.13% | 32.17% |
| AIV Vector | 25.07% | 15.86% |
| AIV Scalar | 58.76% | 13.89% |

这些管线比例可以重叠，不能相加作为互斥阶段占比。
标量计数包含控制与轮询，结合正常 trace 的等待范围可见控制和同步开销仍大。
Profiler 的四次应用重放分别报告 13、14、46、46 次扫描，均声明收敛。
PMU 表对应的任务时间约为 0.785 秒，而最后一次输出 metrics 为 3.728 秒。
8192 阶的四次重放为 15、15、47、47 次扫描，PMU 表的任务时间约为
4.967 秒，最后一次 metrics 为 23.729 秒。重放会扰动执行，不能将最后
一次 metrics 与 PMU 表拼为同一个样本，所有 profiling 时间均排除在
性能对比外。此处 PMU 用于部件诊断，不作重放输出的独立精度认证。
证据在 profile-4096、profile-8192 的 exports、msprof.log 和 summary.json。

较早版本的 8192 阶完整求解采集缺失 DeviceProf 数据，失败已保留，不用于
PMU 结论。较早成功的 512 阶和 8192 阶 Gram 专项也仅作为历史诊断。

## 数值验收

外部门槛保持不变，整体谱误差和重构、伴随重构、两侧三元组残差小于
8e-5，两侧正交探针小于 5e-4，最小奇异值相对误差单独报告。
本轮 4096、8192 阶所有复数正式样本的最大误差如下。

| 项目 | 最大值 |
|---|---|
| 整体谱相对误差 | 6.8950e-06 |
| 最小奇异值相对误差 | 2.0493e-05 |
| 重构探针 | 1.5925e-05 |
| 伴随重构探针 | 1.6012e-05 |
| 右侧三元组探针 | 4.4319e-06 |
| 左侧三元组探针 | 5.9592e-05 |
| U 正交探针 | 5.6070e-05 |
| Vᴴ 正交探针 | 1.4779e-05 |

对比使用构造谱和 16 个独立高斯探针。实数和复数基分别由 FP64 高斯矩阵
QR 得到，使用相同几何衰减谱，再舍入到 float32 或 complex64。两路径元素
独立，shape、目标条件数与构造谱一致。未执行大尺寸 CPU SVD。构造谱不等于
舍入后输入的精确谱，随机探针也不等于完整谱范数。

最终二进制另通过 16 组组合回归和 25 组扩展回归。小矩阵回归以 NumPy
complex128 SVD 为参考，完整计算残差、正交性与三元组误差，覆盖 1/2/7/20 核、
奇数尺寸、宽矩阵、秩亏、零矩阵、三种流水线、缓存关闭、刷新关闭、
QR 1/2/3 步、initial-sweeps 0/1/2 和 repeat 2/3。15 项 CPU 单元测试通过。

## 调优与拒绝记录

以下为 8192 阶条件数 10000 的选择性调优，单位毫秒。中间版本没有逐一
完成大尺寸完整输出认证，不能用调优时间替代正式对比。完整记录均在
optimization-20261224 中保存。

| 配置或阶段 | 代表性调优时间 ms |
|---|---|
| 轮末屏障、初始两次扫描、QR 3 步 | 8933.70、8857.19 |
| 跨轮流水线、初始两次扫描 | 8302.88 |
| 融合 Gram、初始两次扫描 | 8265.72 |
| 融合 Gram、初始零次扫描 | 6771.45 |
| 轮换前缀、QR 3 步 | 6691.80 |
| 粗阶段 2 次、QR 2 步、最终 1e-6 | 5633.03 |
| 同上，仅粗阶段 Gram 使用 HF32 | 5464.98 |
| 再省去 QR 冗余更新 | 5248.65 |
| 最终 2e-6、band 5 | 4953.33 |

64×256 Apply tile 实验约为 9970.58 ms，已撤回。仅用少量幂次匹配
替代完整覆盖的尝试未收敛，已撤回。当前短前缀之后恢复完整覆盖。

QR 3 步、band 4、局部 2 遍、全程 tolerance 1e-5 的候选耗时
5637.404 ms，但左侧三元组残差为 2.865e-4，超过 8e-5，已拒绝。

QR 2 步、band 4、coarse 2、粗阶段 HF32、最终 tolerance 3e-6 的候选
耗时 4961.921 ms，同轮实数为 1253.568 ms，但左侧三元组残差为
9.2165e-5，同样被拒绝。其 U 正交探针为 8.6034e-5，重构为 8.8296e-6。
拒绝结果保存在 local2-relaxed-validation 与 coarse3e6-validation，
没有修改外部精度门槛，也没有将这两个候选计为有效加速。

## 2026-12-25 follow-up

A valid `msprof op` capture and the saved trace show that asynchronous AIV
endpoints spend more time waiting for AIC Gram and Apply publication than doing
local rotation work. The follow-up changed the pair mailbox and row-version
pollers to amortize DDR cache invalidation over 32 volatile GM loads. Epoch
publication, visibility and barrier participants are unchanged.

The final follow-up build passed the 512×512 condition-10000 blocked numerical
check. A 8192×8192 condition-10000 run with output vectors disabled measured
4982.617 ms median over three samples. The previous delivery binary measured
5002.372 ms under the same reduced-output setup. This is a 0.9961 time ratio,
which is a small improvement within shared-device variation. The saved evidence
is in [wait-poll-opt-20261225](../evidence/wait-poll-opt-20261225).

A trial that widened `GramFused` K tiles from 512 to 1024 was reverted because
8192 execution returned `aclrtSynchronizeStream` error `ACL 507015`. The
validated source keeps the 512-wide tile.

## 2026-12-25 Cube follow-up

本轮进一步减少 AIC 控制和旋转矩阵搬运开销。`GramFused` 对一个 pair 的 512 列 K tile 复用 Fmatrix 描述符。Apply 阶段把同一个 3 平面旋转矩阵加载到 A2 一次，连续更新 B 和 V。

8192 阶、条件数 10000 的 reduced-output 测试中，最近一次三样本中位数为 4975.012 ms，paco-mixed-only 中位数为 1252.218 ms，复数与实数耗时比为 3.973。与上一轮 wait-poll 优化的 4982.617 ms 相比，单轮中位数下降约 0.15%，共享设备抖动仍然明显，因此该差值应视为小幅收益。

最近一次 trace 的 AIC 端点均值为 3265.7 ms Cube、1440.5 ms pair MTE、1670.7 ms Apply 和 618.7 ms 显式等待。之前有效的 `msprof op` 采样仍是当前管线瓶颈依据，AIC Cube 36.45%、AIC Scalar 32.17%。本轮重新采样由于服务器缺少 `libdcmi.so` 和 `libascend_hal.so` 无法获得新的 PMU 表。

本轮 512×512 条件数 10000 及多个非方阵 blocked 回归通过。交错 Gram/Apply、跨 pair HF32 保持、raw mailbox load 和跨矩阵预取实验没有保留，因为它们没有稳定收益或改变了收敛轨迹。
