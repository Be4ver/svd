# 910B3 的数据与同步约定

## 实测环境和入口

本工程在 `server` 的 Ascend 910B3 上运行。CANN 为 8.2.RC1，安装包版本为 V100R001C22SPC001B231。Ascend C 使用该工具包自带的 Bisheng clang 15.0.5（aarch64，2025-07-23），编译器、runtime 与 acllib 的组件版本号均为 8.2.0.0.201，运行时为同一安装的 ACL、ACLNN，`npu-smi` 版本为 25.5.1。Python 3.9.2、NumPy 1.26.4、SciPy 1.13.1 用于生成输入和离线验证。测试映射为物理 7、ACL 逻辑 1，切换机器时须一起检查映射和空闲检测脚本。

[主核入口](../src/blocked_jacobi_fused.cpp) 使用 `KERNEL_TYPE_MIX_AIC_1_2`。满配时 `core_id=0..19`，每组一个 AIC 和两个 AIV。`lane=0,1`，`worker=2*core_id+lane`。核内以 `__DAV_C220_VEC__` 区分 AIV 路径。[独立 FP32 和 FP16](../src/main.cpp) 在关闭 QR 时可只启动 G 个组，参与者严格为 G 个 AIC、2G 个 AIV。设备测试覆盖 G 为 1、3、7、20。启用 QR 时始终启动 20 组，Jacobi 作业可限于 G 组，物理端点全部参加外层阶段屏障。迭代流水线要求全 20 组。独立的投影展开、行重排和缩放核为 `KERNEL_TYPE_AIV_ONLY`，各启动 40 个 AIV。ACLNN 库内核由运行库调度，不把它们计入自定义混合核的核数或计数器。

## 作业和所有权

[调度](../src/core_local_schedule.hpp) 以 `b=16,32,64` 行为块，`d=2b`。有效行向上补到偶数个块，至少 2 块，令块数为 N，行跨度 `rp=N*b`，列跨度 `cp=ceil(cols/32)*32`。矩阵行优先，尾行尾列补零，输出只写有效范围。每轮有 `jobs=batch*N/2` 个独立作业。每作业处理两个不同的块。作业 j 分给 `2*(j%G)+(j/G)%2` 号 AIV，整数除法，AIC 负责对应的两条队列。N 为 2 的幂时，第 r 轮以 `x XOR (r+1)` 配对，按掩码的最低置位插入零位选取第一个端点。其他偶数 N 使用轮转法。正反映射、依赖和跳过判定使用相同排列。[主机测试](../tests/schedule_test.cpp) 检查每轮互斥、每对恰好一次、反向映射和队列覆盖。

一次启动对应一代独立的工作区。Jacobi 逻辑描述符 v1 由该代、`e=sweep*(N-1)+r`、作业 j、矩阵号、两个端点、块尺寸、精度位和所在队列确定。每个参与端点用相同的游标规则还原描述符。版本和请求序号均为 64 位。没有依靠 GM 指针值判断代次。各阶段的存储与释放条件如下。

| GM 对象 | 唯一写入者与读者 | 布局和有效期 |
|---|---|---|
| 工作矩阵 B | 初始化 AIV 按块或行写。AIC 在本轮独占该对的两块。AIV 只在旋转提交前读取修正所需原行 | `[batch,rp,cp]`，FP32 或 FP16。两个块版本均到 e 后可读，写完成后各自变成 e+1 |
| Gram | AIC 生成，所属 AIV 读取 | `[jobs,d,d]`，FP32。`GramAck(token)` 后有效。同一槽下次使用前，旧消费者已完成参数计算 |
| 旋转 R | 所属 AIV 生成，相应 AIC 读取 | 每个作业配一个或两个 `d*d` 个 FP32 大小的槽。有 Q 时按 `e&1` 轮换。块缩放时每槽依次放半精度 `D⁻¹RD` 和 `R`。前者用于 B，后者用于 Q |
| 工作 Q | AIV 初始化，AIC 延迟更新，AIV 输出 | `[batch,rp,rp]`，与 B 同精度。独立 Q 版本。上一个延迟 Q 消费完成后才允许轮换复用旧旋转槽 |
| 缩放与增益 | AIV 分块或分行写，计算角度和最终排序的 AIV 读 | 每条记录 8 个 FP32。全局缩放之后存每块 D，有 Q 时追加每行增益。D 在初始化屏障后只读，增益在行范数屏障后对其他端点可见 |
| 请求、应答、块版本和跳过缓存 | [CoreSignals](../src/core_local_sync.hpp) 按队列或块分配写端。修改代只在活跃变换时更新 | 每条独立占 64 B，标量发布。请求、应答、B 与 Q 版本分区。`Abort` 表示本次启动无效。缓存两端的修改代，整块和跨块两类检查的覆盖关系见 [pair_version_cache.hpp](../src/pair_version_cache.hpp) |
| 收敛与最终输出 | 各 AIV 发活跃位，AIV 0 汇总。排序由每矩阵一个所有者完成，输出按行分片 | 32 B 一条。归约者逐条读取对应 sweep 的记录，汇总后再判停。最终结果含轮数、收敛位和 `0x424a5356` 完成标志 |
| 诊断计数 | 每个端点在每一轮 sweep 后写一个专用槽，主机在流完成后读 | [格式 v1](../src/stage3_profile_layout.hpp)，每端点每 sweep 占 2 条 64 B 缓存行。仅诊断构建且显式启用时分配 |

## 局部流水与跨核依赖

1. AIC 通过 [PACO GEMM](../src/paco_gemm.hpp) 读 GM 的配对行，进入 L1 和 L0A/B，Cube 在 L0C 累加 FP32。FP32 在 d≤64 时 Gram 的 L1/L0 K 为 512/128，B、Q 更新的 L1 N 为 512。更大的 d 保持已有分块。FP16 的[分块表](../src/paco_gemm_tile_policy.hpp)按可用槽容量限定 K、N。
2. [VectorSweep 和 CubeSweep](../src/core_local_pipeline.hpp) 对一条队列的 `GramRequest → GramAck → ApplyRequest → ApplyAck` 使用单调递增 token。负请求保留序号并指明无需计算或无需改写。跳过时同样推进依赖。预取只针对当前轮两端均已就绪的独立作业。没有就绪作业时，AIC 仍可处理另一条队列和延迟 Q。
3. [Cube 端](../src/fused_cube.hpp) 的 `FIX_S` 先完成 Gram 写回再发布应答，B 和 Q 同理先写回再推进版本。[Vector 端](../src/fused_vector.hpp) 用 `MTE2_V` 保护 GM→UB 后的向量消费，用 `V_MTE3`、`MTE3_V` 等保护旋转写出和 UB 复用。AIC 通过 `S_MTE2` 排序获取后的搬入。标量发布使用 `DataSyncBarrier<MemDsbT::DDR>` 和 `DataCacheCleanAndInvalid`，读端失效缓存并重新加载。上述事件只处理指定的读写依赖。
4. [DeviceBarrier](../src/fused_common.hpp) 使用 `CrossCoreSetFlag` 和 `CrossCoreWaitFlag`。AIV 经 PIPE_MTE3 完成本侧汇合并通知 AIC，AIC 经 PIPE_FIX 汇合后放行 AIV。所有已启动组包括本轮无作业的端点均到达。默认路径的汇合阶段依次为缩放部分量完成、初始化完成、每个 sweep 的收敛归约与 Q 排空、行范数完成、排序完成、输出完成。备用分阶段路径另外在每轮的打包、Gram、参数/应用和结束处汇合。只有在共同的收敛判断处才可正常提前退出。
5. 监视器超时、缺失的阶段完成标志或越界轮数使该次结果无效。主机只在流完成后读终态。每次重复运行重置标志、版本域和按需启用的缓存。诊断版本分别记录等待版本、Gram、Apply、Q 释放和参数计算，AIC 的调度剩余时间含轮询及其他控制开销。

## 迭代预处理和重投影

[主流程](../src/triangular_mixed.hpp) 在同一 ACL 流内按 `QR1 → 种子 → 逐步 QR 和更新 → FP32 Jacobi → 排序与输出` 排序。所有 `aclnnMm`、`aclnnPermute` 和 `aclnnQuantMatmulV3` 调用使用预建的执行计划。每种操作的工作区按最大需求分配，前一消费者完成后才交给下一操作。[原生 QR](../src/mp_native_qr.hpp) 的描述符与按调用区分的完成记录覆盖 1 至 8 步以及高矩阵额外的一次右基 QR。A、L、B 都是紧凑行主序 FP32，A 只读。L 有两个 m×n 缓冲，B 有两个 n×n 缓冲。计算下一步时读旧槽、写另一槽。无 U 时可省略无后续读者的 L 更新。最后一次 QR 之后才将 W 作为 `diag(σ)Vᵀ` 的暂存。种子与精化共用容量足够且生命周期互斥的暂存区，分别拥有结果、状态和同步区。

[投影描述符 v1](../src/projection_contract.hpp) 在默认构建中的 `phase=0,1,2..8` 依次表示右操作数展开、左操作数逆序展开、七次乘积累加。每阶段占 40 条 64 B 完成记录，包括标签 `0x44504700+phase`、AIV 号和处理数。启动前置为哨兵，主机检查所有 360 条，对每个 AIV 单独推导应处理的元素数并逐条校验。

- [AIV 展开和累加](../src/mp_projection_kernel.cpp) 中编号 w 的 AIV 处理从 `4096*w` 开始、间隔 `4096*40` 的连续片段，尾片用 `DataCopyPad`。每个调用只写自己的有效区间。64 KiB UB 分成两个 FP32 区、一个 INT32 区、FP16 和 INT8 中转区。`MTE2_V`、`V_MTE3`、`MTE3_V`、`MTE3_MTE2` 分别约束加载、写回、重用向量槽和下一个搬入。`MTE3_S` 在发布完成行之前排空输出。零工作量端点同样发布记录。
- [乘积计划](../src/mp_projection.hpp) 计算 `left[k,r]ᵀ input[k,c]`。七层有符号 INT8 存储各占 `7kr`、`7kc` 字节。第 t 层按 K=(t+1)k 读取两块连续切片，库调用的 INT32 结果 P 和 FP32 累加 H 均为 r×c。一次 P 消费结束后下一次乘积才覆盖 P。使用单个 FP32 单位 scale，不加偏置。所有输入维度不超过 8192。
- 浮点数位构建使用 `phase=0,1,2..11` 和 480 条独立完成记录。AIV 仍占 64 KiB UB，舍入后直接从 FP32 局部张量写出数位。两个 GM 数位栈占 `40kr` 和 `40kc` 字节。库调用和结果为 FP32，最大 K 为 81920，层间使用相同的槽位与流顺序。8192 阶方阵的两份数位栈合计 5 GiB，默认构建为 896 MiB。这里未计其他工作矩阵、FP32 乘积槽、QR 工作区或运行时开销。
- [高矩阵重投影](../src/tall_refresh.hpp) 将 Aᵀ 作为左操作数，V 作为右操作数。独立的 Aᵀ 和 AV 缓冲在该步 QR 完成前保持有效。额外的 QR 使用专属描述符和完成槽。W、Q、R 临时空间的重用只发生在先前消费者结束之后。
- [最终行重排](../src/mp_reorder_kernel.cpp) 的 40 条状态记录和[缩放核](../src/mp_vlow_kernel.cpp)的完成标签均在流同步后校验。相邻核之间通过单流顺序传递所有权，未增加设备全局屏障。

上述链接均指本次实机编译和执行所使用的源码。设备端功能、投影对照、批量隔离及分阶段计数结果见 [实验报告](REPORT.md)。
