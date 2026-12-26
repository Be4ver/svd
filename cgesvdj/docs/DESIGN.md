# 复数单边 Jacobi SVD 设计

## 环境与来源

目标为 Ascend 910B3。默认启动 20 个逻辑核，每核 1 AIC 与 2 AIV，共 60 个端点。支持以 `--cores 1..20` 启动前 C 个核，参与集合固定为 C 个 AIC 和 2C 个 AIV。未启动的端点不参加同步。

服务器 CANN、Ascend C 和 runtime 为 8.2.RC1，版本号 8.2.0.0.201。CCEC 基于 clang 15.0.5，主机编译器为 GCC 9.4.0。内核为 Ascend C，启动类型为 `KERNEL_TYPE_MIX_AIC_1_2`。历史逐列验证使用 ACL 逻辑设备 1、物理 NPU 7。分块优化正式对比使用逻辑设备 0、物理 NPU 6，均为共享设备。

本地基线为提交 `e3761dc4d7ab77c9e2f860b07133d0c1bd8d7756` 下的 `paco-mixed-only`。复用其直接 FP32 Cube row product 和 MIX 全体屏障结构，保持 AIC/AIV 分开的编译路径。复数实虚分离与四实乘结构参考以下服务器文件。

| 路径 | SHA-256 |
|---|---|
| project/cgeqrf/qr_custom.cpp | aed7e072be0cb613be9443824f00531c17be5c9f3bbbb4565fb9cc565e9e2871 |
| project/cgeqrf/gemm.hpp | 47b894836f192f5d0325b7c790377af035486a91b726764adca8e82966368503 |
| project/test/cpotrf/cpotrf/cpotrf.hpp | d44a3b32ef305bf807d830b37ff7ae8e031a2bb9f29c939e0d812c7f91117431 |
| project/test/cpotrf/cpotrf/gemm.hpp | 7fad20883f15e913bb090da7d0444f291807edbae8b495fb07f37962784af5ea |
| project/test/cpotrf/cpotrf/cpotrf_kernel.cpp | 48709a2809b56b4b2634a42aa4f22a354ca4960ae7cfd94d059f1069f59786a9 |

上述实现作为接口与复数运算参考。此工程独立构建，无 QR/Cholesky 运行时依赖。分块路径内置从 cgeqrf 适配的复数 QR 源文件。通用大矩阵路径使用设备端采样、FP16 预处理和 FP32 选基，详见[分块协议](BLOCKED_OPTIMIZATION.md)。

## 数学约定

薄分解为 A = U diag(sigma) Vᴴ，K=min(M,N)。输入为 complex64。内部将长边记为 H，短边记为 K。

M≥N 时工作输入 X=A。M<N 时工作输入 X=Aᴴ。内部维护 B=X V，起始 V=I。宽矩阵返回 U=V_internal 和 Vᴴ=U_internalᴴ，因此两次共轭不能省略。

每对列 x、y 的 Gram 元素为 alpha=xᴴx、beta=yᴴy、gamma=xᴴy。令 rho=abs(gamma)，delta=beta-alpha。使用稳定的小根

`t = sign(delta) * 2*rho / (abs(delta) + sqrt(delta² + 4*rho²))`

delta=0 时取正号。c=1/sqrt(1+t²)，s=c*t*gamma/rho。对 B 和 V 同时右乘

`J = [[c, s], [-conj(s), c]]`

即 x'=c*x-conj(s)*y，y'=s*x+c*y。实虚部显式展开。gamma 的虚部为 sum(x_real*y_imag-x_imag*y_real)。CPU 测试验证纯虚 gamma、负相位和等范数情形。

轮转赛调度将奇数 K 补一个虚拟列。每轮中每个真实列最多出现一次，一次完整扫描覆盖所有 K(K−1)/2 个列对。虚拟列不访问内存，空闲 AIV 仍执行相同屏障序列。

每轮扫描后对 V 各列归一化，同一因子也用于 B 对应列，保持 B=X V 关系。归一化因子用一次 Newton 修正改善 FP32 倒数平方根误差。各 chunk 的 Gram 累加采用 Kahan 补偿，chunk 内为 FP32 Vector ReduceSum。

## 逐列路径的阶段分工

| 阶段 | 执行者 | 输入 | 输出 | tile 与完成条件 |
|---|---|---|---|---|
| 输入与缩放 | host | 行主序复数 A | 列主序实虚双平面 X，Cube 专用行主序 X | 二次幂缩放，上传完成后启动 |
| 初始化 | 2C AIV | X | B=X、V=I | 每 AIV 分列，1024 FP32 元素 chunk，Vector 屏障结束 |
| 前两次扫描 | 2C AIV | B、V | 更新 B、V | 每 AIV 独占一个列对，每匹配结束同步 |
| 复数刷新 | C AIC | 不可变 X、当前 V | 四个实乘平面 | 64×64×64 FP32 Cube，关闭 HF32，Fixpipe 完成 |
| 刷新合并 | 2C AIV | 四实乘平面 | B=X V | 每 AIV 分配不重叠的 1024 元素区间 |
| 精化 | 2C AIV | 刷新 B、当前 V | 收敛列 | FP32 Jacobi，累计扫描不超过 max-sweeps |
| 范数与排序 | 2C AIV、AIV0 | B | sigma、顺序 | 范数每列独占缓存行，AIV0 稳定降序排序 |
| 向量输出 | 2C AIV | B、V、顺序 | 排序后 U、V | 每列独占输出，B 列归一化 |
| 弱方向补全 | AIV0 | 已确定主方向 | 正交补空间 | 两遍复数 MGS，确定性单位向量候选 |
| 文件输出 | host | NPU 输出 | U、sigma、Vᴴ | 裁尾、恢复尺度、宽矩阵映射 |

Cube 实乘分别为 Xr Vr、Xi Vi、Xi Vr、Xr Vi。实部取第一项减第二项，虚部取第三项加第四项。RowProduct 读取列主序 V 的内存解释 Vᵀ，再与行主序 X 的内存行向量做内积，因此物理输出为 (X V)ᵀ，与 AIV 列主序 B 布局一致。四个输出平面写入不重叠地址。

刷新在最初两轮之后执行，随后继续 FP32 Jacobi。这样最终列正交判据直接作用于刷新后的 B。指定 `--refresh off` 可以测量纯 AIV 路径。该模式仍启动固定的 MIX 端点集合，AIC 参与 JACOBI_DONE 与 OUTPUT_DONE 两个全体阶段屏障。

## 共享数据契约

MIX 描述符为 `src/contract.hpp` 中的 Args，ABI=7，固定 256 字节。所有地址为 GM 地址，分配按至少 64 字节对齐。Hpad、Kpad 向上补到 64。有效矩形外全部为零。ABI 7 在最后一个字段传递粗扫描半径，大方阵流水模式扩展了 trace 并改变配对邮箱编码，主机和内核需要一起重编译。矩形 QR 使用两份连续描述符。自适应分流和单 AIV 例外见[分块协议](BLOCKED_OPTIMIZATION.md)。

| buffer | 布局与有效范围 | 生产者 | 消费者 | 复用与释放 |
|---|---|---|---|---|
| a，与 uout 同址 | 两个 Hpad×Kpad 列主序 FP32 平面 | host、随后 AIV | 初始化、随后 QR 或输出阶段 | INITIALIZED 后复用。每遍 repeat 在计时外重新上传 |
| acube | 两个 Hpad×Kpad 行主序 FP32 平面 | host | AIC | 调用期间只读 |
| b | 两个 Hpad×Kpad 列主序平面 | 配对列的 AIV owner | 下一轮列 owner | matching 屏障后转移 ownership |
| v | 两个 Kpad×Kpad 列主序平面 | 配对列的 AIV owner | 下一轮 AIV 与刷新 AIC | Jacobi 全体完成后 AIC 只读 |
| product | 四个 Kpad×Hpad 行主序实乘平面 | tile 对应 AIC | AIV | Fixpipe 全体完成后消费 |
| vout | 两个 Kpad×Kpad FP32 平面 | QR、分列输出 AIV | AIC 或 host | QR 与最终输出分阶段复用 |
| norms | 每个列范数占一个 64 字节缓存行 | 此列 AIV owner | AIV0 | 发布后至排序完成只读 |
| sigma、order | Kpad FP32、Kpad int32 | AIV0 | 全体 AIV 与 host | 排序屏障后只读 |
| lanes | 每 AIV 一个 64 字节缓存行 | 对应 AIV | AIV0 | sweep 发布完成后下一 sweep 重写 |
| status | 一个 64 字节缓存行 | AIV0 | 全体端点、host | 只允许 AIV0 写 |
| trace | 每端点一行，大方阵流水时另加 maxSweeps+1 行，每行 64 字节 | 对应端点，附加行由 AIV 0 写 | host | 调用结束后读取 |

Args 在 kernel 内不可变。逐列路径使用固定全体屏障。分块路径的 scratch、QR 工作区、缓存与带版本 mailbox 的所有权见 [分块协议](BLOCKED_OPTIMIZATION.md)。每次独立调用由 host 恢复输入并清零 status、trace，设备重新初始化 B、V 与阶段版本。

## 同步矩阵

| 相位 | 参与集合 | 原语与顺序 | 重置规则 |
|---|---|---|---|
| LOCAL_LOAD | 单 AIV | DataCopy GM→UB 后 PIPE_ALL，随后归约/旋转 | UB 同一 chunk 复用前完成 MTE3 |
| MATCHING_DONE | 全部 2C AIV | PIPE_ALL，CrossCoreSetFlag mode 0 / PIPE_MTE3 flag 0，Wait flag 0 | 每轮一次平衡 set/wait |
| SWEEP_PUBLISH | 全部 2C AIV | lane 独占行写与 DSB+DCCI，MATCHING_DONE，AIV0 合并 | 每轮同样三段序列 |
| JACOBI_DONE | 全部 C AIC 与 2C AIV | AIV mode 0 flag 0，mode 2 flag 2；AIC wait 2，mode 0 / PIPE_FIX flag 1，mode 2 flag 3；AIV wait 3 | 每调用一次 |
| REFRESH_DONE | 同上 | MIX 屏障，先完成 Fixpipe 输出再放行 AIV | refresh 为全体一致描述符字段 |
| OUTPUT_DONE | 同上 | MIX 屏障后允许 kernel 返回 | ACL stream 完成后 host 读回 |

mode 0 用于同类端点全体同步，mode 2 用于同一逻辑核 AIC/AIV 交接。两者组合得到 MIX 全体完成。Vector 局部 pipe 屏障不承担跨核任务。

标量发布使用 DataSyncBarrier DDR、DataCacheCleanAndInvalid SINGLE_CACHE_LINE / CACHELINE_OUT。消费前失效对应缓存行。mailbox 的 volatile GM 读取参考基线 CoreSignals。各标量 writer 分离缓存行，避免与 DMA 共享写同一缓存行。

经验证的仓库实现包括 `paco-mixed-only/src/fused_common.hpp`、`core_local_sync.hpp` 和 `mp_basis_mm_device.hpp`。服务器安装的 SDK 定义可在 `/usr/local/Ascend/ascend-toolkit/8.2.RC1/aarch64-linux/ascendc/include/basic_api/impl/dav_c220/` 中核查。工程已在目标环境编译与运行，未引入推测的同步 API。

所有空任务参与者保留相位序列。停止决定仅由 AIV0 写，全体 AIV 在同一个发布屏障之后读取。逐列路径 AIC 等待下一次 MIX 屏障，分块路径 AIC 执行 Gram 与 Apply。没有因列对为空而跳过的必需屏障。

## 数值边界与限制

host 检查实部、虚部均有限，使用最大绝对分量对应的二次幂归一化。SVD 计算全部在设备上完成。缩放后的初始最大列平方范数乘 1e-14 用作 Jacobi 绝对下限，避免浮点噪声列阻止收敛。此下限约对应最大初始列范数的 1e-7，相对于极小尾值不提供高相对精度保证。

弱列阈值默认 sigma_max×1e-6。弱列 U 的方向替换为前序列的确定性正交补，奇异值保持原样。对精确秩亏输入，尾部可能保留 FP32 舍入级非零值。对小于阈值的真实奇异值，替换方向会引入与阈值同阶的重构扰动。零矩阵输出单位矩阵的薄列，奇异值全部为零。

正交补候选取单位坐标向量，经过两遍 MGS 后接受范数大于 0.5/sqrt(H) 的候选。对 j<H 个正交列，至少一个坐标的剩余范数不小于 sqrt((H−j)/H)，因此门限随维度缩放。固定较大的门限会在余维很小时拒绝所有候选，扩展测试已包含该回归情形。

max-sweeps 为实际执行旋转的总扫描上限。额外一次只检查收敛。非收敛仍输出结果并返回 2。收敛表示 B 的显著列满足配对归一化相关性判据，最终误差还需结合向量正交性及残差检查。

支持尺寸 1..8192，当前调度复杂度为 O(H K²) 每扫描。分块与 QR 路径需单独验证精度和性能。输入存储在初始化后复用为长侧输出，刷新需四个 FP32 product 平面。8192 阶全方阵需要数 GB 设备显存。

## 仪器与计时

metrics.json 中每遍 kernel_ms 为 ACL event 时间，排除主机打包、H2D、D2H 和文件输出。repeat 每遍各启动一次 MIX kernel。

trace.csv 保存最后一遍的每端点 SYS_CNT 差值，按每秒 50,000,000 ticks 换算。AIV pipeline_ticks 包含列对计算、局部传输和列归一化。wait_ticks 单独记录 Vector 跨核等待。pair_mte_ticks 记录列对 load/store 及其完成等待，arithmetic_and_normalization_ticks 为 pipeline_ticks 减 pair_mte_ticks，含循环、归约与归一化，不能等同纯 Vector 指令时间。AIC cube_ticks 含该核的 MTE、Cube、Fixpipe 与局部事件等待。分块 AIC 的 wait_ticks 记录显式屏障与版本等待，pair_mte_ticks 记录完整 Gram 范围，arithmetic_and_normalization_ticks 记录完整 Apply 范围，均含传输与局部同步。最新插桩构建中，分块 AIC 的 finalize_ticks 记录全部 QR 选基步骤的经过时间，包含传输与同步。较早构建未记录此项，不能把零值解释为 QR 无成本。AIV 的 finalize_ticks 仍记录弱方向补全与等待。不同端点计数不能相加解释为 kernel 耗时。msprof op 的管线利用率可重叠。
