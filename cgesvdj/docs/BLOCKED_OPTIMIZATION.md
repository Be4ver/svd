# 复数分块 Jacobi 协议

目标为原生 complex64 的 8192 阶求解耗时不超过同机 paco-mixed-only 四倍。
分块路径通过 --block 32 显式启用，默认逐列路径保持可用。

## 环境和数据

CANN 8.2.RC1，Ascend C MIX_AIC_1_2。C 取 1..20，固定启动 C 个 AIC
与 2C 个 AIV。QR 选基要求 C=20。Args ABI 为 4，固定 224 字节。

B、V 为列主序实虚分离平面，物理内存也可解释为每列对应一行。
两个 32 列块构成 64 行局部矩阵，H=B_pair B_pairᴴ。AIC 计算
Hr=Br Brᵀ+Bi Biᵀ 与 C=Bi Brᵀ，AIV 合并 Hi=C−Cᵀ。
局部旋转使 H_new=Q H Qᴴ，AIC 更新 B_pair=Q B_pair 和 V_pair=Q V_pair。

| 存储 | 生产者与消费者 | 布局和释放条件 |
|---|---|---|
| scratch | pair 的 AIC 与 AIV | 每 pair 六个 64×64 FP32 平面，Gram 完成后交给 AIV，旋转完成后交回 AIC |
| scratch 平面 0、2 | AIC 写，AIV 读 | Hr 和 C，平面 1 保留未使用 |
| scratch 平面 3、4、5 | AIV 写，AIC 读 | Q 实部、虚部、负虚部 |
| rowVersions | 当前块的 AIC owner | 每块 64 字节，slot 0 为修改版本，slot 1 为完成匹配数 |
| pairCache | 当前配对 AIC | 每索引槽 64 字节，记录规范化块序的两个修改版本和完整/跨块检查模式 |
| Gram-ready、rotation-ready | pair 的 AIC、AIV | 各自一行 64 字节，单写者，单调 epoch |
| qrWork、qrGather、qrEye | 内置 QR 的 AIC、AIV | 阶段专用 GM 空间，QR_DONE 后才能复用 |
| product、uout、vout | QR、矩阵乘和输出阶段 | 由阶段屏障转移所有权，uout 与初始化输入 a 同址 |

所有 GM 分配至少 64 字节对齐。INITIALIZED 之后 a 已全部消费，
允许复用为 QR 打包空间和最终长侧输出。每个 repeat 在计时外重新上传 a。
只读 acube 始终独立保存原始输入，直到最后一次 A·V 刷新完成。

## 局部传输与旋转

Gram 在一次 K 遍历内共享实虚输入，累计两个 L0C 输出，减少重复 GM 读取。
L1 实虚 tile 各使用两槽预取，L0A/L0B 各两槽。Apply 使用 64×128 输出
tile 与四个实乘，输入实虚 tile 在原位存储前都已载入 L1。
TQue 事件保护 GM→L1→L0 和 MMAD→Fixpipe 依赖与槽复用。

AIV 的局部 64×64 Gram、旋转、临时数据和 Gather 索引全部位于 UB。
首个匹配执行完整局部轮转，后续匹配只执行跨块轮转。
最终只检查扫描使用完整局部检查，显著非正交项仍计为未收敛。

未变化缓存只认证没有产生旋转的检查。完整认证可满足跨块检查，
跨块认证不能替代完整检查。任何块的修改版本变化都令旧认证失效。
每个 BlockedSweeps 阶段重新清空缓存，包括 QR 和刷新之后。

## 相位和参与集合

| 相位 | 参与集合 | 完成与可见性要求 |
|---|---|---|
| INITIALIZED | C AIC、2C AIV | B 与 V 初始化完成，随后全体 MIX 屏障 |
| CACHE_RESET、MAILBOX_RESET | 同上 | AIV 分区重置版本与 mailbox，全部端点到达后启动迭代 |
| GRAM_READY | 每 pair 的 AIC、AIV | AIC 两个 Fixpipe 与本地队列完成后发布 epoch，AIV 等待匹配 epoch |
| ROTATION_READY | 每 pair 的 AIV、AIC | AIV 完成 Q 的 MTE3 后发布 epoch，AIC 等待匹配 epoch |
| APPLY_DONE | 取决于模式 | B、V 的 Fixpipe 及缓存元数据全部完成后释放块 |
| SWEEP_COUNTS、SWEEP_STATUS | C AIC、2C AIV | 每 AIV 独占计数行，全体发布，AIV0 合并，再全体发布停止决定 |
| QR 各阶段 | C AIC、2C AIV | Gram、增广、QR、转置、应用和合并之间使用命名 MIX 屏障 |
| OUTPUT_DONE | C AIC、2C AIV | 排序、归一化、弱方向补全完成后允许 host 下载 |

MIX 屏障的 CrossCoreSetFlag/WaitFlag 组合沿用 paco-mixed-only 的
fused_common.hpp。标量发布和轮询使用 SDK 的 DDR DataSyncBarrier、
DataCacheCleanAndInvalid 与 volatile GM 读取。局部 PipeBarrier 不承担跨核同步。

## 流水线模式

`off` 每轮使用 GRAM_READY、ROTATION_READY、APPLY_DONE 三次全体屏障。

`round` 每轮仅保留全体 APPLY_DONE。pair 的 AIC owner 为 pair mod C，
AIV owner 为 2*(pair mod C)+(pair/C) mod 2。每个 owner 按轮与 pair 顺序
处理，Gram 与局部旋转可重叠，空闲端点仍参加轮末屏障。

`on` 用块完成版本连接相邻轮。AIC 在两个输入块 slot 1 均等于当前匹配
序号后启动 Gram。Apply 完成后发布两个块的下一版本，恒等旋转与缓存跳过
也推进版本。每块每轮恰好一个 owner，依赖从前一轮指向后一轮。固定 pair
的 scratch 在 owner 完成前一轮 Apply 后才复用。扫描末尾仍使用全体屏障。

epoch 按实际 matching 数递增。短 XOR 前缀的轮数变化不会产生版本间隙。
阶段开始重置版本与 mailbox，并由全体端点执行 RESET。

## QR、前缀与停止

刷新前可执行 0..8 次初始扫描。该阶段省去末尾随后会被刷新覆盖的只检查
扫描。QR 选基将 B 的 Gram 做复数 Householder QR，并同时变换 B、V。
最终在只读输入上刷新 B=A·V，再以相同 FP32 判据精化。

首次 QR 前没有初始扫描且 K=Kpad 时，V 为完整单位矩阵，可将提取的 Qᴴ
直接复制为 V。存在补零短边时保留通用乘法。最后一步 QR 之后立即刷新 B，
因此省去该步随后会被覆盖的 B 变换。V 的最后一步变换始终完成。直接复制
由 AIV 分片写入两个平面，经 IDENTITY_BASIS_READY 全体 MIX 屏障发布。

band-passes 为 power-of-two 块数时的较短 XOR 匹配前缀次数，每次仅访问
nb/16 个匹配。之后完整覆盖所有块对，前缀中不会提前声明最终收敛。
非 power-of-two 块数使用完整 circle schedule。

最终精度门槛和两侧向量检查保持独立。设备收敛标志不能代替外部残差、
谱误差与正交性验证。性能与已验证范围见 OPTIMIZATION.md。
## 轮换前缀

band-cycle 启用时，第 s 个短前缀使用从 s*rounds+1 开始的 XOR mask，
mask 在 1..nb-1 内循环。每个匹配仍覆盖每个块恰好一次，epoch 继续按
实际轮数推进。AIV 的完整/跨块判据仍使用前缀内轮号，缓存跳过使用
显式完整检查要求，不能由物理 mask 反推。默认关闭该实验。

## 局部多遍与早期粗精化

local-sweeps 可选 1..4 遍。每遍完整局部调度恢复相同的行顺序，Gram 与 Q
继续保留在同一 AIV 的 UB 中，仅在全部局部遍结束后发布一次 ROTATION_READY。
共享 scratch 的生产者、消费者和完成条件均不变。默认一遍。

coarse-sweeps 默认零。启用后，仅在刷新后短前缀和指定数量的早期完整扫描
使用 max(tolerance, coarse-tolerance)。随后恢复 tolerance，并以严格阈值
完整覆盖所有块对。粗阈值阶段即使没有旋转也不能声明最终收敛。
缓存认证同时携带粗阈值阶段标记，粗阶段的认证不能用于严格阶段。
阶段内阈值保持不变，因此同一标记不会对应两个不同阈值。

coarse-hf32 为调优开关，默认关闭。开启时只有粗阶段 Gram 使用 HF32，
Gram 的 MMAD 与 Fixpipe 全部完成后恢复 FP32，B、V 的 Apply、QR、刷新和
最终严格 Gram 保持 FP32。它不改变 buffer 布局、所有权或跨核 epoch。
此开关的最终精度和性能需单独实测。本轮通过完整输出验证的参数、误差与
同卡比较见 [优化报告](OPTIMIZATION.md)，不能由粗阶段阈值推断最终精度。
