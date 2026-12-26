# 复数分块 Jacobi 协议

4096、8192 阶方阵以同卡、同阶的实数 paco-mixed-only 设备时间的 3.5 倍作为调优目标。
联合计划默认启用符合条件的分块路径，也可通过 --block 32 显式启用。--block 0 保留逐列路径。

## 环境和数据

CANN 8.2.RC1，Ascend C MIX_AIC_1_2。C 取 1..20，固定启动 C 个 AIC
与 2C 个 AIV。QR 选基要求 C=20。Args ABI 为 7，固定 256 字节。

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

主机以 16 行为一组，在交错复数和分离平面之间转换输入及 U。
每列的平方范数仍按原始行序累加，末组仅处理有效行。宽矩阵仍先取共轭转置。
所有 GM 分配至少 64 字节对齐。INITIALIZED 之后 a 已全部消费，
允许复用为 QR 打包空间和最终长侧输出。每个 repeat 在计时外重新上传 a。
只读 acube 始终独立保存原始输入，直到最后一次 A·V 刷新完成。

## adaptive-v2 的附加阶段

主机向 MIX 传入只读 [Args](../src/contract.hpp)。reserved2 的第 25 至 28 位分别表示全自动 v2、无需长侧输出、无需短侧输出和矩形 QR。每遍求解前恢复输入和清零状态。微矩阵使用[独立的 AIV-only 入口](../src/micro/kernel.cpp)，不参加下述 MIX 同步。

- 所有 v2 分块路径共用主机预生成的 5 张 64×64 uint32 字节偏移表，共 80 KiB。主机在启动前上传到只读 GM。各 AIV 在首次使用时读取转置表，局部配对模式变化时只读取对应的两张轮转表。[Maps](../src/blocked_vector.hpp) 中的本地屏障依次保证上一次 Gather 已停止使用 UB 和新的 MTE2 数据已就绪。
- [矩形 QR](../src/qr_basis.hpp) 使用按 Hpad 分配的 W、Y 和 tau 空间，将列主序 a 原地分解。全体 60 个端点经 RECT_QR_READY 发布 R。每个 AIV 从所分配列 j 读取前 j+1 项，清零下三角和填充区，排除 Householder 向量。V 初始化为单位阵。RECT_R_READY 之后共同切换到紧邻的第二份只读描述符，Hpad 改为 Kpad，复用 B、V 和同步工作区。短边扫描结束后，需要长侧结果的任务恢复首份描述符，以未覆盖的 acube 刷新并执行完整精化。两阶段合用同一个扫描预算，各自重置配对版本、缓存和邮箱。
- 设备探测为近正交时，PLAN_READY 同时向所有端点发布零步选基的决定。B=X，V=I，无需再计算 X·I。随后对全矩阵做常规 FP32 旋转和收敛检查，任何未采样相关列仍然参与。
- 非带状粗扫描无旋转时，SWEEP_STATUS 发布的全局计数允许各端点一起提前切换为精扫。粗阶段缓存的证书不能用于精扫。短侧输出关闭时，只有不再依赖 V 做刷新之后的分块扫描才跳过 V 更新。种子和选基阶段保留全部必要的中间状态。

## 4096 和 8192 阶流水线

自动 v2 在这两个方阵尺寸、预算至少 12 次时设置 `reserved2` 第 29 位。每轮分别有 64 和 128 个槽，20 个 AIC 按步长 20 分配，40 个 AIV 维持原有的双通道消费顺序。每个匹配的掩码 m 从 1 开始。将槽号在 m 的最高置位处插入零得到 x，块对为 x 与 x xor m，按 m 最低置位为零的一方在前。每个无序对和原始方向都保持不变。

每个 AIC 在完成本轮前两个槽的 Apply 和行发布后，利用尾部两个 Apply 之前的空隙计算下一轮头两个 Gram。每次预取都等两行的完成版本达到当前 epoch。连续掩码在同一组 8 个值内时，下一轮槽 0..19 的输入来自本轮槽 0..23，下一轮槽 20..39 的输入来自本轮槽 16..39。两组生产者分别排在最早的两个尾部位置（4096 为 24、44，8192 为 88、108）前面。跨组时只有两行已就绪才预取，避免等待自己还没处理的尾部槽。每个 AIC 用两位记录已预取的槽，下一轮不重复发布。预取不跨越扫描末尾。[枚举测试](../tests/test_blocked_math.py)检查全部掩码与依赖边。

每个槽保留两个独立的 64 字节邮箱，Gram 由 AIC 写、AIV 读，旋转由 AIV 写、AIC 读。写者完成 Fixpipe 或 MTE3 后发布 `4 * epoch + state`，读取时先核对高位 epoch。低两位的 0 表示普通 Gram 或无需旋转，1 表示要应用 Q，2 表示跳算。跳算仍需应答并发布两行完成版本。槽在 Apply 消费完毕前不可复用。阶段切换沿用 MAILBOX_RESET 和全体 MIX 屏障。

粗扫描可按 `coarseRadius` 跳过物理距离过大的块对，单位为 32 列的块。此类跳算不签发未变化证书。精扫使用完整匹配，每个复用的证书必须与两行版本、精度阶段和检查范围一致。4096 阶的 concentrated 类在采样评分低于 6 时增加至三步选基。近正交输入仍直接精扫。

在跨块局部 Gram 中，若超阈值的非零枢轴至多 12 个且两端都没有重复，AIV 用同一 UB 工作区中的位图枚举它们，一次构造独立的复数 Givens 旋转。发生冲突或原始非平方判据不通过时，回到常规局部轮转。所有更新都经过行归一化和原有版本失效流程。最后一个局部旋转只需更新 Q，随即丢弃的 Gram 省去两次行变换。

每次主机启动前清零 trace。在已有的 60 行之后，AIV 0 独占每次精化扫描的 64 字节记录，最多写入预算加一行。主机同步后将最后一次求解的各轮耗时差、活跃块对数和匹配数写入 `sweeps.csv`。每毫秒 50000 个计数，该表不含选基、刷新和最终输出。

## PACO 联合自适应计划

令 H=max(M,N)，K=min(M,N)。默认 `--plan adaptive` 适用于 K≥512，
排除 H>K 且 K≤512 的 PACO 直接 QR 范围。主机先按形状判断，20 核、开启
刷新且未明确关闭分块或选基时启用联合计划。范围外沿用已有的复数路径。
选基后端按逻辑 K 判定，K≥1024 时优先 structured-fp32，K 不能被 128
整除时回退 fp32。手动指定 structured-fp32 的下限为 K=512，也要求对齐。

在同一次 MIX 启动内，40 个 AIV 在初始化复用输入前，从缩放后的 A 或 Aᴴ
的第 floor((2j+1)K/32) 列采样，j 取 0..15。各自覆盖连续且互不重叠的
长边区间，将 16×16 复 Gram 写入 product 的独立片段，共用 80 KiB。
全体 AIV 通过 PROBE_GRAM 后，AIV0 做树形归约，计算最大归一化内积模
和所有非零列对的归一化内积模平方均值乘 K。联合计划的采样和归约使用
FP32，临界点附近可能与主机 FP64 不同。

下表与 PACO 的 `input_plan::Choose` 保持相同的优先级，E 在 K≤5120 时为 2，
其余为 3。小列的平方范数不超过样本最大平方范数的 2⁻²⁰。

| 依次判断 | 原因 | FP16 上限 | QR 步数 |
|---|---|---:|---:|
| 小列数≥4 或峰值≥0.999 | graded-or-dependent | 0 | E |
| 峰值≤1e-5 | nearly-orthogonal | 0 | 1 |
| 得分>1.8 | concentrated | 0 | E |
| 其余 | general | K<1024 为 1，K=8192 为 4，其余为 2 | K≤3072 为 1，其余为 E |

计划报告独占 64 字节。AIV0 写完后全体端点经 PLAN_READY 同步并失效标量
缓存，按同一份报告执行。seedCap、basisSteps 为 −1 时取设备建议值，独立
手动覆盖不影响另两项的决策。reserved2 的第 24 位表示结构化后端。
每次 repeat 清空报告并重新采样，主机只在求解结束后下载报告做一致性检查。

结构化后端复用 PACO 上三角任务映射。X 为稠密复数行视图，只有 Xr Xrᵀ、
Xi Xiᵀ 两个实对称乘法只生成上三角块。AIV 在组成 QR 输入时将二者相加，
再按需转置到下三角。Xi Xrᵀ 必须完整计算。FP16 后的首次交叉投影也保留
全部四个实乘。PACO 中上三角 R₀ 的整块零区跳算不适用于此处的稠密 X。
计数 `structured_gram_steps` 单独记录实际可利用对称性的步数。
结构化后端在填充后的矩阵行、列和内积长度均为 128 的倍数时，对基变换
和最终 A·V 刷新使用 128 分块。其他形状按 64 分块计算整个乘积。

## 可选的 FP16 预处理

`--fp16-sweeps` 通过 seedCap 传递设备上限。0 跳过试算阶段。
启用后，先完成指定的 initial-sweeps，再把此时的 B 复制到与 a 同址的
FP16 试算区。按默认推荐的 initial-sweeps=0，输入就是缩放后的原始矩阵。
整个试算阶段只更新副本，不写 B 或 V。AIC 以 FP16 操作数和 FP32 累加器
构造 Gram 并应用变换，AIV 用 FP32 求复数旋转，随后把实部、虚部及负虚部
紧密打包到 scratch 平面 3 开始的连续半精度空间。Fixpipe 将结果舍入为 FP16。
Gram 的 L1 和 L0 分块宽度为 1024 和 256，Apply 的 L1 分块宽度为 512。
输入、输出与 FP32 阶段共用同一批 GM 分配。

设 X 为 B 的行视图，Y 为试算结果转回 FP32 后按范数降序排列并归一化的行。
零行保持为零。product 的前两个平面暂存未排序结果，后两个平面保存 Y。
第一次 QR 的输入是 W = X Yᴴ。物理行序所需的 Wᵀ = conj(Y) Xᵀ 的实部为
Yr Xrᵀ + Yi Xiᵀ，虚部为 Yr Xiᵀ − Yi Xrᵀ。这里两项交叉乘积必须独立计算。
第一次 QR 之后，后续选基步骤仍用 Hermitian Gram，最终始终用原始 FP32
输入刷新 A·V。排序以原始列号作为相等范数的次关键字。

FP16 阶段有独立的早停标志和扫描计数。阶段间清空配对缓存和流水版本，
FP32 最终完整检查独立判定收敛。`runs[].fp16_ms` 是 AIV0 从转换开始到
排序发布的计时，含阶段屏障。交叉投影及 QR 仅计入总 kernel 时间和选基阶段，
评估速度时应直接比较 `kernel_ms`。

## 局部传输与旋转

Gram 在一次 K 遍历内共享实虚输入，累计两个 L0C 输出。
L1 实虚 tile 各使用两槽预取，L0A/L0B 各两槽。MTE1 依次搬入
Ax、Bx、Ay、By。Ax 和 Bx 就绪后即可启动第一条 MMAD。
每个操作数在最后一次使用后释放，三次乘法的累加顺序保持不变。

Apply 原位更新 B 和 V。每次从 GM 读入最多 256 列到 L1，在 L0B
按最多 128 列分片。两个 L0C 队列槽各有 64 KiB，每槽保存同一片的实部和
虚部，各占 64×128 个 FP32 元素。尾片只有 64 列时仍使用固定的虚部偏移，
Fixpipe 只写有效列。四次实乘完成入队后才取出旧槽并写回，旧槽记录矩阵内
绝对列号，允许跨 L1 分片保留。每个矩阵的末片单独排空，B 和 V 不共享待写结果。

上述依赖由单个 AIC 上的 TQue 事件保护。可对照
[`GramFused` 和 `StoreApply`](../src/blocked_cube.hpp) 的 EnQue、DeQue、
FreeTensor 以及 [`RowProduct`](../src/cube_product.hpp) 的双槽 L0C 用法。
ApplyJob 在发布行版本前沿用本核 PIPE_ALL，保证两侧 Fixpipe 写回已完成。

AIV 的局部 64×64 Gram、旋转、临时数据和 Gather 索引全部位于 UB。
首个匹配执行完整局部轮转，后续匹配只执行跨块轮转。
最终只检查扫描使用完整局部检查，显著非正交项仍计为未收敛。

未变化缓存只认证没有产生旋转的检查。完整认证可满足跨块检查，
跨块认证不能替代完整检查。任何块的修改版本变化都令旧认证失效。
每个 BlockedSweeps 阶段重新清空缓存，包括 QR 和刷新之后。

## 相位和参与集合

| 相位 | 参与集合 | 完成与可见性要求 |
|---|---|---|
| PROBE_GRAM | 40 AIV | 所有局部复 Gram 写完后 AIV0 归约 |
| PLAN_READY | 20 AIC、40 AIV | 计划已发布，允许读计划和复用 product |
| INITIALIZED | C AIC、2C AIV | B 与 V 初始化完成，随后全体 MIX 屏障 |
| SEED_READY、SEED_UNPACKED、SEED_PROJECT | 同上 | 依次发布 FP16 副本、解包后的 FP32 行以及排序归一化的 Y |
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
序号后启动 Gram。核号为 i 的 AIC 依次处理 i、i+C、i+2C 等配对，
两个 AIV 交替接收。AIC 先发布当前 Gram，再消费同核序列中落后两对的
旋转并更新 B、V。最后两次循环只排空剩余配对。任务不足两对的核只等待
已发布的任务，空闲核仍参加扫描末的全体屏障。
Apply 完成后发布两个块的下一版本，恒等旋转与缓存跳过
也推进版本。每块每轮恰好一个 owner，依赖从前一轮指向后一轮。固定 pair
的 scratch 在 owner 完成前一轮 Apply 后才复用。扫描末尾仍使用全体屏障。

epoch 按实际 matching 数递增。短 XOR 前缀的轮数变化不会产生版本间隙。
阶段开始重置版本与 mailbox，并由全体端点执行 RESET。

## QR、前缀与停止

刷新前可执行 0..8 次初始扫描。该阶段省去末尾随后会被刷新覆盖的只检查
扫描。QR 选基默认对 B 的 Gram 做复数 Householder QR，并同时变换 B、V。
启用 FP16 预处理时，首次 QR 改用上文的交叉投影 W。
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
