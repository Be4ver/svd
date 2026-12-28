# 复数单边 Jacobi SVD

[自动调度表](../README.md)列出各个入口的选择条件。[MIX 协议](BLOCKED_OPTIMIZATION.md)说明跨核同步和缓存失效。四个算子的公共构建和验证命令见[仓库首页](../../README.md)。

## 数学约定

薄分解为 A = U diag(sigma) Vᴴ，K=min(M,N)。输入为 complex64。内部将长边记为 H，短边记为 K。

M≥N 时工作输入 X=A。M<N 时工作输入 X=Aᴴ。内部维护 B=X V，起始 V=I。宽矩阵返回 U=V_internal 和 Vᴴ=U_internalᴴ，因此两次共轭不能省略。

每对列 x、y 的 Gram 元素为 alpha=xᴴx、beta=yᴴy、gamma=xᴴy。令 rho=abs(gamma)，delta=beta-alpha。使用稳定的小根

`t = sign(delta) * 2*rho / (abs(delta) + sqrt(delta² + 4*rho²))`

delta=0 时取正号。c=1/sqrt(1+t²)，s=c*t*gamma/rho。实现中直接求复切线 sign(d)·gamma/(|d|+sqrt(d²+|gamma|²))，其中 d=delta/2。这样无需先构造单位相位。逐列计算以四个余弦乘积和八次 Axpy 更新实虚部，分块路径使用 MulAddDst。对 B 和仍需要的 V 同时右乘

`J = [[c, s], [-conj(s), c]]`

即 x'=c*x-conj(s)*y，y'=s*x+c*y。实虚部显式展开。gamma 的虚部为 sum(x_real*y_imag-x_imag*y_real)。CPU 测试验证纯虚 gamma、负相位和等范数情形。

轮转赛调度将奇数 K 补一个虚拟列。每轮中每个真实列最多出现一次，一次完整扫描覆盖所有 K(K−1)/2 个列对。虚拟列不访问内存，空闲 AIV 仍执行相同屏障序列。

## 复数数据布局

主机只做输入布局转换，实虚分量的有限性和峰值均由 AIV 检查。[MIX 的输入阶段](../src/device_input.hpp)按最大分量的二进制指数缩放，并按列归约能量。设备返回整数指数，主机用双精度恢复奇异值尺度。实部、虚部分别为 HP×KP 列主序 FP32 平面，逻辑范围外写零。HP、KP 由 [Physical](../src/block_policy.hpp) 决定，至少为 64 的倍数。设备的投影、采样和 Jacobi 共用这两个平面。AArch64 上的 [Pack 与 Unpack](../src/host_layout.hpp) 将实虚拆分及符号操作并入 NEON 读写，非整块尾部单独处理。

对 X=Xr+iXi、V=Vr+iVi，刷新 B=XV 时仅需四个实乘平面。两个实部积做差，两个交叉积求和。[Cube 乘法](../src/cube_product.hpp)在 L0B 完成布局转换，避免在主机或 GM 再做全矩阵转置。结构化 Gram 中利用实部对称、虚部反对称恢复另一半。

[微型路径](../src/micro/kernel.cpp)读取未缩放的单个复数面板。[共享准备函数](../../svd_device_input.hpp)检查并缩放数据，按需填入单位变换。K=1 时只归约一次范数。其余情形根据 [Narrow 和 UseRing](../../small_complex.hpp) 选择顺序配对或环形并行配对。对 H≤32 且 K=5 单独选顺序配对，以减少宽度不足时的排列开销。与批量版共用主机排序和退化方向处理。

## 采样与秩一判断

[采样器](../src/adaptive_plan.hpp)查看 16 个固定位置，决定是否做低精度预处理或 QR 选基。样本近正交时，设备仍遍历所有物理块对。样本看似共线时，还需要[全列验证](../src/rank_one.hpp)。取参考列 x、其中模最大的主元 p，以及该行 yᵀ。每个 AIV 对自己负责的列逐项检查 `p X = x yᵀ` 的实部和虚部。要求缩放后 `|p| ≥ 2⁻¹²` 且 FP32 乘积之差全为零。所有 AIV 一致同意后才写快速路径结果。这个浮点检查不能证明精确算术下的代数秩。

确认后取 `u=x/‖x‖`、`v=conj(y)·p/(|p|‖y‖)`，非零奇异值为 `‖x‖‖y‖/|p|`，最后恢复输入尺度。两侧首列显式保留相位，其余列用 Hermitian Householder 反射构造。任一列不满足时转入完整 FP32 检查。`verify.py --suite collinear` 特意含有只有采样列共线的矩阵。

## 向量与退化输入

按非负列范数降序同步排列两侧向量，并裁去补齐区域。需要长边因子时，`sigma_max × weak_relative` 以下的列可能缺乏稳定方向。短尾用两遍复数修正 Gram–Schmidt，每次投影都保存完整的前一列，待两个分量的更新完成后再复用缓冲。允许 QR 的路径按 [QrCompletionCount](../src/contract.hpp) 选择正交补算法。将强列前 KP 行组成 X₁，利用 QR 求 Q₁ 的补空间 Q₂ 后向下补零，由 `Q₂ᴴ X₁=0` 可知补出的列与完整强列正交。只覆盖弱列，保留强列相位及已有奇异值。全零矩阵的弱方向直接取单位向量。

## 实现来源

本地基线为提交 `e3761dc4d7ab77c9e2f860b07133d0c1bd8d7756` 下的 `paco-mixed-only`。复用其直接 FP32 Cube row product 和 MIX 全体屏障结构，保持 AIC/AIV 分开的编译路径。复数实虚分离与四实乘结构参考下列原始文件。

| 路径 | SHA-256 |
|---|---|
| project/cgeqrf/qr_custom.cpp | aed7e072be0cb613be9443824f00531c17be5c9f3bbbb4565fb9cc565e9e2871 |
| project/cgeqrf/gemm.hpp | 47b894836f192f5d0325b7c790377af035486a91b726764adca8e82966368503 |
| project/test/cpotrf/cpotrf/cpotrf.hpp | d44a3b32ef305bf807d830b37ff7ae8e031a2bb9f29c939e0d812c7f91117431 |
| project/test/cpotrf/cpotrf/gemm.hpp | 7fad20883f15e913bb090da7d0444f291807edbae8b495fb07f37962784af5ea |
| project/test/cpotrf/cpotrf/cpotrf_kernel.cpp | 48709a2809b56b4b2634a42aa4f22a354ca4960ae7cfd94d059f1069f59786a9 |

上述实现作为接口与复数运算参考。此工程独立构建，无 QR/Cholesky 运行时依赖。分块路径内置从 cgeqrf 适配的复数 QR 源文件。通用大矩阵路径使用设备端采样、FP16 预处理和 FP32 选基，详见[分块协议](BLOCKED_OPTIMIZATION.md)。
