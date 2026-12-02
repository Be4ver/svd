# Block64 Gram 融合与 blocksize trade-off 实测

本轮使用独立候选 `paco-blocked-jacobi-svd-gram-fused64`，没有覆盖原最快
二进制 `7b7f80a4…`、上轮修正版 `c45d7510…` 或 block16/32 融合版
`b401d5de…`。生产候选 `build-fused64/jacobi_svd_main` 的 SHA256 为
`691b5ecbd3b31dedc5a9662b14bff32a34598ca071588c638c2f5e88a0c85b38`。

## 自动 blocksize

原工程默认 block16，只有显式 `--block` 才会选择其它大小；没有自动 shape
选择。新默认取 QR 前的原输入行数 M：

| M | 默认 block |
|---:|---:|
| M < 1024 | 16 |
| 1024 <= M < 4096 | 32 |
| M >= 4096 | 64 |

选择器和真实 CLI 边界测试覆盖 M=1023、1024、4095、4096、8192；显式
block64 覆盖小 M 的用例也通过。选择器先于 QR 预处理，当前不考虑 N 和
batch；这使矩形降维场景仍可能需要进一步按有效 Jacobi 维度调优。

## Block64 融合方式

在现有 CrossActive 之后，复用 resident Gram、原 FP32 阈值和 |cross|，执行
相同的稀疏准确复核；更新后的 Gram 在 R 初始化前重新筛选一次，随后只构造
和求解一次 R。修正仍写回 GM，准确点积仍使用相同 1024 元素 Dekker/TwoSum。
候选条件、≤8 元素上限、owner、旋转顺序及 AIC/AIV 的版本和 ack 流程没有
变化。block64 的 padded N<1024 eligibility 仍关闭；该短行输出和未修复
fixture 逐位相同。

临时 UB 复用见 `block64-fusion-contract.md`：阈值和 |cross| 暂存在 R 的前
8192 个 float，残差在已有 tmp，准确点积复用 R/tmp 区。G 与旋转索引和 mask
不重叠，UB 容量没有增加。复核完成以现有 S_V 事件排序，再从最新 GM Gram
读取，AIC 仅在原有 `ReleaseOutputs` 后发起 Apply。

## 环境和计时

Ascend 910B3、20 AIC/40 AIV、logical device1/physical device7、CANN 8.2.RC1，
batch=1、QR off、gram-partials、tol=2^-23、每 pair 每 sweep 访问一次。
编译均为 Release `-O3 -DNDEBUG`。block64 新旧版归一化后的 host、预处理、
预编译、AIC、AIV、链接选项一致（去掉显式融合宏）；block32/64 的选项也
逐阶段核对一致。性能是完整 SVD 单 ACL kernel event，profiler 关闭；固定
8192² 输入左上角连续 FP32 子矩阵。ABBA 两组，每个 block/尺寸/Q/版本各
4 样本，输入 SHA256 见表。

## Block64 新版对原 block64 修复基线

旧版为上轮修正版 block64 的后置复核路径。单位 ms，median（min–max），
下降率按 `1 - 新/旧`。新旧版 B、sigma、Vt、Q 均逐位相同，重复结果和
sweep 数一致。

| M | Q | 输入 SHA 前缀 | 旧 block64 | 融合 block64 | 下降 | sweeps |
|---:|:---:|---|---:|---:|---:|:---:|
| 4096 | off | `61fc4f4a` | 518.509 (518.246–518.686) | 465.588 (465.315–465.712) | 10.21% | 19→19 |
| 4096 | on | `61fc4f4a` | 526.289 (525.583–526.524) | 472.450 (472.391–472.935) | 10.23% | 19→19 |
| 8192 | off | `467932a9` | 2064.437 (2063.618–2064.925) | 1875.546 (1873.708–1879.586) | 9.15% | 20→20 |
| 8192 | on | `467932a9` | 2739.020 (2733.692–2742.986) | 2588.402 (2579.756–2592.229) | 5.50% | 20→20 |

## block32/64 同输入 trade-off

以下都是已启用 Gram 修复的版本，以同一次 ABBA 比较。blocksize 会改变
Jacobi 顺序，因而不要求不同 block 的 B/Vt 逐位相等；每种配置的 FP64
参考奇异值和矩阵作用残差均单独通过，重复运行稳定。

| M | Q | block32 ms (min–max) | block64 ms (min–max) | block64 相对 block32 | sweeps 32/64 | 参数 AIV 上界 32/64 |
|---:|:---:|---:|---:|---:|:---:|:---:|
| 4096 | off | 395.202 (394.688–395.630) | 465.402 (464.997–466.114) | 慢 17.76% | 19/19 | 40/32 |
| 4096 | on | 456.999 (456.831–457.642) | 471.731 (470.306–473.641) | 慢 3.22% | 19/19 | 40/32 |
| 8192 | off | 2402.579 (2400.295–2404.200) | 1874.415 (1872.509–1877.244) | 快 21.98% | 22/20 | 40/40 |
| 8192 | on | 3548.560 (3538.951–3554.943) | 2589.775 (2583.381–2590.724) | 快 27.02% | 22/20 | 40/40 |

因此 M=4096 由32切到64虽符合当前配置，却降低总吞吐；4096² 每 sweep
block64 只有32个独立参数 pair，40 AIV 中最多32个有任务，block32有64个
pair 可供40个 AIV 分担。到8192²，block64 每 sweep 有64个 pair，40个 AIV
全有任务，较少的pair/重旋转成本和少两次 sweep 抵过较大的tile成本。该
结果支持大 M 用64，但说明仅按 M 在4096处切换不是所有形状的性能最优值。

## AIV 诊断

诊断二进制单独构建，不用于 kernel event 计时。筛选调用和准确点积数在
旧/新 block64 间逐 AIV 完全相同；融合只减少重复 R 求解及筛选后的重搬运。

| M | screen calls | accurate dots | solver calls 旧→新 | refinement ticks 旧→新 | dot ticks 旧→新 | solver ticks 旧→新 |
|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 34445 | 23881 | 48739→38304 | 59,163,540→51,014,672 | 9,132,913→9,025,567 | 491,419,379→428,812,781 |
| 8192 | 142179 | 86284 | 205526→162560 | 274,868,706→240,849,809 | 70,213,322→69,711,783 | 1,972,785,313→1,716,842,694 |

融合后的求解调用恰好等于每 sweep 的全部无序块对数：4096 为 38304，8192
为 162560。准确点积次数没有减少，点积 tick 的少量差异是测量波动，算术未改。
4096 有32/40个 AIV 实际处理筛选，8192 有40/40个；逐 AIV screen/dot 数不变。
GetSystemCycle 跨 AIV 重叠，不求和当设备延迟；没有单独采 AIC wait 时间线。

## 数值和稳定性

两种 block64 版本对同输入的 B、sigma、Vt、Q 和 sweep 数逐位一致；Q 开关
不改变 B/sigma/Vt。32 项 blocksize trade-off ABBA 全部重复稳定。精度用 FP64
参考奇异值和固定探针的 Gram、正交、特征对和重构作用检查：

| M/block64 | sigma relative max | Gram action | Q orth action | reconstruction action |
|---:|---:|---:|---:|---:|
| 4096 | 1.613e-6 | 4.929e-6 | 5.688e-6 | 5.446e-6 |
| 8192 | 2.627e-6 | 6.720e-6 | 7.346e-6 | 7.187e-6 |

小矩阵 fixture 覆盖 false/true active、末位置配对、7169 列尾部和 padded N=512
短行 eligibility。自动 M 选择在真实 CLI 上覆盖所有切换边界和显式 override。
这些检查没有计算返回矩阵全部行对的 FP64 Gram，因此不声称严格 FP64 后验
停止条件已满足；设备原 FP32 停止语义也未改变。

## 工具和记录

- `tests/block_selection_test.cpp` 与 `tests/check_auto_block_selection.py`
- `tests/check_native_baseline_fixture.py`、`tests/check_block64_short_exclusion.py`
- `tests/benchmark_block64_fusion.py`、`tests/compare_blocksize_tradeoff.py`
- `tests/profile_block64_fusion.py`
- `artifacts/block64-fusion-20261129/` 和 `logs/block64-*.log`

大矩阵原始输出保留在服务器；本地证据包含小型记录、输入哈希和大文件
SHA256 清单。原始基线和 `paco-blocked-jacobi-svd-gram-fused` block16/32
工程继续独立保留。
