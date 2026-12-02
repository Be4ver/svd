# BatchedGesvdj

独立的 Ascend 910B3 小矩阵 batch SVD 算子，只接受 `1 <= m,n <= 32`。输入为连续 FP32 `[batch,m,n]`，输出遵循 `B_rot = Q*A`；host 侧按原选项排序并生成 Vt、奇异值和可选 Q/Q_order。

## 执行路径

初始化阶段由 40 个 AIV 分别处理矩阵，逐矩阵缩放并补到 `d x 32`，其中 `d=8/16/32` 对应 `m=1..8/9..16/17..32`。可选 Q 在 GM 中初始化为 `d x d` 单位阵。每个 AIC 等待本核两个 AIV 的初始化 token 后开始取队列任务；8 阶任务直接进入 resident UB，16/32 阶先通过 AIC Cube 形成 Gram。

8 阶矩阵从开始就在 AIV resident 路径：每批每个 AIV 同时处理最多 16 个矩阵，先完成固定 3 个 cyclic Jacobi sweep，再按矩阵收敛状态继续到结束。16/32 阶保留多 Gram AIV/AIC 前置路径：AIC 算 Gram，AIV 在 UB 批量执行固定 4/5 个完整 sweep 并累积复合 R；AIV 在每个 pivot 使用阈值抑制不需要的旋转，并累计活跃方向供状态/收敛报告使用。AIC 对 B/Q 应用一次复合 R 后将任务交给 resident AIV。达到 4/5 轮后切到 resident 阶段，由每个矩阵独立判断收敛；`max-sweeps` 仍作为总 sweep 上限。

resident B/Q 载荷按行交错存于 UB，AIV 直接从 B 的行点积算角度，并用同一 Givens 更新 B/Q；该路径不对整个 Gram 块做 Gather，也不形成稠密 R。16/32 阶只有进入 resident 路径前的固定前置 sweep 需要 AIC Gram 和一次复合旋转回乘。B/Q 写回 GM 后，AIV 由 B 行范数得到奇异值与 Vt。

resident-tail 的 B/Q 载荷共享原有四个 Gram 工作集，最大 tail 批量为 16/16/8（与 Gram K 不同），保证保留 32B 对齐的行布局和向量 scratch。B 从 `g_` 开始，按 `[row][tail_K][32]` 布局；Q 从 `g_ + d*tail_capacity*32` 开始，按 `[row][tail_K][d]` 布局。尾批按剩余矩阵数分成一个或多个 chunk。tail 使用的点积临时区在四个工作集之后；角度数组、活动 mask、圆周置换表和 identity mask 位于既有参数区。所有偏移均为 8 个 FP32 元素的倍数，UB 分配固定为 184 KiB，保持在当前 C220 UB 预算内。

最终整理也在 AIV UB 中按矩阵进行：完整 `[d,32]` 的 B 一次读入 `g_`，行平方和写入 `params_`，向量化生成带原幅值的 B 行和归一化 Vt 行，分别放到 `r_` 与 `trans_`；三块 `[d,32]` 缓冲均落在其所属 Gram 工作集范围内。可选 Q 在 B/Vt 已生成且经 `V_MTE2` 交接后复用 `g_`，按 `[d,d]` 读入。输出时每个有效行使用 `DataCopyPad` 的单块字节长度写入紧凑 GM 行，提交连续行拷贝后才等待 `MTE3_V`；因此 1–32 列和 1–32 行均不会把 32 列 padding 写到外部输出。

## 所有权和同步

每个 AIC core 管理 `2*K` 个 queue descriptor；偶数/奇数槽分别由本核 AIV0/AIV1 消费。8 阶初始 descriptor 直接为 `TAIL_READY`，16/32 阶为 `GRAM_READY`。AIC 只在 16/32 阶写 Gram、合并回乘 B/Q，并管理 descriptor；AIV 独占 UB 求解、写复合 R、更新 resident B/Q 和输出整理。每个 descriptor 携带 ticket、矩阵号、sweep、lane、活跃方向数和状态；活跃数用于 resident 阶段的调度与最终收敛报告。

初始化 handoff 由每个 AIV 写完 B/Q 后发布本核 init token，AIC 等待两个固定 AIV endpoint。16/32 阶 Gram handoff 在 AIC 完成 FixPipe 后发布 payload 与 queue head；AIV 在消费后使用版本化 GM mailbox 发布复合 R，AIC 完成 B/Q 回乘后将矩阵送入 resident 队列。8 阶直接把任务发给 AIV resident 队列，不传 Gram/R。AIV 的 MTE3 输出完成后才发布结果描述符。队列退出由 AIC 向两个 AIV 发布 stop token，并等待对应 ACK。GM mailbox 沿用 CANN DDR cache clean/invalidate 与 `DataSyncBarrier<MemDsbT::DDR>`；UB/MTE/Cube 依赖通过本核 `HardEvent` 配对。该小算子没有跨核同步或设备级 convergence barrier。

关键缓冲区的有效范围如下；`f` 表示 FP32 元素，`L` 表示 64B GM cache line。

| 缓冲区 | 范围 / 布局 | 写入者 → 读取者 |
|---|---|---|
| `matrix` | GM `[batch,d,32]`，每矩阵 d 行；输入有效行 `0..m-1`、有效列 `0..n-1`，其余补零 | AIV 初始化或 Cube 更新 → 本核 AIC / AIV |
| `gram` | GM `[20*queueDepth,d,d]`；只在 16/32 阶 Gram 前置路径使用 | 所属 AIC Cube → 对应 lane AIV Vector |
| `rotations` | GM 与 Gram 同槽形状 `[20*queueDepth,d,d]`；只在 16/32 阶由 AIV 写入固定前置 sweep 的复合 R | 对应 lane AIV Vector → 所属 AIC Cube |
| `q` | 可选 GM `[batch,d,d]`，每矩阵初始化成 identity | AIV 初始化、16/32 阶 AIC 合并回乘、resident AIV Givens 更新 |
| `scales/status` | GM `[batch,8]` FP32 缩放值；status `[40,8]` 32-bit word | 所有者 AIV → 同一 AIV finalization / host |
| `sync` | GM `[140+20*queueDepth]` 个 L；queue descriptors 从 line 140 起，每槽一个 line | AIC 发布工作、AIV 发布结果；本核 AIC/AIV 轮询 |
| `G/R/trans/Rnext` UB | 各 `K*d*d` f，偏移依次为 `0,K*d*d,2*K*d*d,3*K*d*d` | AIV Vector；resident 时 B/Q 覆盖前两个工作集 |
| resident B/Q UB | B 起点 0，形状 `[d,tailCount,32]`；Q 起点 `d*tailCapacity*32`，形状 `[d,tailCount,d]`；`tailCapacity=16/16/8` | lane AIV 独占读写，完成后写回 GM |
| UB scratch / maps | Gram 工作集结束后依次为 `tmp/tmp2` 各 512f、`cos/sin` 各 2048f、`broadcast` 512f；16/32 阶的角度参数、mask、pivot maps 与 identity map 位于其后，32B 对齐 | lane AIV Vector / Scalar |

UB 由一个 `TBuf<VECCALC>` 固定分配 184 KiB。所有 DataCopy 行宽按 8 个 FP32 元素对齐；未对齐原始列数通过 DataCopyPad 写入 32 列的清零目标行。tail 的最大 B+Q 有效 footprint 分别为 5,120、12,288、16,384 个 FP32，位于前四个 Gram workset 内；scratch 和置换表区域不会被 tail 覆盖。AIC 不访问 AIV UB，AIV 不访问 AIC L1/L0C；两者只通过声明的 GM 槽与本核 mailbox 交接。

## 构建和测试

在 CANN 8.2.RC1、910B3 服务器执行：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
python3 -m unittest discover -s tests -p 'test_*.py'
python3 tests/npu_edge_cases.py --candidate build/batched_gesvdj_main \
  --artifacts artifacts/edge-cases --device 1
python3 tests/benchmark_batched_gesvdj.py \
  --source-csv artifacts/fixed-prelude-20261202/result_source.csv \
  --exe build/batched_gesvdj_main --artifacts artifacts/result-csv --device 1
python3 tests/validate_result_csv_cases.py \
  --source-csv artifacts/fixed-prelude-20261202/result_source.csv \
  --timing-csv artifacts/result-csv/comparison_raw.csv \
  --exe build/batched_gesvdj_main --artifacts artifacts/result-csv/fp64 --device 1
```

比较脚本覆盖 1–8、9–16、17–32 三个区间各一组方阵和长方形 batch，并对每个矩阵使用 NumPy FP64 SVD 验证奇异值、B 行正交性、Vt 正交性，以及可选 Q 的正交性、`Q*A=B_rot` 和重建误差。输入由固定 seed 生成；同一 case 的 baseline/candidate 共用输入。batch=4096 与 GPU 的逐 case 对比和独立 FP64 误差见 [artifacts/fixed-prelude-20261202/report.md](artifacts/fixed-prelude-20261202/report.md)；原始 timings、manifest 与 FP64 指标也在同目录。

附加 NPU 验证用 batch=321 的 32x32 混合对角/随机、零矩阵和秩亏矩阵覆盖同一 AIV 批次内矩阵收敛时间不同的情形，含 Q 时独立 FP64 检查通过。19x31 batch=321 的 `--no-sort --compute-q` 验证也通过，确认 host 排序选项保留；最终数据见 [edge-results.json](artifacts/fixed-prelude-20261202/edge-results.json)。
