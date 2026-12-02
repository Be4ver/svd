# Block64 Gram 融合与按 M 自动选块

本目录是独立候选，未改动原最快版、上轮修正版或 block16/32 融合版。
针对 block64，准确 Gram 复核现在复用 CrossActive 已加载的 Gram、阈值和
交叉项，在 R 初始化前完成，之后只求解一次 R。block64 的 padded N 小于
1024 时继续旧路径。精确点积、候选条件、旋转顺序、owner、Version、
GramAck、ApplyAck、QVersion 和 R 槽协议均保持不变。

默认选择依据 QR 前的输入行数 M：`M < 1024` 选16，`1024 <= M < 4096`
选32，`M >= 4096` 选64。显式 `--block 16|32|64` 覆盖默认值；`--block auto`
显式请求该策略。当前策略不读取 N 或 batch。

构建：

```bash
. /usr/local/Ascend/ascend-toolkit/set_env.sh
cmake -S . -B build-fused64 -DCMAKE_BUILD_TYPE=Release
cmake --build build-fused64 -j8
```

`scripts/run_block64_fixtures.sh` 验证临界 Gram、尾列、短行与末位置配对；
`scripts/run_block64_abba.sh` 验证 auto 选择并比较 block64 新旧路径；
`scripts/run_blocksize_tradeoff.sh` 用相同输入比较 block32 和 block64。
完整日志、输入摘要、小型输出和大文件哈希在
`artifacts/block64-fusion-20261129/`。

实测发现 M=4096 时 block32 更快，M=8192 时 block64 更快。因此当前 M
阈值按请求实现，4096 处的性能代价也记录在
[block64 实测报告](docs/block64-fusion-20261130.md)，供后续调整阈值。
接口、UB 生命周期和同步条件见
[融合契约](docs/block64-fusion-contract.md)。

本地工程：`C:/Users/dell/Desktop/svd/paco-blocked-jacobi-svd-gram-fused64`。
服务器工程：`/home/zhushengrui/project/paco-blocked-jacobi-svd-gram-fused64`。
