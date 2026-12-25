# 2026-12-25 Cube follow-up

本轮针对 AIC Cube 利用率低的问题保留两项改动。

- `GramFused` 的 NZ Fmatrix 描述符在一个 pair 的所有 K tile 中保持不变，每个 pair 只设置一次。
- B 和 V 的 Apply 使用同一份驻留在 A2 的复数旋转矩阵，避免每次更新 V 时再次从 GM 复制和转换旋转矩阵。

8192×8192，条件数 10000，复数输入实部和虚部均非零，使用 reduced-output 配置。

| 样本 | kernel ms |
|---:|---:|
| 1 | 4990.113 |
| 2 | 4955.479 |
| 3 | 4975.012 |
| 中位数 | 4975.012 |

同配置的 paco-mixed-only 中位数为 1252.218 ms，复数与实数耗时比为 3.973 倍。
最近一次 AIC trace 的端点均值约为 3265.7 ms Cube、1440.5 ms pair MTE、1670.7 ms Apply 和 618.7 ms 显式等待。

512×512 条件数 10000 的 NumPy complex128 回归通过。残差为 `1.38e-6`，谱误差为 `1.66e-7`，U 正交误差为 `3.29e-5`，Vᴴ 正交误差为 `4.01e-6`。
额外的 64×64、129×65、65×129、83×41 和秩亏矩阵 blocked 回归全部通过。

当前服务器重新执行 `msprof op` 时缺少 `libdcmi.so` 和 `libascend_hal.so`，因此没有生成新的 PMU 表。本地保留的有效同配置 profiler 结果仍显示 AIC Cube 36.45%、AIC Scalar 32.17%、AIC MTE1 20.90%、AIC MTE2 13.27% 和 AIC Fixpipe 17.97%。

`metrics-8192.json` 和 `trace-8192.csv` 是本轮候选的原始输出。`msprof-final.log` 保存了当前 profiler 环境错误。
