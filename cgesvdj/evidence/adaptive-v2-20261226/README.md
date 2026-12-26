# adaptive-v2 同卡对照

在 Ascend 910B3 上，13 组完整薄 SVD 对照有 12 组更快，按用例等权计算的加速比几何平均值为 1.72×。另测的 7 组仅奇异值对照全部更快。两组统计都不包含下方单独测试的 4096 和 8192 阶矩阵。新计划通过 `--plan adaptive-v2` 启用，默认仍为 `adaptive`。详见[选路规则](../../README.md#adaptive-v2-选路)。

## 测量方式

- 使用同一张共享 910B3、CANN 8.2.RC1 和同一份行主序 complex64 输入。先运行基线提交 `8370ab7` 的 `adaptive`，再运行本次构建的 `adaptive-v2`，两者均使用默认容差 1e-6，未手动调整选基或扫描参数。[环境和可执行文件哈希](environment.txt)可用于核对版本。
- 表中单位为毫秒，取 ACL 事件记录的 `kernel_ms` 中位数，保留第一次运行。计时包含核内采样与分流，未计入主机打包、数据传输、弱方向补全与文件读写。加速比为基线中位数除以新版中位数。共享设备负载和样本数限制了小幅差异的解释。
- [完整输出原始记录](paired.csv)和[仅奇异值原始记录](values.csv)每组各运行 5 次，保留输入 SHA-256、所有时间样本、收敛轮数、执行路径和两版奇异值的相对差。每次运行均收敛。两张表中相对谱差最大为 1.91e-6。

## 完整输出 U、σ、Vᴴ

| 形状 | 输入 | 新版路径 | adaptive | adaptive-v2 | 加速比 |
|---|---|---|---:|---:|---:|
| 8×8 | 随机 | micro-aiv | 0.238 | 0.062 | 3.84× |
| 32×32 | 随机 | micro-aiv | 0.908 | 0.498 | 1.82× |
| 512×64 | 随机 | column | 1.870 | 1.905 | 0.98× |
| 2048×128 | 随机 | rect-qr | 11.221 | 10.433 | 1.08× |
| 8192×64 | 随机 | rect-qr | 8.521 | 5.392 | 1.58× |
| 256×4096 | 随机 | rect-qr | 74.627 | 26.447 | 2.82× |
| 192×384 | 条件数 10000 | blocked-basis | 25.514 | 11.484 | 2.22× |
| 512×513 | 随机 | blocked-basis | 104.102 | 42.568 | 2.45× |
| 512×512 | 正交 | direct-check | 4.517 | 1.210 | 3.73× |
| 512×512 | 随机 | joint | 45.324 | 41.841 | 1.08× |
| 1024×1024 | 随机 | joint | 103.931 | 94.681 | 1.10× |
| 1024×1024 | 条件数 10000 | joint | 86.357 | 70.935 | 1.22× |
| 2048×2048 | 随机 | joint | 286.491 | 243.176 | 1.18× |

512×64 保留逐列路径，两版均为 7 轮，奇异值一致。此次中位耗时增加约 1.9%。同为 512×512，正交输入跳过选基后仍做完整 FP32 检查，随机输入走联合选基。

仅求 σ 时，两版都指定 `--compute-u off --compute-vh off`。256×4096 的新版省去了长侧向量重算与精化，耗时从 75.206 降至 20.893 毫秒，约 3.60×。这组数据只比较两版各自的仅奇异值模式。

## 条件数 10000 的大方阵

每个版本对每个尺寸各运行 3 次，均输出 U、σ、Vᴴ。两个输入都被识别为 `concentrated`，未启用 FP16 预扫描，分别使用 2 步和 3 步选基。表格链接提供输入信息、逐次计时和新版最后一次输出的精度记录。

| 输入 | adaptive | adaptive-v2 | 耗时降幅 | 相对谱误差 | 重构探针误差 |
|---|---:|---:|---:|---:|---:|
| [4096×4096](input-4096.json) | [1075.372](old-4096.json) | [713.307](v2-4096.json) | 33.7% | 1.48e-6 | [5.01e-6](accuracy-4096.json) |
| [8192×8192](input-8192.json) | [7274.384](old-8192.json) | [4195.701](v2-8192.json) | 42.3% | 4.18e-6 | [1.04e-5](accuracy-8192.json) |

大方阵的参考奇异值为转换至 complex64 之前的预设谱。使用 [benchmark_compare.py](../../tests/benchmark_compare.py) 的 `accuracy` 函数和 16 个随机探针检查重构、共轭转置重构、双侧等距性与奇异三元组。8192 阶双侧等距性探针误差最大为 2.57e-5。探针只估计误差，这两组未进行完整 CPU SVD。

## 回归

[新版 24 组检查](v2.csv)中 23 组收敛，另 1 组设置零扫描预算，按预期返回 2。检查覆盖秩亏矩阵、非对齐矩形、手动参数、仅奇异值以及采样列之外存在强虚部相关的矩阵。以实际输入转为 complex128 后的 NumPy SVD 为参考，相对谱误差最大为 2.43e-6。输出双侧向量时，相对重构误差最大为 4.92e-6，双侧正交性误差的谱范数最大为 3.24e-5。另有 [13 组原 adaptive 回归](prior.json)和 [16 项单元测试](unit.log)通过。

## 复现

在两个独立目录分别按[构建说明](../../README.md#构建)编译基线和新版。进入新版 `cgesvdj` 目录，将基线可执行文件路径赋给 `BASELINE`。以下命令使用可见设备编号 0。

```bash
export OPENBLAS_NUM_THREADS=3
exe=./build/cgesvdj_main
python3 tests/check_v2.py "$exe" --device 0 --output v2.csv
python3 tests/check_adaptive.py "$exe" --device 0 --output prior.json
python3 tests/benchmark_v2.py "$BASELINE" "$exe" --device 0 --repeat 5 --output paired.csv
python3 tests/benchmark_v2.py "$BASELINE" "$exe" --device 0 --repeat 5 \
    --values-only --cases 1 4 5 7 8 10 12 --output values.csv
```

大方阵测试需要新的输入目录和足够的主机内存。不同 BLAS 版本可能影响输入的舍入，可用 `input.json` 核对文件哈希。

```bash
export OPENBLAS_NUM_THREADS=4
for n in 4096 8192
do
    python3 tests/generate_optimization_inputs.py --size "$n" --conditions 10000 \
        --kinds complex --output "inputs-$n"
    inp="inputs-$n/complex-$n-cond10000"
    "$BASELINE" 0 "$n" "$n" "$inp" "base$n" --repeat 3 --plan adaptive
    "$exe" 0 "$n" "$n" "$inp" "fast$n" --repeat 3 --plan adaptive-v2
    PYTHONPATH=tests python3 - "$n" "$inp" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
from benchmark_compare import accuracy, digest

n = int(sys.argv[1])
p, q = Path(sys.argv[2]), Path("fast" + str(n))
def matrix(path):
    return np.memmap(path, "complex64", "r", shape=(n, n))
assert digest(p / "A_batch.bin") == json.loads((p / "input.json").read_text())["input_sha256"]
result = accuracy(matrix(p / "A_batch.bin"), np.load(p / "spectrum.npy"),
                  matrix(q / "U.bin"), np.fromfile(q / "sigma.bin", "float32").astype(float),
                  matrix(q / "Vh.bin"))
(q / "accuracy.json").write_text(json.dumps(result, indent=2) + "\n")
PY
done
```
