# 复现测试和性能分析

本页记录原始实验流程。当前开发版的排序、长宽比、小方阵、模拟器和实机对照见[实验报告](ASPECT_REPORT.md)。复现已发布版本的块对分配开关、逐核计数和 `msprof op` 实测，请使用[负载均衡报告](BALANCE.md)中的命令。复跑原策略时可显式指定 `--pair-schedule static`。

[实机验证摘要](DEVICE_VALIDATION.md)列出构建选项、输入校验和 CPU 参考误差。`msprof op` 的回放需先通过 [profile_aspect.py](../tests/profile_aspect.py) 的一致性检查。单次正确并不保证多次回放保留原位 QR 的输入。回放前后收敛轮数或因子校验和变化时，排除该次数据。批量核的计数器和时间线单独使用 [profile_batches.py](../tests/profile_batches.py) 采集。

## 同机对照与输出开关

使用 [独立路径输出测试](../tests/check_standalone_outputs.py) 检查 FP32 和 FP16 在矩形、方形、开关 QR 时的 U、Vᵀ 组合。它预置旧文件，检查禁用项被清理，并根据 Q_order 提取左向量。指定 `--simulator` 时只接受链接 CAModel 的探针，不报告设备时间。设备复测采用逻辑设备 1。

同一归一化路径要求共有输出逐字节一致。默认 FP16 会利用累积 Q 的行长同时修正 Q 和旋转后的矩阵，宽矩阵执行 QR 并单独请求 Vᵀ 时也需要 Q。仅请求 σ 时不累积 Q，无法应用这项修正。测试据实际的 `fp16_block_scaled` 和 `jacobi_accumulates_q` 区分路径，要求迭代轮数一致。对于脚本生成的 κ=100 测试，跨路径逐项 σ 相对差限制为 1%，两条路径均额外按 FP64 参考独立验算。

[同机基线](../tests/benchmark_same_npu.py)只接受 batch=1 的原始 matrixsize 输入，逐一检查旧版输入哈希。各分支都请求薄 U、σ、Vᵀ 或仅 σ，禁用 B_rot。独立 FP32 的 Q 为 m×m，故只在方阵比较独立 Jacobi 的开关 QR。高矩阵用省略种子的 FP32 迭代、普通 mixed 与 aspect 比较。相同容差、相同输入、相同输出、交替运行，留存一次预热和十次热事件。未收敛时保留轮次并留空比较。另列相对单值、符号对齐向量和重构误差。通过本地筛选条件也不足以证明两套算法达到逐位相同的精度。

```bash
python3 tests/check_standalone_outputs.py --binary build-aspect/jacobi_svd_main \
  --generator ../gen_matrix_batch.py --out "$work/standalone"
python3 tests/benchmark_same_npu.py --worker "$work/worker/worker" --csv "$csv" \
  --previous evidence/balance/full/trials.jsonl.gz --generator ../gen_matrix_batch.py \
  --out "$work/same-device" --case-ids 0 3 8 11 56 59 312 315
```

## 环境与编译

在新工程根目录执行 [README 的编译步骤](../README.md)。测试机上，物理设备 7 为逻辑设备 1，以下命令按此映射设置。原始软件版本、实际装载的库位置、构建选项和二进制哈希在 [environment.txt](../evidence/environment.txt)。测试依赖 Python 3.9 或更高版本、NumPy、SciPy。所有设备作业串行执行，CPU 的 FP64 验证可以与下一次计算重叠。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/dcmi:$LD_LIBRARY_PATH
export OPENBLAS_NUM_THREADS=12 OMP_NUM_THREADS=12
work=$(mktemp -d /dev/shm/jacobi-compare.XXXXXX)
export TMPDIR="$work/tmp"
mkdir -p "$TMPDIR"

# 按实际的三个独立工程路径调整这两个变量
old=../paco-mixed-vlow
qns=../paco-mixed-q-ns
cmake -S "$old" -B "$work/base" -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/base" --target jacobi_svd_main -j8
cmake -S "$qns" -B "$work/qns" -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/qns" --target jacobi_svd_main -j8
cmake -S . -B build-diag -DCMAKE_BUILD_TYPE=Release \
  -DSVD_PROFILE_STAGE3=ON -DSVD_BUILD_HOST_TESTS=ON
cmake --build build-diag -j8
ctest --test-dir build-diag --output-on-failure
```

本页以下路径指向历史构建。已发布均衡版本的正式和诊断程序位于 `/home/zhushengrui/project/svd-balance-910b3.VwsQe8/bin/`。可直接将下文的 `build/jacobi_svd_main`、`build-diag/jacobi_svd_main`、`build/refresh_probe` 替换为 `/home/zhushengrui/project/svd-fast.Nxfp0w/bin/` 下的 `jacobi_svd_main`、`jacobi_svd_main_diag` 和 `refresh_probe`。基准程序的输入输出会占用较多空间，8192 阶单个 FP32 方阵为 256 MiB。请使用有足够容量的工作目录，避免多个基准任务并发占用同一张卡。

### 功能和边界

```bash
python3 scripts/check_npu7_idle.py && build/refresh_probe
python3 tests/check_fast_device.py --binary build/jacobi_svd_main \
  --repeat 3 --out "$work/device"
python3 tests/check_batch.py --binary build/jacobi_svd_main --out "$work/batch"
python3 tests/run_vlow_smoke.py --binary build/jacobi_svd_main --output "$work/legacy"
```

[设备用例](../tests/check_fast_device.py) 检查非对齐尺寸、奇数个作业、空闲端点、不同块宽、非 2 次幂行块、对角和零输入、不同量级、高矩阵与宽矩阵、U 输出开关、多轮与达到上限的返回码。只在适用的模式下测试宽矩阵和批量。独立 [批量测试](../tests/check_batch.py) 在一个批次使用四种不同谱与量级，并校验各自 Q 的行号。不要使用 `python -O`，验证依赖断言。

## 配对基准

[benchmark_fast.py](../tests/benchmark_fast.py) 默认删除本次输出目录中的大因子文件，保留 `metrics.json`、`accuracy.json`、`record.json` 和日志。需要逐元素复查可加 `--keep-factors`。脚本从 `--input-root/<case>/input` 读取已存的矩阵和 FP64 参考值。缺少时在 `--generated` 下确定性生成，建议对同一组比较使用同一目录。已完成的单项只有在输入、命令、脚本、校验器和二进制身份都一致时才会跳过。不要在不同程序之间复用同一结果目录。

```bash
bench() {
  dest=$1
  shift
  python3 -u tests/benchmark_fast.py --binary build/jacobi_svd_main \
    --base "$work/base/jacobi_svd_main" --qns "$work/qns/jacobi_svd_main" \
    --input-root "$work/input" --generated "$work/input" --out "$work/$dest" \
    --repeat 4 --sweeps 100 "$@"
}
main_cases=(kappa1e4_1024 kappa1e6_1024 kappa1e8_1024 clustered_1024
            kappa1e4_4096 kappa1e6_4096 kappa1e8_4096 clustered_4096
            kappa1e4_8192 kappa1e6_8192 kappa1e8_8192 clustered_8192)
bench baseline --cases "${main_cases[@]}" --modes original original16 qns_single qns vlow16 vlow
bench target --cases "${main_cases[@]}" --modes fp32 fp16 fp32_iter mixed_fast mixed
fixed_cases=(kappa1e4_1024 kappa1e8_1024 kappa1e4_4096 kappa1e8_4096
             kappa1e4_8192 kappa1e8_8192)
bench fixed --cases "${fixed_cases[@]}" --modes original16_fixed \
  original_fixed fp16_fixed plain16_fixed fp32_fixed
bench seed --cases kappa1e4_1024 kappa1e8_1024 kappa1e4_4096 kappa1e8_4096 --modes seedless
general_cases=(haar1e4_1024 haar1e6_1024 haar1e8_1024
               haar1e4_2048 haar1e6_2048 haar1e8_2048
               haar1e4_4096 haar1e8_4096 gaussian_1024 dct_k100_1024
               gaussian_4096 dct_k100_4096)
bench general --cases "${general_cases[@]}" --modes original original16 fp32 fp16 mixed mixed_fast
python3 tests/summarize_fast.py --out "$work/report" "$work"/{baseline,target,fixed,seed,general}
python3 tests/plot_fast.py "$work/report" --out "$work/report/overview.svg"
python3 tests/audit_references.py --manifest "$work/report/manifest.json" \
  --input-root "$work/input" --generated "$work/input" --out "$work/reference_audit.json"
```

| 名称 | 配置 |
|---|---|
| `original`、`original16` | V_low 原工程中的独立 FP32、FP16。FP32 显式启用 `--preserve-small-vt` |
| `qns_single`、`qns` | 原 Q/NS 工程单 QR、双 QR，均为 3 次 NS |
| `vlow16`、`vlow` | 原 V_low 工程的 FP16 或 FP32 首次 QR |
| `fp32`、`fp16` | 优化后的独立路径 |
| `mixed`、`mixed_fast` | 新混合算法，分别开启和关闭分片重投影 |
| `fp32_iter`、`seedless` | 全 FP32 迭代预处理，分别包含和省去种子 |
| `*_fixed` | 8 轮固定工作量，`plain16_fixed` 显式关闭块缩放 |

主对照 FP32 最终阈值为 2.5ε₃₂，独立 FP16 为 10⁻³。每个模式均输出 U。比较脚本拒绝输入或参考值不一致、相同模式重复或同一组中混用不同二进制，未通过的分解不计算加速比。`fixed` 仅用于固定轮数下的耗时比较。原始混合驱动若在第一遍到达上限即退出，只保留这次执行并将热态时间留空。自动保存的历史命令可能引用临时目录，复现时应替换为本机路径。

以下实验检查更严格的 FP32 阈值、独立进程耗时、非 2 次幂方阵和高矩阵。独立进程测试按 ABBA 顺序重复两次。高矩阵和非 2 次幂方阵的原 FP32 对照显式启用 QR。任一新算法未达标时基准脚本返回非零，已完成的记录仍会保留。在 `set -e` 环境下按组运行，并检查记录后再汇总。

```bash
bench strict --cases kappa1e4_1024 kappa1e8_1024 kappa1e4_4096 kappa1e8_4096 \
  --modes original fp32 mixed --tol 1.1920928955078125e-7
python3 tests/summarize_fast.py --out "$work/strict-report" "$work/strict"
python3 tests/time_process.py --binary build/jacobi_svd_main \
  --base "$work/base/jacobi_svd_main" --input-root "$work/input" \
  --generated "$work/input" --out "$work/cli-time"
python3 tests/benchmark_shapes.py --binary build/jacobi_svd_main \
  --base "$work/base/jacobi_svd_main" --generated "$work/shapes-input" --out "$work/shapes"
```

### 严格阈值与未变块对检查

以下两项独立进行。第一项编译扩大稀疏 Gram 复核范围的版本，在旧版 FP32 阈值下复测 `main_cases` 全部 12 个输入，并保留旧 FP32 对照。已有的 `bin/jacobi_svd_main_strict` 也可直接使用。第二项取 `fixed_cases` 的六个输入，用正式构建显式切换未变块对的跳过逻辑，交替改变运行顺序，比较五份因子的 SHA-256。脚本每次需要一个新输出目录。

```bash
cmake -S . -B build-strict -DCMAKE_BUILD_TYPE=Release \
  -DSVD_EXTENDED_GRAM_REFINEMENT=ON -DSVD_BUILD_HOST_TESTS=ON
cmake --build build-strict -j8
ctest --test-dir build-strict --output-on-failure
python3 tests/benchmark_fast.py --binary build-strict/jacobi_svd_main \
  --input-root "$work/input" --generated "$work/input" --out "$work/extended" \
  --base "$work/base/jacobi_svd_main" --cases "${main_cases[@]}" \
  --modes mixed fp32 original --repeat 4 --sweeps 100 \
  --tol 1.1920928955078125e-7
python3 tests/summarize_fast.py --out "$work/extended-report" "$work/extended"
python3 tests/benchmark_skip.py --binary build/jacobi_svd_main \
  --input-root "$work/input" --generated "$work/input" --out "$work/skip"
```

参照[严格阈值结果](../evidence/extended/summary.csv)和[跳过开关对照](../evidence/skip_checks.json)。第一组中与前文严格阈值对照相同的四条原 FP32 记录直接复用，在两个目录中内容完全一致。第二组沿用正式主表的 2.5ε₃₂。

若要复核 8192 阶聚簇谱的额外试验，可分别使用较小的块宽和更高的复核数量上限。前者使用相同的严格构建。后者在独立临时源码副本中仅将候选数量上限改为 128，保留 16 倍的复核范围。两项各自求解一次完整测试组，均指定 1ε 判停。

```bash
python3 tests/benchmark_final_block.py --final-block 32 \
  --binary build-strict/jacobi_svd_main --input-root "$work/input" \
  --generated "$work/input" --out "$work/narrow" --repeat 4 --sweeps 100 \
  --tol 1.1920928955078125e-7 --cases clustered_8192 --modes mixed fp32
trial=$(mktemp -d "$work/wide.XXXXXX")
cp -R CMakeLists.txt src "$trial/"
sed -i 's/kGramCandidateLimit = 32;/kGramCandidateLimit = 128;/' \
  "$trial/src/gram_refinement_options.hpp"
cmake -S "$trial" -B "$trial/build" -DCMAKE_BUILD_TYPE=Release \
  -DSVD_EXTENDED_GRAM_REFINEMENT=ON
cmake --build "$trial/build" -j4
python3 tests/benchmark_fast.py --binary "$trial/build/jacobi_svd_main" \
  --input-root "$work/input" --generated "$work/input" --out "$work/wide" \
  --repeat 4 --sweeps 100 --tol 1.1920928955078125e-7 \
  --cases clustered_8192 --modes mixed fp32
```

最后只在扩展复核构建上把混合版轮数上限增加至 200，保留默认块宽和 32 个候选的上限。上述两个额外试验及本试验均未收敛，运行脚本时会返回非零。以下命令单独运行，结果见[轮数实验](../evidence/extended/cap200/summary.csv)。

```bash
python3 tests/benchmark_fast.py --binary build-strict/jacobi_svd_main \
  --input-root "$work/input" --generated "$work/input" --out "$work/cap200" \
  --repeat 4 --sweeps 200 --tol 1.1920928955078125e-7 \
  --cases clustered_8192 --modes mixed
```

### 固定块宽和全浮点矩阵乘法

[独立 FP16 的块宽对照](../evidence/block32/summary.csv)在默认启用块缩放的前提下改用 32。可更改 `--block` 并使用另一个新的输出目录。全浮点矩阵乘法版和默认版使用不同的构建目录，主机参数和投影核共享同一份数位定义。

```bash
python3 tests/benchmark_blocks.py --binary build/jacobi_svd_main --block 32 \
  --input-root "$work/input" --generated "$work/input" --out "$work/block32"
cmake -S . -B build-float -DCMAKE_BUILD_TYPE=Release -DSVD_FLOAT_PROJECTION=ON \
  -DSVD_BUILD_PROJECTION_PROBE=ON -DSVD_BUILD_HOST_TESTS=ON
cmake --build build-float -j8
ctest --test-dir build-float --output-on-failure
python3 scripts/check_npu7_idle.py && build-float/refresh_probe
python3 tests/check_fast_device.py --binary build-float/jacobi_svd_main \
  --out "$work/float-reg" --projection-digits 10 --repeat 3 --cases \
  tall_mixed tall_larger tiny_mixed mixed_one mixed_eight_qr zero zero_no_u \
  square_no_u thin_no_u extreme_small extreme_large seeded_block fast_no_refresh \
  refresh_after_2 cap_mixed
python3 tests/benchmark_fast.py --binary build-float/jacobi_svd_main \
  --input-root "$work/input" --generated "$work/input" --out "$work/float" \
  --cases "${main_cases[@]}" --modes mixed --repeat 4 --sweeps 100
python3 tests/summarize_fast.py --out "$work/float-report" "$work/float"
python3 tests/compare_paths.py "$work/report" "$work/float-report" \
  --out "$work/comparisons.csv"
```

可用 `bin/jacobi_svd_main_float` 和 `bin/refresh_probe_float` 代替上述编译产物。以下[独立诊断](../tests/mm_diagnostic.cpp)只检查不同输入类型和 K 长度下的 `aclnnMm` 结果，帮助复查早期原型的舍入问题。

```bash
g++ -std=c++17 -O2 -Isrc -I"$ASCEND_HOME_PATH/include" tests/mm_diagnostic.cpp \
  -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lnnopbase -lopapi -o "$work/mm_diagnostic"
python3 scripts/check_npu7_idle.py && "$work/mm_diagnostic" > "$work/mm_diagnostic.csv"
```

## msprof op 与内部计数

[采集脚本](../tests/profile_fast.py) 分开调用正式与诊断构建。`--collect op` 直接运行 `msprof op`，`--collect internal` 读取独立构建中的每个端点计数。`--collect both` 按顺序完成两步。正式耗时来自未插桩、未挂 profiler 的基准。以下是一条独立采集命令。

```bash
python3 scripts/check_npu7_idle.py && \
msprof op --replay-mode=application --aic-metrics=PipeUtilization \
  --warm-up=0 --launch-count=7 --kernel-name=blocked_jacobi_fused \
  --output="$work/op-demo" build/jacobi_svd_main 1 4096 4096 1 40 100 \
  --compute-u --precision mixed --projection-steps 4 --tol 2.98023223876953125e-7 \
  --input-dir "$work/input/kappa1e4_4096/input" --output-dir "$work/op-demo-factors"
```

原始 V_low 的主机解析器禁止独立 FP16 使用阶段计数。[辅助脚本](../scripts/build_baseline_diag.sh) 在新的临时副本中仅移除此项主机检查，用原设备代码编译诊断程序。原工程和正式计时二进制不变。

```bash
bash scripts/build_baseline_diag.sh "$old" "$work/base-diag"
profile() {
  n=$1
  spec=$2
  shift 2
  python3 tests/profile_fast.py --size "$n" --binary build/jacobi_svd_main \
    --diag-binary build-diag/jacobi_svd_main --base "$work/base/jacobi_svd_main" \
    --diag-base "$work/base-diag/build/jacobi_svd_main" \
    --input-dir "$work/input/$spec/input" --out "$work/profile-$n" \
    --modes "$@" --collect both
  python3 tests/export_profiles.py "$work/profile-$n" --out "$work/report-$n"
}
profile 4096 kappa1e4_4096 mixed fp32 fp16 fp16_fixed plain16_fixed base base16_fixed
profile 8192 kappa1e8_8192 mixed fp32 fp16 base fp32_fixed base_fixed fp16_fixed base16_fixed
mkdir -p "$work/profiles"
cp -R "$work/report-4096" "$work/profiles/4096"
cp -R "$work/report-8192" "$work/profiles/8192"
python3 tests/plot_stages.py "$work/report" "$work/profiles" \
  --out "$work/profiles/breakdown.svg"
python3 tests/profile_pipeline.py --binary build/jacobi_svd_main \
  --input-dir "$work/input/kappa1e8_4096/input" --out "$work/pipeline-4096"
python3 tests/profile_pipeline.py --binary build-float/jacobi_svd_main \
  --input-dir "$work/input/kappa1e8_4096/input" --out "$work/pipeline-float"
```

混合版使用应用回放，以保留原生 QR 的描述符、设备指针和各阶段完成记录之间的顺序。单次核回放在本环境中的早期试验破坏了 QR 完成校验，该次数据已排除。4096 依次匹配初始 QR、低精度种子、4 次基 QR、最终 FP32 Jacobi，共 7 次启动。8192 少一次基 QR，共 6 次启动。单独按核名筛选得到的总和不含其余 ACLNN 运算和 AIV 辅助核，完整流水线另用 ACL 事件计时。

[导出脚本](../tests/export_profiles.py) 保留 `OpBasicInfo.csv`、`PipeUtilization.csv`、`stage1_profile.csv` 和 `stage3_profile.csv`，逐轮检查 20 个 AIC、40 个 AIV 的索引集合。`pipe_summary.csv` 的比率按相应端点算术平均。`counter_summary.csv` 的时间占比以全部同类端点的累计周期为分母。`sweeps.csv` 保留每轮跳过数、任务数和周期构成。不同流水线会重叠，Cube、MTE、FIX 和向量利用率不能直接相加。

8192 阶两个长时间的独立 FP32 采样中，个别流水线计数与总周期不相称。汇总脚本对最大端点周期达到 2³² 的采样保留任务时长与原始计数，留空利用率，并在 `use_pipe_ratios` 标明。这个界限是保守的数据筛选规则，不据此推断设备计数器宽度。使用同尺寸的 8 轮短采样补充比较，固定轮采样不用于说明最终收敛时间。

[全流程采集](../tests/profile_pipeline.py) 使用 `msprof op --replay-mode=application`，移除核名过滤，保留 4096 阶、目标 κ=10⁸ 的各类 ACLNN 和自定义核。应用回放会增加运行开销。只根据每个启动的 `Task Duration(us)` 识别热点，不能用 profiler 下的 `stream_ms` 代替正式测速。

## 核对随附材料

```bash
python3 -B tests/check_evidence.py
python3 -B tests/reference_projection.py
python3 -B tests/reference_projection.py --digits 10
python3 -B -m unittest discover -s tests
```

[离线投影验证](../tests/reference_projection.py)按设备探针同样的输入生成规则做数位分解，以 FP64 累加精确表示的有界整数乘积，模拟最终 FP32 合并。与 C++ 逐项累加相比，BLAS 求和次序会影响最后几位。

Windows 下可以用 `python` 替代 `python3`。第一项验证只用标准库，不会启动设备。它核对 [交付清单](../SOURCE_MANIFEST.json) 的源码和数据哈希、原始计时与表格的对应关系、输入和二进制身份、各阶段计时、收敛状态、加速比与端点集合。同时从 26 份原始流水线 CSV 和 237 轮端点记录重新核算利用率与周期占比。该检查针对本次交付的完整记录，修改源码或重新生成数据后应与原始副本分开保存。哈希只用于检测内容变化，无法代替重新运行数值验证。

在测试环境下，还可以用 `python3 tests/replay_inputs.py` 从随机种子重新生成全部 24 个方阵，在内存中逐一核对输入字节的 SHA-256。它使用原有的 DCT 和高斯构造方法，并重新执行 Haar 型输入需要的 QR。只复测一个输入时可加 `--cases kappa1e8_1024`。此项是可选的 CPU 运算，完整运行需要容纳数个 8192 阶双精度矩阵。服务器上的[再生成结果](../evidence/regenerated_inputs.json)为 24/24 一致。

[输入审计](../evidence/reference_audit.json) 记录了主测试 24 个输入和参考值的哈希。生成矩阵时用到 BLAS、QR 和 SVD，换编译环境、线程数或库版本可能使末位有所不同。复现时请对每组所有算法共享同一份输入，重新计算该输入对应的 FP64 参考值。


如有两个旧工程的本地副本，可在新工程根目录运行 `python3 -B tests/check_baselines.py --parent ..`，核对 [CMake、源码、脚本与测试文件的 SHA-256](../evidence/baseline_sources.json)。测试时服务器和本地的 Q/NS 为 78/78 项一致，V_low 为 76/76 项一致。单独解压新工程时该步骤可以略过。
