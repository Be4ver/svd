#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gen_matrix_batch.py —— 指定条件数的批量矩阵生成器

给定 m, n, batch, cond，生成 batch 个 m x n 矩阵 A_b，满足 cond2(A_b) == cond。

生成顺序严格按下面的阶段推进（这决定了随机数消耗顺序，保证可复现）：
    阶段 1：构造 batch 个 Sigma_b（m x n 对角阵，只保存奇异值向量 s_b，长度 r=min(m,n)）
    阶段 2：构造 batch 个正交阵 U_b（m x m，Haar 分布）
    阶段 3：构造 batch 个正交阵 Vt_b（n x n）
    阶段 4：A_b = U_b @ Sigma_b @ Vt_b

奇异值谱为 log 均匀（几何）递减：s_0 = 1, s_{r-1} = 1/cond，
因此 A 的奇异值就是 s，cond2(A) = s_0 / s_{r-1} = cond（在正交变换浮点误差内精确）。

默认输出 float32（与测试计划表一致），但内部累加走 float64：
Sigma 的对角缩放与 U@Vt 的矩阵乘若全程 float32，sigma_min 方向的误差会
被 ~1e-7 的舍入噪声直接污染。--accum 控制这个内部精度，默认 auto
（输出 float32 时用 float64 累加），实测 m=8/64、cond=1e7 时误差从 6% 降到 0.3%。

用法示例：
    # 单个 case，默认 float32 输出
    python3 gen_matrix_batch.py --m 64 --n 64 --batch 4 --cond 1e6 --out a.npy --verify

    # 大矩阵：A 直接写 memmap，避免一次性占满内存
    python3 gen_matrix_batch.py --m 4096 --n 4096 --batch 1 --cond 1e8 --out big.npy

    # 双精度输出
    python3 gen_matrix_batch.py --m 32 --n 32 --batch 8 --cond 1e8 --out a.npy --dtype float64

    # 同时保存 U / Sigma / Vt
    python3 gen_matrix_batch.py --m 32 --n 32 --batch 8 --cond 1e4 --out a.npy --save-factors

关于条件数的精度上限（重要）：
    cond <= 1e6   fp32 可靠（实测相对误差 < 1%）
    cond  = 1e7   fp32 勉强（accum=fp64 时误差 < 1%，全程 fp32 约 6%）
    cond >= 1e8   fp32 无法保持——A 写入 float32 时的元素级舍入噪声
                  (~eps*||A||_F) 已与 sigma_min 同量级，实测会漂到 1e8 的
                  0.2~3 倍。要精确的 1e8 请用 --dtype float64。
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import numpy.lib.format  # noqa: F401  (确保 open_memmap 可用)

_DTYPES = {"float32": np.float32, "float64": np.float64}


# --------------------------------------------------------------------------- #
# 核心构件
# --------------------------------------------------------------------------- #
def singular_values(m: int, n: int, cond: float, jitter: float = 0.0,
                    rng: np.random.Generator | None = None) -> np.ndarray:
    """返回长度 r=min(m,n) 的奇异值向量：s[0]=1（sigma_max），s[-1]=1/cond。

    jitter>0 时在 log 空间给谱加噪声后再线性重标定，端点仍精确落在
    [1/cond, 1]，因此条件数不受影响，只是让 batch 内各 Sigma 互不相同。
    """
    r = min(m, n)
    if r <= 0:
        return np.zeros(0, dtype=np.float64)
    if cond < 1.0:
        raise ValueError(f"cond 必须 >= 1，收到 {cond}")
    if r == 1:
        return np.ones(1, dtype=np.float64)

    lo = -math.log(cond)                      # cond == 1 时为 0
    log_s = lo * np.linspace(0.0, 1.0, r)

    if jitter > 0.0 and lo < 0.0:
        if rng is None:
            raise ValueError("jitter > 0 需要传入 rng")
        log_s = log_s + jitter * (-lo) * rng.standard_normal(r)
        log_s -= log_s.max()                  # sigma_max 归一到 1
        span = -log_s.min()
        if span > 0.0:
            log_s *= lo / span                # sigma_min 精确落到 1/cond
    return np.exp(log_s)


def random_orthogonal(n: int, rng: np.random.Generator, method: str = "qr",
                      dtype=np.float64) -> np.ndarray:
    """生成 n x n 正交阵（Haar 分布）。

    method="qr"          ：随机高斯矩阵做 QR，用 sign(diag(R)) 修正列符号，
                           得到真正 Haar 分布；O(n^3) 但走 LAPACK/BLAS-3，快。
    method="householder" ：n 个随机 Householder 反射连乘，O(n^3) 但 BLAS-2，
                           仅在 n 较小（约 <= 512）时划算。
    """
    dt = np.dtype(dtype)
    if n <= 0:
        return np.zeros((0, 0), dtype=dt)

    if method == "qr":
        a = rng.standard_normal((n, n)).astype(dt, copy=False)
        q, r = np.linalg.qr(a)
        d = np.sign(np.diag(r)).astype(dt)
        d[d == 0] = 1                          # 退化列兜底
        return np.ascontiguousarray(q * d)

    if method == "householder":
        q = np.eye(n, dtype=dt)
        for _ in range(n):
            v = rng.standard_normal(n).astype(dt, copy=False)
            v /= np.linalg.norm(v)
            q -= 2.0 * np.outer(q @ v, v)      # q <- q (I - 2 v v^T)
        return q

    raise ValueError(f"未知正交化方法: {method}")


def resolve_accum(dtype, accum: str) -> np.dtype:
    """内部累加/正交化精度：auto = 输出 float32 时用 float64。"""
    dt = np.dtype(dtype)
    if accum == "auto":
        return np.dtype(np.float64)
    return np.dtype(_DTYPES[accum])


def generate_batch(m: int, n: int, batch: int, cond: float, seed: int = 0,
                   dtype=np.float32, accum: str = "auto", orth: str = "qr",
                   sigma_jitter: float = 0.0, return_factors: bool = False,
                   out_path: str | None = None, row_chunk: int = 0,
                   verbose: bool = True):
    """生成 batch 个 m x n、条件数为 cond 的矩阵。

    返回 (A, sigmas, Us, Vts)；A 形状 (batch, m, n)，dtype 为输出精度。
    return_factors=False 时 Us / Vts 返回 None（函数退出即释放，省内存）。
    out_path 给定时 A 直接写入 .npy memmap，避免额外峰值内存。
    """
    if m <= 0 or n <= 0 or batch <= 0:
        raise ValueError("m, n, batch 必须为正整数")
    dt = np.dtype(dtype)
    acc = resolve_accum(dt, accum)
    rng = np.random.default_rng(seed)
    r = min(m, n)

    if verbose:
        print(f"[gen] m={m} n={n} batch={batch} cond={cond:g} seed={seed} "
              f"dtype={dt.name} accum={acc.name} orth={orth}", flush=True)

    # ---- 阶段 1：batch 个 Sigma（谱始终以 float64 表达） ------------------- #
    sigmas = np.empty((batch, r), dtype=np.float64)
    for b in range(batch):
        sigmas[b] = singular_values(m, n, cond, sigma_jitter, rng)
    if verbose:
        print(f"[gen] 1/4 Sigma  x{batch}  r={r}  sigma_max={sigmas[0,0]:.3e} "
              f"sigma_min={sigmas[0,-1]:.3e}", flush=True)

    # ---- 阶段 2：batch 个 U (m x m)，按累加精度构造 ----------------------- #
    Us = np.empty((batch, m, m), dtype=acc)
    for b in range(batch):
        Us[b] = random_orthogonal(m, rng, orth, acc)
    if verbose:
        print(f"[gen] 2/4 U      x{batch}  shape=({m},{m})", flush=True)

    # ---- 阶段 3：batch 个 Vt (n x n) -------------------------------------- #
    Vts = np.empty((batch, n, n), dtype=acc)
    for b in range(batch):
        Vts[b] = random_orthogonal(n, rng, orth, acc)
    if verbose:
        print(f"[gen] 3/4 Vt     x{batch}  shape=({n},{n})", flush=True)

    # ---- 阶段 4：A = U Sigma Vt（accum 精度算，最后落到输出精度） --------- #
    if out_path:
        d = os.path.dirname(os.path.abspath(out_path))
        os.makedirs(d, exist_ok=True)
        A = np.lib.format.open_memmap(out_path, mode="w+", dtype=dt,
                                      shape=(batch, m, n))
    else:
        A = np.empty((batch, m, n), dtype=dt)

    if row_chunk <= 0:                         # 自动：单块中间结果约 64 MB
        row_chunk = max(1, int(8_000_000 // max(n, 1)))

    for b in range(batch):
        s = sigmas[b].astype(acc, copy=False)
        ub, vb = Us[b], Vts[b]
        if m <= row_chunk:
            A[b] = ((ub[:, :r] * s) @ vb[:r, :]).astype(dt, copy=False)
        else:                                  # 行分块，压峰值内存
            for i0 in range(0, m, row_chunk):
                i1 = min(m, i0 + row_chunk)
                A[b, i0:i1] = ((ub[i0:i1, :r] * s) @ vb[:r, :]).astype(dt, copy=False)

    if isinstance(A, np.memmap):
        A.flush()
    if verbose:
        print(f"[gen] 4/4 A = U Sigma Vt -> shape={A.shape} dtype={dt.name}", flush=True)

    return A, sigmas, (Us if return_factors else None), (Vts if return_factors else None)


# --------------------------------------------------------------------------- #
# 辅助
# --------------------------------------------------------------------------- #
def human_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024.0 or unit == "TiB":
            return f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} TiB"


def peak_mem_estimate(m: int, n: int, batch: int, dtype, accum: str = "auto",
                      row_chunk: int = 0) -> int:
    """粗估生成过程中的峰值内存（U + Vt 按累加精度，A 与行块按输出精度）。"""
    dt = np.dtype(dtype)
    acc = resolve_accum(dt, accum)
    if row_chunk <= 0:
        row_chunk = max(1, int(8_000_000 // max(n, 1)))
    return (batch * (m * m + n * n) * acc.itemsize
            + batch * (min(m, row_chunk) * n + m * n) * dt.itemsize
            + batch * min(m, n) * 8)


def cond_accuracy_note(cond: float, dtype) -> str | None:
    """给出该 dtype 下目标条件数的可信度提示。"""
    eps = float(np.finfo(np.dtype(dtype)).eps)
    if cond <= 1e6:
        return None
    if cond <= 1e7:
        return (f"cond={cond:g} 已接近 {np.dtype(dtype).name} 的 eps={eps:.1e}，"
                f"实测条件数通常有 1%~5% 偏差（内部 float64 累加可压到 <1%）")
    return (f"cond={cond:g} 超出 {np.dtype(dtype).name} 可保持的范围（约 <= {1.0/eps:.0e}）："
            f"写入该精度时元素级舍入噪声 ~eps*||A|| 已接近 sigma_min，"
            f"实测条件数会偏离目标数倍，需精确值请用 --dtype float64")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="生成 batch 个 m x n、指定条件数的矩阵（A = U Sigma Vt）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--m", type=int, required=True, help="行数")
    p.add_argument("--n", type=int, default=None, help="列数（默认等于 m）")
    p.add_argument("--batch", type=int, default=1, help="矩阵个数")
    p.add_argument("--cond", type=float, required=True, help="目标 2-范数条件数 (>=1)")
    p.add_argument("--seed", type=int, default=0, help="随机种子")
    p.add_argument("--dtype", choices=sorted(_DTYPES), default="float32",
                   help="输出数据类型")
    p.add_argument("--accum", choices=["auto", "float32", "float64"], default="auto",
                   help="内部正交化与矩阵乘的精度，auto = float32 输出时用 float64")
    p.add_argument("--orth", choices=["qr", "householder"], default="qr",
                   help="正交阵生成方式，householder 仅建议 n<=512")
    p.add_argument("--sigma-jitter", type=float, default=0.0,
                   help=">0 时在 log 空间扰动奇异值谱（不改变条件数）")
    p.add_argument("--out", default=None, help="输出 .npy 路径（不指定则只校验不落盘）")
    p.add_argument("--save-factors", action="store_true",
                   help="同时把 U / Sigma / Vt 存到 <out>_factors.npz")
    p.add_argument("--verify", action="store_true", help="用 SVD 回算实测条件数（大矩阵较慢）")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args(argv)

    m = a.m
    n = a.n if a.n is not None else a.m
    verbose = not a.quiet

    if a.cond < 1.0:
        p.error("--cond 必须 >= 1")

    dt = np.dtype(_DTYPES[a.dtype])
    acc = resolve_accum(dt, a.accum)
    note = cond_accuracy_note(a.cond, dt)
    if note:
        print(f"[gen][warn] {note}", flush=True)

    est = peak_mem_estimate(m, n, a.batch, dt, a.accum)
    if verbose:
        print(f"[gen] 预计峰值内存约 {human_bytes(est)}", flush=True)

    A, sigmas, Us, Vts = generate_batch(
        m, n, a.batch, a.cond, seed=a.seed, dtype=dt, accum=a.accum, orth=a.orth,
        sigma_jitter=a.sigma_jitter, return_factors=a.save_factors,
        out_path=a.out, verbose=verbose)

    if a.verify:
        if m * n > 4_000_000:
            print("[gen] 矩阵较大，--verify 可能耗时数分钟 ...", flush=True)
        worst, worst_b = 0.0, -1
        for b in range(a.batch):
            c = float(np.linalg.cond(A[b]))
            if c > worst:
                worst, worst_b = c, b
        print(f"[gen] 实测条件数 = {worst:.6e} (batch 内最大, b={worst_b})  "
              f"目标 = {a.cond:.6e}  相对误差 = {abs(worst-a.cond)/a.cond:.2e}")

    if a.out:
        size = os.path.getsize(a.out)
        print(f"[gen] 已写出 {a.out}  shape={A.shape} dtype={dt.name} "
              f"{human_bytes(size)}")
    else:
        print(f"[gen] 未指定 --out，结果仅存在于内存 shape={A.shape}")

    if a.save_factors:
        fpath = (a.out or "matrix") + "_factors.npz"
        np.savez(fpath, U=Us, sigma=sigmas, Vt=Vts)
        print(f"[gen] 已写出 {fpath}  U{Us.shape} sigma{sigmas.shape} Vt{Vts.shape}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
