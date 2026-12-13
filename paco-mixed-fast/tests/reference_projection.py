#!/usr/bin/env python3
"""Offline numerical model of the signed-digit projection and its 910B3 probe."""
import argparse
import csv
from pathlib import Path

import numpy as np


def inputs(m, n, cancel):
    """Match this build's libstdc++ mt19937 + uniform_real_distribution<float>."""
    rng = np.random.RandomState(4171+m+n)
    pairs = m//2 if cancel else m
    raw = rng.randint(0,2**32,size=(pairs,n,2),dtype=np.uint32)
    unit = raw.astype('f4')/np.float32(2**32)
    np.minimum(unit,np.nextafter(np.float32(1),np.float32(0)),out=unit)
    a,left = (np.float32(2)*unit-np.float32(1)).transpose(2,0,1).copy()
    left /= np.sqrt(np.float32(m))
    if cancel:
        a, left = a.repeat(2,axis=0),left.repeat(2,axis=0)
        a[1::2] = np.nextafter(-a[::2],np.float32(1))
    return a,left


def expand(matrix, digits=7):
    if digits not in (7,10):
        raise ValueError('choose the INT8 (7) or FP32 (10) implementation')
    if not np.all(np.abs(matrix)<=2):
        raise ValueError('input exceeds the normalized domain')
    scale,radix = (32,128) if digits==7 else (16,32)
    rem = matrix.astype(np.float32)*np.float32(scale)
    planes = []
    for i in range(digits):
        d = np.rint(rem)
        if not np.all(np.abs(d)<=(radix//2 if i else 2*scale)):
            raise ValueError('input exceeds the normalized domain')
        planes.append(d.astype(np.int8 if digits==7 else np.float32))
        rem = (rem-d)*np.float32(radix)
    return np.stack(planes)


def project(a, left, digits=7):
    """Form left.T @ a with exact integer dots followed by FP32 Horner steps."""
    m,n = a.shape
    k,r = left.shape
    if m!=k or not 1<=m<=8192:
        raise ValueError('invalid reduction length')
    # FP64 is used only here as a portable exact integer accumulator. All
    # intermediate dot sums are bounded by 7*8192*64**2, below even 2**31.
    # The alternate FP32 formulation bounds absolute integer sums by 2**24.
    x = expand(a,digits).reshape(-1,n).astype(np.float64)
    q = expand(left,digits)[::-1].reshape(-1,r).astype(np.float64)
    acc = np.zeros((r,n),dtype=np.float32)
    for t in range(digits):
        size = (t+1)*k
        dot = (q[-size:].T@x[:size]).astype(np.int32)
        if digits==10 and np.max(np.abs(dot))>2**24:
            raise ArithmeticError('inexact floating digit sum')
        acc = acc*np.float32(128 if digits==7 else 32)+dot.astype(np.float32)
    return np.ldexp(acc,-52 if digits==7 else -53)


def errors(actual, ref):
    diff = actual.astype(np.float64)-ref
    return np.linalg.norm(diff)/np.linalg.norm(ref),np.max(np.abs(diff))


def check(path,digits=7):
    with path.open(newline='') as fp:
        records = list(csv.DictReader(fp))
    with np.errstate(invalid='raise',over='raise'):
        cases = [(127,63,False),(256,128,False),(1024,128,True),(8192,64,True)]
        for m,n,cancel in cases:
            a,q = inputs(m,n,cancel)
            ref = q.astype(np.float64).T@a.astype(np.float64)
            result = errors(project(a,q,digits),ref)
            plain = errors(q.T@a,ref)
            samples = [s for s in records if (s['rows'],s['cols'],s['cancellation'])==
                       (str(m),str(n),str(int(cancel)))]
            if {s['rep'] for s in samples}!={'0','1'} or len(samples)!=2:
                raise ValueError('expected two device probe records')
            for row in samples:
                measured = [float(row['relative_frobenius']),float(row['max_absolute'])]
                # The C++ probe sums FP64 products serially. BLAS may reorder
                # them. Account also for the six printed significant figures.
                np.testing.assert_allclose(result,measured,rtol=2e-4,atol=5e-17)
            print(f'{m}x{n}   digits rel={result[0]:.6g}  abs={result[1]:.6g}'
                  f'   local FP32 BLAS rel={plain[0]:.6g}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--probe',type=Path)
    p.add_argument('--digits',type=int,choices=(7,10),default=7)
    args=p.parse_args()
    base=Path(__file__).resolve().parents[1]/'evidence'
    if args.digits==10:
        base=base/'float'
    check(args.probe or base/'refresh_probe.csv',args.digits)
