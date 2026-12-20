"""Full right-factor checks for a batch of small matrices.

Keep the former thresholded test for comparison only. Always measure all
rows of Vt against the identity. Do not infer the number of zero rows from
the singular values because row normalization precedes the final scaling.
"""
import math

import numpy as np


def right_errors(sigma, vt, b_rot=None, order=None):
    if sigma.ndim!=2 or vt.ndim!=3 or sigma.shape!=vt.shape[:2]:
        raise ValueError('Vt and sigma shapes')
    count,rank,width=vt.shape
    if not 1<=rank<=width or not count or not np.isfinite(sigma).all() or (sigma<0).any():
        raise ValueError('invalid singular values')
    if (b_rot is None)!=(order is None):
        raise ValueError('both B_rot and its permutation are needed')
    if order is not None and (order.shape!=sigma.shape or b_rot.shape!=vt.shape or
                              not np.issubdtype(order.dtype,np.integer) or
                              not (np.sort(order,axis=1)==np.arange(rank)).all()):
        raise ValueError('invalid square B_rot row permutation')
    out=dict(rows=count*rank,zero_sigma=0,zero_vt_rows=0,missing_positive_rows=0,
             matrices_missing_positive_rows=0,bad_unit_rows=0,vt_unit_max=0.,
             vt_orth_max=0.,vt_active_orth_max=0.,vt_orth_mean=0.)
    if b_rot is not None:
        out['vt_rotated_row_rel_max']=0.
    eye=np.eye(rank)
    for start in range(0,count,256):
        chunk=slice(start,start+256)
        v=vt[chunk].astype(np.float64)
        s=sigma[chunk].astype(np.float64)
        if not np.isfinite(v).all():
            raise ValueError('invalid right factor')
        norms=np.linalg.norm(v,axis=2)
        pos=s>0.
        missing=pos & (norms==0.)
        unit=np.where(pos,np.abs(norms-1.),0.)
        active=s>s.max(axis=1,keepdims=True)*1e-5
        diff=v@v.transpose(0,2,1)-eye
        # The historical check used an unnormalized Frobenius norm on
        # the active submatrix, with zero entries everywhere else.
        masked=diff*(active[:,:,None]&active[:,None,:])
        orth=np.linalg.norm(diff,axis=(1,2))/math.sqrt(rank)
        out['zero_sigma']+=int((~pos).sum())
        out['zero_vt_rows']+=int((norms==0.).sum())
        out['missing_positive_rows']+=int(missing.sum())
        out['matrices_missing_positive_rows']+=int(missing.any(axis=1).sum())
        out['bad_unit_rows']+=int((unit>5e-5).sum())
        out['vt_unit_max']=max(out['vt_unit_max'],float(unit.max()))
        out['vt_orth_mean']+=float(orth.sum())/count
        out['vt_orth_max']=max(out['vt_orth_max'],float(orth.max()))
        out['vt_active_orth_max']=max(out['vt_active_orth_max'],
                                       float(np.linalg.norm(masked,axis=(1,2)).max()))
        if b_rot is not None:
            b=np.take_along_axis(b_rot[chunk],order[chunk,:,None],axis=1).astype(np.float64)
            if not np.isfinite(b).all():
                raise ValueError('invalid rotated matrix')
            distance=np.linalg.norm(s[:,:,None]*v-b,axis=2)
            err=np.divide(distance,s,out=np.zeros_like(distance),where=pos)
            out['vt_rotated_row_rel_max']=max(out['vt_rotated_row_rel_max'],float(err.max()))
    return out


def check_positive_rows(stats):
    # No tolerance on a lost positive row. Report the other errors even
    # if the interface is used with deliberately rank-deficient matrices.
    if stats['missing_positive_rows'] or stats['bad_unit_rows']:
        raise ValueError('positive singular value without a unit right vector')
