# Derived from FLA's MIT-licensed common dv kernel (e8eeff08); see LICENSE.fla.
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import torch
import torch_npu
import triton
import triton.language as tl

@triton.jit
def exp2(x):
    return tl.math.exp2(x.to(tl.float32))

@triton.jit
def chunk_token_rows(i_t, T, BT: tl.constexpr):
    rows = tl.arange(0, BT)
    row_base = tl.cast(i_t, tl.int64) * BT
    limit = tl.cast(T, tl.int32) - tl.cast(row_base, tl.int32)
    return row_base, rows, rows < limit

@triton.jit(do_not_specialize=['T', 'PID_OFFSET', 'BH_OFFSET'])
def common_dv_repro(
    q,
    k,
    g,
    g_gamma,
    do,
    dv,
    dh,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    PID_OFFSET,
    BH_OFFSET,
):
    pid = tl.cast(tl.program_id(0), tl.int64) + PID_OFFSET
    NV = tl.cdiv(V, BV)
    i_v, i_t = pid % NV, pid // NV
    i_bh = tl.cast(tl.program_id(1), tl.int64) + BH_OFFSET
    i_b, i_h = i_bh // HV, i_bh % HV
    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos = tl.cast(i_b, tl.int64) * T
        eos = bos + T

    b_dv = tl.zeros([BT, BV], dtype=tl.float32)

    q += (bos * H + i_h // (HV // H)) * K
    k += (bos * H + i_h // (HV // H)) * K
    do += (bos * HV + i_h) * V
    dv += (bos * HV + i_h) * V
    dh += (i_tg * HV + i_h).to(tl.int64) * K*V

    row_base, rows, m_t = chunk_token_rows(i_t, T, BT)
    o_v = i_v * BV + tl.arange(0, BV)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        p_k = k + row_base * (H * K) + rows[:, None] * (H * K) + o_k[None, :]
        p_q = q + row_base * (H * K) + o_k[:, None] + rows[None, :] * (H * K)
        b_q = tl.load(p_q, mask=m_k[:, None] & m_t[None, :], other=0.0)
        b_k = tl.load(p_k, mask=m_t[:, None] & m_k[None, :], other=0.0)
        # ascend tl.dot clobbers lhs; copy before the first dot on b_k.
        b_k_c = b_k + 0.0
        b_A = tl.dot(b_k, b_q, b_A)
        if STATE_V_FIRST:
            p_dh = dh + o_v[:, None] * K + o_k[None, :]
            b_dh = tl.trans(tl.load(p_dh, mask=(o_v[:, None] < V) & m_k[None, :], other=0.0))
        else:
            p_dh = dh + o_k[:, None] * V + o_v[None, :]
            b_dh = tl.load(p_dh, mask=m_k[:, None] & (o_v[None, :] < V), other=0.0)
        b_dv = tl.dot(b_k_c, b_dh.to(b_k_c.dtype), b_dv)

    if USE_G:
        g += bos * HV + i_h
        p_g = g + row_base * HV + rows * HV
        b_g = tl.load(p_g, mask=m_t, other=0.0)
        b_g_last = tl.load(g + tl.cast(min(row_base + BT, T) - 1, tl.int64) * HV)
    if USE_G_GAMMA:
        b_gamma = tl.load(g_gamma + i_h)
        b_g = b_gamma * (tl.arange(0, BT) + 1)
        b_g_last = b_gamma * min(BT, T - row_base)

    m_A = (rows[:, None] <= rows[None, :]) & (m_t[:, None] & m_t)
    if USE_G or USE_G_GAMMA:
        b_A = tl.where(m_A, b_A * exp2(b_g[None, :] - b_g[:, None]) * scale, 0).to(do.dtype.element_ty)
        b_dv *= tl.where(m_t, exp2(-b_g + b_g_last), 0)[:, None]
    else:
        b_A = tl.where(m_A, b_A * scale, 0).to(do.dtype.element_ty)
    p_do = do + row_base * (HV * V) + rows[:, None] * (HV * V) + o_v[None, :]
    p_dv = dv + row_base * (HV * V) + rows[:, None] * (HV * V) + o_v[None, :]
    b_do = tl.load(p_do, mask=m_t[:, None] & (o_v < V)[None, :], other=0.0)
    b_dv = tl.dot(b_A.to(b_do.dtype), b_do, b_dv)
    tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), mask=m_t[:, None] & (o_v < V)[None, :])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--binding',choices=['default','on','off'],default='default')
    p.add_argument('--gate',choices=['gamma','time','none'],default='gamma')
    p.add_argument('--K',type=int,default=64)
    args=p.parse_args()
    torch.manual_seed(42)
    B,T,H,HV,K,V,BT=2,64,2,4,args.K,64,32
    q=torch.randn(B,T,H,K,dtype=torch.float16)*0.2
    k=torch.randn_like(q)*0.2
    do=torch.randn(B,T,HV,V,dtype=torch.float16)*0.2
    dh=torch.randn(B,T//BT,HV,K,V)*0.2
    gamma=-torch.arange(1,HV+1).float()/64
    g=torch.zeros(B,T,HV)
    expected=torch.empty(B,T,HV,V)
    for bi in range(B):
        for ci in range(T//BT):
            sl=slice(ci*BT,(ci+1)*BT)
            local_g=torch.zeros(BT,HV)
            if args.gate=='gamma':local_g=torch.arange(1,BT+1).float()[:,None]*gamma
            if args.gate=='time':local_g=(-torch.rand(BT,HV)*0.1).cumsum(0)
            g[bi,sl]=local_g
            for h in range(HV):
                kh,qh=k[bi,sl,h//2].float(),q[bi,sl,h//2].float()
                a=(kh@qh.T)*(local_g[:,h][None,:]-local_g[:,h][:,None]).exp2()
                a=(a.triu()*K**-0.5).half().float()
                inter=(kh@dh[bi,ci,h].half().float())*(local_g[-1,h]-local_g[:,h]).exp2()[:,None]
                expected[bi,sl,h]=a@do[bi,sl,h].float()+inter
    tensors=[x.npu() for x in [q,k,do,dh]]
    dv=torch.full_like(tensors[2],float('nan'))
    kwargs={} if args.binding=='default' else {'enable_auto_bind_sub_block':args.binding=='on'}
    compiled=common_dv_repro[(4,B*HV)](
        q=tensors[0],k=tensors[1],do=tensors[2],dh=tensors[3],dv=dv,
        g=g.npu() if args.gate=='time' else None,
        g_gamma=gamma.npu() if args.gate=='gamma' else None,
        cu_seqlens=None,chunk_indices=None,scale=K**-0.5,
        T=T,H=H,HV=HV,K=K,V=V,BT=BT,BK=32,BV=32,
        USE_G=args.gate=='time',USE_G_GAMMA=args.gate=='gamma',IS_VARLEN=False,STATE_V_FIRST=False,
        PID_OFFSET=0,BH_OFFSET=0,**kwargs)
    torch.npu.synchronize()
    actual=dv.cpu().float();expected=expected.half().float()
    finite=bool(actual.isfinite().all())
    ratio=float((actual-expected).square().mean().sqrt()/expected.square().mean().sqrt())
    record=dict(device=torch.npu.get_device_name(0),compiler=importlib.metadata.version('triton-ascend'),
        triton_module=triton.__version__,torch=torch.__version__,torch_npu=importlib.metadata.version('torch-npu'),
        binding=args.binding,gate=args.gate,K=K,finite=finite,relative_rmse=ratio,
        max_abs=float((actual-expected).abs().max()),passed=finite and ratio<0.005,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    print(json.dumps(record),flush=True)
    raise SystemExit(0 if record['passed'] else 1)

if __name__=='__main__':main()
