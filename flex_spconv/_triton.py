import torch
import torch.nn.functional as F
_FAST_LN = True
_FAST_LN_MAX_C = 2048
import triton
import triton.language as tl


@triton.jit
def _fast_ln_fwd_kernel(
    X, W, B, Y, MEAN, RSTD,
    N,
    C: tl.constexpr,
    ROWS: tl.constexpr,
    BC: tl.constexpr,
    eps,
    HAS_W: tl.constexpr,
    HAS_B: tl.constexpr,
    EVEN_C: tl.constexpr,
    FUSE_SILU: tl.constexpr,
    SAVE_STATS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BC)
    rmask = rows < N
    if EVEN_C:
        m = rmask[:, None]
    else:
        cmask = cols < C
        m = rmask[:, None] & cmask[None, :]
    off = rows[:, None] * C + cols[None, :]
    x = tl.load(X + off, mask=m, other=0.0).to(tl.float32)
    inv_c: tl.constexpr = 1.0 / C
    mean = tl.sum(x, axis=1) * inv_c
    d = tl.where(m, x - mean[:, None], 0.0)
    var = tl.sum(d * d, axis=1) * inv_c
    rstd = tl.math.rsqrt(var + eps)
    h = d * rstd[:, None]
    if HAS_W:
        if EVEN_C:
            w = tl.load(W + cols).to(tl.float32)
        else:
            w = tl.load(W + cols, mask=cols < C, other=0.0).to(tl.float32)
        h = h * w[None, :]
    if HAS_B:
        if EVEN_C:
            b = tl.load(B + cols).to(tl.float32)
        else:
            b = tl.load(B + cols, mask=cols < C, other=0.0).to(tl.float32)
        h = h + b[None, :]
    if FUSE_SILU:
        h = h * tl.sigmoid(h)
    tl.store(Y + off, h.to(Y.dtype.element_ty), mask=m)
    if SAVE_STATS:
        tl.store(MEAN + rows, mean, mask=rmask)
        tl.store(RSTD + rows, rstd, mask=rmask)


@triton.jit
def _fast_ln_bwd_persistent_kernel(
    G, X, W, B, MEAN, RSTD, GX, PW, PB,
    N,
    C: tl.constexpr,
    ROWS: tl.constexpr,
    BC: tl.constexpr,
    HAS_W: tl.constexpr,
    HAS_B: tl.constexpr,
    EVEN_C: tl.constexpr,
    FUSE_SILU: tl.constexpr,
    NEED_GX: tl.constexpr,
    NEED_GW: tl.constexpr,
    NEED_GB: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    cols = tl.arange(0, BC)
    cmask = cols < C

    if HAS_W:
        if EVEN_C:
            w = tl.load(W + cols).to(tl.float32)
        else:
            w = tl.load(W + cols, mask=cmask, other=0.0).to(tl.float32)
    if FUSE_SILU and HAS_B:
        if EVEN_C:
            b = tl.load(B + cols).to(tl.float32)
        else:
            b = tl.load(B + cols, mask=cmask, other=0.0).to(tl.float32)

    if NEED_GW:
        dw_acc = tl.zeros((BC,), dtype=tl.float32)
    if NEED_GB:
        db_acc = tl.zeros((BC,), dtype=tl.float32)

    num_tiles = tl.cdiv(N, ROWS)
    inv_c: tl.constexpr = 1.0 / C

    for tile in range(pid, num_tiles, num_progs):
        rows = tile * ROWS + tl.arange(0, ROWS)
        rmask = rows < N
        if EVEN_C:
            m = rmask[:, None]
        else:
            m = rmask[:, None] & cmask[None, :]
        off = rows[:, None] * C + cols[None, :]
        g = tl.load(G + off, mask=m, other=0.0).to(tl.float32)
        x = tl.load(X + off, mask=m, other=0.0).to(tl.float32)
        mean = tl.load(MEAN + rows, mask=rmask, other=0.0)
        rstd = tl.load(RSTD + rows, mask=rmask, other=0.0)
        xhat = tl.where(m, (x - mean[:, None]) * rstd[:, None], 0.0)

        if FUSE_SILU:
            h = xhat * w[None, :] if HAS_W else xhat
            if HAS_B:
                h = h + b[None, :]
            sig = tl.sigmoid(h)
            g = tl.where(m, g * sig * (1.0 + h * (1.0 - sig)), 0.0)
        else:
            g = tl.where(m, g, 0.0)

        if NEED_GW:
            dw_acc += tl.sum(g * xhat, axis=0)
        if NEED_GB:
            db_acc += tl.sum(g, axis=0)

        if NEED_GX:
            dxhat = g * w[None, :] if HAS_W else g
            m1 = tl.sum(dxhat, axis=1) * inv_c
            m2 = tl.sum(dxhat * xhat, axis=1) * inv_c
            gx = (dxhat - m1[:, None] - xhat * m2[:, None]) * rstd[:, None]
            tl.store(GX + off, gx.to(GX.dtype.element_ty), mask=m)

    if NEED_GW:
        if EVEN_C:
            tl.store(PW + pid * C + cols, dw_acc)
        else:
            tl.store(PW + pid * C + cols, dw_acc, mask=cmask)
    if NEED_GB:
        if EVEN_C:
            tl.store(PB + pid * C + cols, db_acc)
        else:
            tl.store(PB + pid * C + cols, db_acc, mask=cmask)


def _fast_ln_cfg(C: int):
    BC = triton.next_power_of_2(C)
    ROWS = max(1, min(32, 2048 // BC))
    nw = 4 if BC <= 256 else 8
    return BC, ROWS, nw


def _fast_ln_fwd(x: torch.Tensor, weight, bias, eps: float, *,
                 out_dtype=None, fuse_silu: bool = False, save_stats: bool = True):
    xc = x.contiguous()
    N, C = xc.shape
    odtype = out_dtype if out_dtype is not None else xc.dtype
    y = torch.empty((N, C), device=xc.device, dtype=odtype)
    if N == 0:
        empty_s = torch.empty((0,), device=xc.device, dtype=torch.float32) if save_stats else None
        return y, empty_s, empty_s
    mean = torch.empty((N,), device=xc.device, dtype=torch.float32) if save_stats else xc
    rstd = torch.empty((N,), device=xc.device, dtype=torch.float32) if save_stats else xc
    BC, ROWS, nw = _fast_ln_cfg(C)
    has_w = weight is not None
    has_b = bias is not None
    w_arg = weight.contiguous() if has_w else xc
    b_arg = bias.contiguous() if has_b else xc
    _fast_ln_fwd_kernel[(triton.cdiv(N, ROWS),)](
        xc, w_arg, b_arg, y, mean, rstd, N, C, ROWS, BC, float(eps),
        HAS_W=has_w, HAS_B=has_b, EVEN_C=(C == BC),
        FUSE_SILU=fuse_silu, SAVE_STATS=save_stats, num_warps=nw,
    )
    if save_stats:
        return y, mean, rstd
    return y, None, None


def _fast_ln_bwd(g: torch.Tensor, x: torch.Tensor, weight, bias, mean: torch.Tensor, rstd: torch.Tensor,
                 need_gx: bool, need_gw: bool, need_gb: bool, *,
                 fuse_silu: bool = False, out_gx: torch.Tensor = None):
    gc = g.contiguous()
    xc = x.contiguous()
    N, C = xc.shape
    gx = out_gx if (out_gx is not None and need_gx) else (torch.empty_like(xc) if need_gx else None)
    if N == 0:
        gw = torch.zeros_like(weight, dtype=torch.float32) if need_gw else None
        gb = torch.zeros_like(bias, dtype=torch.float32) if need_gb else None
        return gx, gw, gb
    BC, ROWS, nw = _fast_ln_cfg(C)
    num_tiles = triton.cdiv(N, ROWS)
    num_progs = min(num_tiles, 528)
    has_w = weight is not None
    has_b = bias is not None
    w_arg = weight.contiguous() if has_w else xc
    b_arg = bias.contiguous() if has_b else xc
    pw = torch.empty((num_progs, C), device=xc.device, dtype=torch.float32) if need_gw else xc
    pb = torch.empty((num_progs, C), device=xc.device, dtype=torch.float32) if need_gb else xc
    gx_arg = gx if need_gx else xc
    _fast_ln_bwd_persistent_kernel[(num_progs,)](
        gc, xc, w_arg, b_arg, mean, rstd, gx_arg, pw, pb, N, C, ROWS, BC,
        HAS_W=has_w, HAS_B=has_b, EVEN_C=(C == BC), FUSE_SILU=fuse_silu,
        NEED_GX=need_gx, NEED_GW=need_gw, NEED_GB=need_gb, num_warps=nw,
    )
    gw = pw.sum(0) if need_gw else None
    gb = pb.sum(0) if need_gb else None
    return gx, gw, gb


class _FastLayerNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1]).contiguous()
        y2d, mean, rstd = _fast_ln_fwd(x2d, weight, bias, eps, fuse_silu=False, save_stats=True)
        ctx.save_for_backward(x2d, weight, bias, mean, rstd)
        ctx.orig_shape = orig_shape
        return y2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_output):
        x2d, weight, bias, mean, rstd = ctx.saved_tensors
        g2d = grad_output.reshape(-1, ctx.orig_shape[-1])
        need_gx = ctx.needs_input_grad[0]
        need_gw = weight is not None and ctx.needs_input_grad[1]
        need_gb = bias is not None and ctx.needs_input_grad[2]
        gx, gw, gb = _fast_ln_bwd(
            g2d, x2d, weight, bias, mean, rstd, need_gx, need_gw, need_gb, fuse_silu=False,
        )
        return (
            gx.view(ctx.orig_shape) if need_gx else None,
            gw.to(weight.dtype) if need_gw else None,
            gb.to(bias.dtype) if need_gb else None,
            None,
        )


def fast_layer_norm(x: torch.Tensor, weight, bias, eps: float = 1e-5) -> torch.Tensor:
    """FP32 内部规约的高性能 BF16/FP16/FP32 Triton LayerNorm (供 LayerNorm32 直接调用)。"""
    if (_FAST_LN and x.is_cuda and x.shape[-1] <= _FAST_LN_MAX_C
            and x.dtype in (torch.bfloat16, torch.float16, torch.float32)):
        return _FastLayerNormFn.apply(x, weight, bias, float(eps))
    return F.layer_norm(x.float(), (x.shape[-1],), weight, bias, eps).type(x.dtype)


# ── 分块重算 LN + MLP(Linear→SiLU→Linear) + Residual (零 [N,4C] 激活留存, 支撑 bs=64 512³) ──


@triton.jit
def _silu_act_and_bwd_inplace_kernel(PRE_PTR, DACT_PTR, N_ELEMS, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_ELEMS
    x = tl.load(PRE_PTR + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(DACT_PTR + offs, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(x)
    act = x * sig
    d_pre = g * sig * (1.0 + x * (1.0 - sig))
    tl.store(PRE_PTR + offs, act.to(PRE_PTR.dtype.element_ty), mask=mask)
    tl.store(DACT_PTR + offs, d_pre.to(DACT_PTR.dtype.element_ty), mask=mask)


class _ChunkedLNMLPResidualFn(torch.autograd.Function):
    """等价于 fc2(silu(fc1(LayerNorm32(h)))) + x, 仅保存 h (BF16), 零 [N,4C] 激活留存。"""

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, h, x, ln_w, ln_b, eps, fc1_w, fc1_b, fc2_w, fc2_b, chunk_mb):
        N, C = h.shape
        H = fc1_w.shape[0]
        dt = h.dtype
        elem_b = max(H * h.element_size(), 1)
        chunk_rows = max(32768, min(N, (int(chunk_mb) * 1024 * 1024) // elem_b))
        out = torch.empty((N, C), device=h.device, dtype=dt)

        use_fast_ln = _FAST_LN and h.is_cuda and C <= _FAST_LN_MAX_C
        ln_w32 = None if use_fast_ln else (ln_w.float() if ln_w is not None else None)
        ln_b32 = None if use_fast_ln else (ln_b.float() if ln_b is not None else None)
        w1_c = fc1_w.to(dt)
        b1_c = fc1_b.to(dt) if fc1_b is not None else None
        w2_c = fc2_w.to(dt)
        b2_c = fc2_b.to(dt) if fc2_b is not None else None

        for s in range(0, N, chunk_rows):
            e = min(s + chunk_rows, N)
            if use_fast_ln:
                ln_c, _, _ = _fast_ln_fwd(h[s:e], ln_w, ln_b, eps, fuse_silu=False, save_stats=False)
            else:
                ln_c = F.layer_norm(h[s:e].float(), (C,), ln_w32, ln_b32, eps).to(dt)
            m = F.linear(ln_c, w1_c, b1_c)
            F.silu(m, inplace=True)
            m2 = F.linear(m, w2_c, b2_c)
            torch.add(m2, x[s:e], out=out[s:e])

        ctx.save_for_backward(h, ln_w, ln_b, fc1_w, fc1_b, fc2_w, fc2_b)
        ctx.eps = float(eps)
        ctx.chunk_rows = int(chunk_rows)
        return out

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, grad_output):
        h, ln_w, ln_b, fc1_w, fc1_b, fc2_w, fc2_b = ctx.saved_tensors
        N, C = h.shape
        dt = h.dtype
        chunk_rows = ctx.chunk_rows
        eps = ctx.eps

        gout = grad_output.contiguous()
        go_dt = gout.to(dt) if gout.dtype != dt else gout

        need_h = ctx.needs_input_grad[0]
        need_x = ctx.needs_input_grad[1]
        need_lw = ln_w is not None and ctx.needs_input_grad[2]
        need_lb = ln_b is not None and ctx.needs_input_grad[3]
        need_w1 = ctx.needs_input_grad[5]
        need_b1 = fc1_b is not None and ctx.needs_input_grad[6]
        need_w2 = ctx.needs_input_grad[7]
        need_b2 = fc2_b is not None and ctx.needs_input_grad[8]

        gh = torch.empty_like(h) if need_h else None
        g_lw = torch.zeros_like(ln_w, dtype=torch.float32) if need_lw else None
        g_lb = torch.zeros_like(ln_b, dtype=torch.float32) if need_lb else None
        g_w1 = torch.zeros_like(fc1_w, dtype=torch.float32) if need_w1 else None
        g_b1 = torch.zeros_like(fc1_b, dtype=torch.float32) if need_b1 else None
        g_w2 = torch.zeros_like(fc2_w, dtype=torch.float32) if need_w2 else None
        g_b2 = torch.zeros_like(fc2_b, dtype=torch.float32) if need_b2 else None

        use_fast_ln = _FAST_LN and h.is_cuda and C <= _FAST_LN_MAX_C
        ln_w32 = None if use_fast_ln else (ln_w.float() if ln_w is not None else None)
        ln_b32 = None if use_fast_ln else (ln_b.float() if ln_b is not None else None)
        w1_c = fc1_w.to(dt)
        b1_c = fc1_b.to(dt) if fc1_b is not None else None
        w2_c = fc2_w.to(dt)

        for s in range(0, N, chunk_rows):
            e = min(s + chunk_rows, N)
            hs = h[s:e]
            if use_fast_ln:
                ln_c, mean, rstd = _fast_ln_fwd(hs, ln_w, ln_b, eps, fuse_silu=False, save_stats=True)
            else:
                hc32 = hs.float()
                ln32, mean, rstd = torch.ops.aten.native_layer_norm(hc32, (C,), ln_w32, ln_b32, eps)
                ln_c = ln32.to(dt)
            pre = F.linear(ln_c, w1_c, b1_c)
            go_c = go_dt[s:e]

            # d_act = go_c @ w2_c; 融合核原地把 pre -> act, d_act -> d_pre (零额外 [chunk,4C] 缓冲)
            d_act = torch.mm(go_c, w2_c)
            n_el = pre.numel()
            BLOCK = 1024
            _silu_act_and_bwd_inplace_kernel[(triton.cdiv(n_el, BLOCK),)](
                pre, d_act, n_el, BLOCK=BLOCK, num_warps=4
            )
            # 此时 pre 存 act, d_act 存 d_pre
            if need_w2:
                g_w2.add_(torch.mm(go_c.t(), pre))
            if need_b2:
                g_b2.add_(go_c.sum(dim=0, dtype=torch.float32))
            if need_w1:
                g_w1.add_(torch.mm(d_act.t(), ln_c))
            if need_b1:
                g_b1.add_(d_act.sum(dim=0, dtype=torch.float32))
            if need_h or need_lw or need_lb:
                d_ln = torch.mm(d_act, w1_c)
                if use_fast_ln:
                    _, d_lw, d_lb = _fast_ln_bwd(
                        d_ln, hs, ln_w, ln_b, mean, rstd, need_h, need_lw, need_lb,
                        fuse_silu=False, out_gx=gh[s:e] if need_h else None,
                    )
                else:
                    d_hc, d_lw, d_lb = torch.ops.aten.native_layer_norm_backward(
                        d_ln.float(), hc32, (C,), mean, rstd, ln_w32, ln_b32,
                        (need_h, need_lw, need_lb),
                    )
                    if need_h:
                        gh[s:e] = d_hc.to(h.dtype)
                if need_lw:
                    g_lw.add_(d_lw)
                if need_lb:
                    g_lb.add_(d_lb)

        return (
            gh,
            gout if need_x else None,
            g_lw.to(ln_w.dtype) if need_lw else None,
            g_lb.to(ln_b.dtype) if need_lb else None,
            None,
            g_w1.to(fc1_w.dtype) if need_w1 else None,
            g_b1.to(fc1_b.dtype) if need_b1 else None,
            g_w2.to(fc2_w.dtype) if need_w2 else None,
            g_b2.to(fc2_b.dtype) if need_b2 else None,
            None,
        )


def chunked_ln_mlp_residual(h: torch.Tensor, x: torch.Tensor, norm: torch.nn.LayerNorm,
                            fc1: torch.nn.Linear, fc2: torch.nn.Linear,
                            chunk_mb: int = 256) -> torch.Tensor:
    """分块重算 fc2(silu(fc1(LayerNorm32(h)))) + x, 零 [N,4C] 激活留存。"""
    return _ChunkedLNMLPResidualFn.apply(
        h, x, norm.weight, norm.bias, norm.eps,
        fc1.weight, fc1.bias, fc2.weight, fc2.bias, chunk_mb,
    )


# ── 1. Fused pack_children + mean skip ─────────────────────────────────────────
@triton.jit(do_not_specialize=['N_c'])
def _pack_mean_fwd_kernel(
    x_ptr,          # [N_c, C_in]
    flat_idx_ptr,   # [N_c] int32 = inverse * 8 + child_idx
    out_ptr,        # [N_p * 8, C_seg] where C_seg = C_in // G
    N_c,
    C_in: tl.constexpr,
    C_seg: tl.constexpr,
    G: tl.constexpr,
    BN: tl.constexpr,
    BC_SEG: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    rows = pid_n * BN + tl.arange(0, BN)
    rmask = rows < N_c
    fidx = tl.load(flat_idx_ptr + rows, mask=rmask, other=0).to(tl.int64)

    c_in_off = pid_c * (BC_SEG * G) + tl.arange(0, BC_SEG * G)
    in_mask = rmask[:, None] & (c_in_off[None, :] < C_in)
    x_blk = tl.load(x_ptr + rows[:, None].to(tl.int64) * C_in + c_in_off[None, :],
                    mask=in_mask, other=0.0).to(tl.float32)
    x_avg = tl.sum(tl.reshape(x_blk, (BN, BC_SEG, G)), axis=2) * (1.0 / G)

    c_seg_off = pid_c * BC_SEG + tl.arange(0, BC_SEG)
    out_mask = rmask[:, None] & (c_seg_off[None, :] < C_seg)
    tl.store(out_ptr + fidx[:, None] * C_seg + c_seg_off[None, :],
             x_avg.to(out_ptr.dtype.element_ty), mask=out_mask)


@triton.jit(do_not_specialize=['N_c'])
def _pack_mean_bwd_kernel(
    go_ptr,         # [N_p * 8, C_seg]
    flat_idx_ptr,   # [N_c] int32
    gx_ptr,         # [N_c, C_in]
    N_c,
    C_in: tl.constexpr,
    C_seg: tl.constexpr,
    G: tl.constexpr,
    BN: tl.constexpr,
    BC: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    rows = pid_n * BN + tl.arange(0, BN)
    rmask = rows < N_c
    fidx = tl.load(flat_idx_ptr + rows, mask=rmask, other=0).to(tl.int64)

    cols = pid_c * BC + tl.arange(0, BC)
    cmask = cols < C_in
    src_cols = cols // G
    g_val = tl.load(go_ptr + fidx[:, None] * C_seg + src_cols[None, :],
                    mask=rmask[:, None] & cmask[None, :], other=0.0).to(tl.float32) * (1.0 / G)
    tl.store(gx_ptr + rows[:, None].to(tl.int64) * C_in + cols[None, :],
             g_val.to(gx_ptr.dtype.element_ty), mask=rmask[:, None] & cmask[None, :])


class _PackMeanSkipFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, flat_idx, num_parents, out_channels):
        x_c = x.contiguous()
        fidx_c = flat_idx.contiguous()
        N_c, C_in = x_c.shape
        G = (C_in * 8) // out_channels
        C_seg = C_in // G
        out = torch.zeros((num_parents * 8, C_seg), device=x_c.device, dtype=x_c.dtype)
        BN = 32
        BC_SEG = min(64, triton.next_power_of_2(C_seg))
        while BC_SEG * G > 256 and BC_SEG > 1:
            BC_SEG //= 2
        grid = (triton.cdiv(N_c, BN), triton.cdiv(C_seg, BC_SEG))
        _pack_mean_fwd_kernel[grid](x_c, fidx_c, out, N_c, C_in, C_seg, G, BN, BC_SEG, num_warps=4)
        ctx.save_for_backward(fidx_c)
        ctx.C_in = C_in
        ctx.C_seg = C_seg
        ctx.G = G
        return out.view(num_parents, out_channels)

    @staticmethod
    def backward(ctx, grad_out):
        (fidx_c,) = ctx.saved_tensors
        N_c = fidx_c.shape[0]
        C_in, C_seg, G = ctx.C_in, ctx.C_seg, ctx.G
        go_c = grad_out.contiguous().view(-1, C_seg)
        gx = torch.empty((N_c, C_in), device=go_c.device, dtype=go_c.dtype)
        BN = 32
        BC = min(128, triton.next_power_of_2(C_in))
        grid = (triton.cdiv(N_c, BN), triton.cdiv(C_in, BC))
        _pack_mean_bwd_kernel[grid](go_c, fidx_c, gx, N_c, C_in, C_seg, G, BN, BC, num_warps=4)
        return gx, None, None, None
