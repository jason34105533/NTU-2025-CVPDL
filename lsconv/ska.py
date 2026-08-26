"""Small Kernel Aggregation (SKA).

The Triton kernels in this file are vendored verbatim from the official LSNet
release (THU-MIG/lsnet, `model/ska.py`, CVPR 2025) so that our experiments use
the authors' own operator rather than a re-derivation.

We add two things on top of the original file:

1. `import triton` is made optional. The upstream file imports Triton at module
   scope, which makes the whole package unimportable on machines without a CUDA
   toolchain (e.g. laptops, Windows, Apple silicon).
2. `ska_fallback`, a pure-PyTorch implementation with identical semantics.

Why (2) matters: Ultralytics runs a CPU forward pass ("warm-up") while it builds
the model and computes strides. The Triton kernel is CUDA-only, so that warm-up
crashes before training ever starts. `SKA.forward` therefore dispatches to the
Triton kernel only when it is genuinely usable (CUDA tensor + Triton installed)
and falls back to the PyTorch path otherwise. Training still runs the fast
kernel on GPU; only the warm-up and any CPU/MPS debugging use the fallback.

Weight layout (matches the upstream kernel):
    x: (N, C, H, W)
    w: (N, C_w, ks*ks, H, W)      with C_w = C // groups
    output[n, c, h, w] = sum_{kh,kw} x[n, c, h-pad+kh, w-pad+kw]
                                     * w[n, c % C_w, kh*ks+kw, h, w]
i.e. a *dynamic* depthwise convolution whose ks x ks kernel is predicted per
spatial location by LKP, and shared across every `groups`-th channel.
"""

import math

import torch
from torch.autograd import Function
from torch.amp import custom_fwd, custom_bwd

try:  # Triton is CUDA-only; keep the package importable without it.
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - exercised on CPU-only machines
    triton = None
    tl = None
    HAS_TRITON = False


# --------------------------------------------------------------------------- #
# Pure-PyTorch reference / fallback
# --------------------------------------------------------------------------- #
def ska_fallback(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Triton-free SKA with the same semantics as the CUDA kernel.

    Implemented with `unfold`, so it is differentiable and device agnostic at
    the cost of materialising the (N, C, ks*ks, H, W) neighbourhood tensor.
    """
    n, c, h, width = x.shape
    ks2 = w.shape[2]
    ks = int(math.sqrt(ks2))
    pad = (ks - 1) // 2

    # (N, C*ks*ks, H*W) -> (N, C, ks*ks, H, W)
    patches = torch.nn.functional.unfold(x, kernel_size=ks, padding=pad)
    patches = patches.view(n, c, ks2, h, width)

    # Channel c reads weight channel `c % C_w` (see the kernel's `ci % wc`).
    c_w = w.shape[1]
    idx = torch.arange(c, device=x.device) % c_w
    w = w[:, idx]  # (N, C, ks*ks, H, W)

    return (patches * w).sum(dim=2)


# --------------------------------------------------------------------------- #
# Triton kernels (upstream, unmodified)
# --------------------------------------------------------------------------- #
if HAS_TRITON:

    def _grid(numel: int, bs: int) -> tuple:
        return (triton.cdiv(numel, bs),)

    @triton.jit
    def _idx(i, n: int, c: int, h: int, w: int):
        ni = i // (c * h * w)
        ci = (i // (h * w)) % c
        hi = (i // w) % h
        wi = i % w
        m = i < (n * c * h * w)
        return ni, ci, hi, wi, m

    @triton.jit
    def ska_fwd(
        x_ptr, w_ptr, o_ptr,
        n, ic, h, w, ks, pad, wc,
        BS: tl.constexpr,
        CT: tl.constexpr, AT: tl.constexpr
    ):
        pid = tl.program_id(0)
        start = pid * BS
        offs = start + tl.arange(0, BS)

        ni, ci, hi, wi, m = _idx(offs, n, ic, h, w)
        val = tl.zeros((BS,), dtype=AT)

        for kh in range(ks):
            hin = hi - pad + kh
            hb = (hin >= 0) & (hin < h)
            for kw in range(ks):
                win = wi - pad + kw
                b = hb & (win >= 0) & (win < w)

                x_off = ((ni * ic + ci) * h + hin) * w + win
                w_off = ((ni * wc + ci % wc) * ks * ks + (kh * ks + kw)) * h * w + hi * w + wi

                x_val = tl.load(x_ptr + x_off, mask=m & b, other=0.0).to(CT)
                w_val = tl.load(w_ptr + w_off, mask=m, other=0.0).to(CT)
                val += tl.where(b & m, x_val * w_val, 0.0).to(AT)

        tl.store(o_ptr + offs, val.to(CT), mask=m)

    @triton.jit
    def ska_bwd_x(
        go_ptr, w_ptr, gi_ptr,
        n, ic, h, w, ks, pad, wc,
        BS: tl.constexpr,
        CT: tl.constexpr, AT: tl.constexpr
    ):
        pid = tl.program_id(0)
        start = pid * BS
        offs = start + tl.arange(0, BS)

        ni, ci, hi, wi, m = _idx(offs, n, ic, h, w)
        val = tl.zeros((BS,), dtype=AT)

        for kh in range(ks):
            ho = hi + pad - kh
            hb = (ho >= 0) & (ho < h)
            for kw in range(ks):
                wo = wi + pad - kw
                b = hb & (wo >= 0) & (wo < w)

                go_off = ((ni * ic + ci) * h + ho) * w + wo
                w_off = ((ni * wc + ci % wc) * ks * ks + (kh * ks + kw)) * h * w + ho * w + wo

                go_val = tl.load(go_ptr + go_off, mask=m & b, other=0.0).to(CT)
                w_val = tl.load(w_ptr + w_off, mask=m, other=0.0).to(CT)
                val += tl.where(b & m, go_val * w_val, 0.0).to(AT)

        tl.store(gi_ptr + offs, val.to(CT), mask=m)

    @triton.jit
    def ska_bwd_w(
        go_ptr, x_ptr, gw_ptr,
        n, wc, h, w, ic, ks, pad,
        BS: tl.constexpr,
        CT: tl.constexpr, AT: tl.constexpr
    ):
        pid = tl.program_id(0)
        start = pid * BS
        offs = start + tl.arange(0, BS)

        ni, ci, hi, wi, m = _idx(offs, n, wc, h, w)

        for kh in range(ks):
            hin = hi - pad + kh
            hb = (hin >= 0) & (hin < h)
            for kw in range(ks):
                win = wi - pad + kw
                b = hb & (win >= 0) & (win < w)
                w_off = ((ni * wc + ci) * ks * ks + (kh * ks + kw)) * h * w + hi * w + wi

                val = tl.zeros((BS,), dtype=AT)
                steps = (ic - ci + wc - 1) // wc
                for s in range(tl.max(steps, axis=0)):
                    cc = ci + s * wc
                    cm = (cc < ic) & m & b

                    x_off = ((ni * ic + cc) * h + hin) * w + win
                    go_off = ((ni * ic + cc) * h + hi) * w + wi

                    x_val = tl.load(x_ptr + x_off, mask=cm, other=0.0).to(CT)
                    go_val = tl.load(go_ptr + go_off, mask=cm, other=0.0).to(CT)
                    val += tl.where(cm, x_val * go_val, 0.0).to(AT)

                tl.store(gw_ptr + w_off, val.to(CT), mask=m)

    class SkaFn(Function):
        @staticmethod
        @custom_fwd(device_type='cuda')
        def forward(ctx, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            ks = int(math.sqrt(w.shape[2]))
            pad = (ks - 1) // 2
            ctx.ks, ctx.pad = ks, pad
            n, ic, h, width = x.shape
            wc = w.shape[1]
            o = torch.empty(n, ic, h, width, device=x.device, dtype=x.dtype)
            numel = o.numel()

            x = x.contiguous()
            w = w.contiguous()

            grid = lambda meta: _grid(numel, meta["BS"])

            ct = tl.float16 if x.dtype == torch.float16 else (tl.float32 if x.dtype == torch.float32 else tl.float64)
            at = tl.float32 if x.dtype == torch.float16 else ct

            ska_fwd[grid](x, w, o, n, ic, h, width, ks, pad, wc, BS=1024, CT=ct, AT=at)

            ctx.save_for_backward(x, w)
            ctx.ct, ctx.at = ct, at
            return o

        @staticmethod
        @custom_bwd(device_type='cuda')
        def backward(ctx, go: torch.Tensor) -> tuple:
            ks, pad = ctx.ks, ctx.pad
            x, w = ctx.saved_tensors
            n, ic, h, width = x.shape
            wc = w.shape[1]

            go = go.contiguous()
            gx = gw = None
            ct, at = ctx.ct, ctx.at

            if ctx.needs_input_grad[0]:
                gx = torch.empty_like(x)
                numel = gx.numel()
                ska_bwd_x[lambda meta: _grid(numel, meta["BS"])](go, w, gx, n, ic, h, width, ks, pad, wc, BS=1024, CT=ct, AT=at)

            if ctx.needs_input_grad[1]:
                gw = torch.empty_like(w)
                numel = gw.numel() // w.shape[2]
                ska_bwd_w[lambda meta: _grid(numel, meta["BS"])](go, x, gw, n, wc, h, width, ic, ks, pad, BS=1024, CT=ct, AT=at)

            return gx, gw, None, None


# --------------------------------------------------------------------------- #
# Dispatching module
# --------------------------------------------------------------------------- #
class SKA(torch.nn.Module):
    """Small Kernel Aggregation.

    Uses the upstream Triton kernel when the tensors are on CUDA and Triton is
    importable; otherwise transparently uses `ska_fallback`.

    Set ``force_fallback=True`` to always take the PyTorch path (useful when
    checking that the two implementations agree).
    """

    def __init__(self, force_fallback: bool = False):
        super().__init__()
        self.force_fallback = force_fallback

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if self.force_fallback or not HAS_TRITON or not x.is_cuda:
            return ska_fallback(x, w)
        return SkaFn.apply(x, w)  # type: ignore[attr-defined]

    def extra_repr(self) -> str:
        return f"triton={'available' if HAS_TRITON else 'unavailable'}"
