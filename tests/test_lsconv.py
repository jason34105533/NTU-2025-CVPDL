"""Checks on the LSConv transplant.

Run with:  python -m pytest tests/ -v      (or just `python tests/test_lsconv.py`)

The point of these is narrow but important: our fallback SKA is the operator that
actually runs during Ultralytics' CPU warm-up, and on any machine without a CUDA
toolchain it is the operator that runs for the *entire* experiment. If it does
not compute what the Triton kernel computes, every number in the report is
measuring the wrong thing.
"""

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lsconv import LSConv, ska_fallback  # noqa: E402
from lsconv.ska import HAS_TRITON  # noqa: E402


def test_ska_fallback_matches_explicit_convolution():
    """SKA with a spatially-constant weight == a plain depthwise convolution.

    If the per-pixel kernel is the same everywhere, SKA degenerates to an
    ordinary depthwise conv, which we can compute independently with conv2d.
    Any disagreement means our indexing (in particular the `c % C_w` channel
    sharing) is wrong.
    """
    torch.manual_seed(0)
    n, c, h, w, ks, groups = 2, 16, 9, 9, 3, 8
    c_w = c // groups

    x = torch.randn(n, c, h, w, dtype=torch.float64)
    kernel = torch.randn(c_w, ks * ks, dtype=torch.float64)

    # Broadcast the same kernel to every spatial position and every image.
    weight = kernel.view(1, c_w, ks * ks, 1, 1).expand(n, c_w, ks * ks, h, w)
    got = ska_fallback(x, weight.contiguous())

    # Independent reference: depthwise conv, channel c using kernel c % c_w.
    idx = torch.arange(c) % c_w
    dw = kernel[idx].view(c, 1, ks, ks)
    want = F.conv2d(x, dw, padding=(ks - 1) // 2, groups=c)

    assert torch.allclose(got, want, atol=1e-10), (got - want).abs().max()


def test_ska_fallback_respects_zero_padding():
    """Border pixels must see zeros outside the image, not wrapped values."""
    torch.manual_seed(0)
    x = torch.ones(1, 8, 5, 5, dtype=torch.float64)
    w = torch.ones(1, 1, 9, 5, 5, dtype=torch.float64)
    out = ska_fallback(x, w)
    # A 3x3 sum of ones: 4 at the corners, 6 on the edges, 9 in the interior.
    assert out[0, 0, 0, 0] == 4
    assert out[0, 0, 0, 2] == 6
    assert out[0, 0, 2, 2] == 9


def test_lsconv_is_shape_preserving():
    """The property every integration in this repo depends on."""
    for dim in (16, 32, 64, 128, 256):
        x = torch.randn(2, dim, 16, 16)
        y = LSConv(dim)(x)
        assert y.shape == x.shape, (dim, y.shape)


def test_lsconv_gradients_reach_every_parameter():
    m = LSConv(64)
    y = m(torch.randn(2, 64, 16, 16))
    y.sum().backward()
    missing = [n for n, p in m.named_parameters() if p.grad is None]
    assert not missing, missing


def test_lsconv_has_a_real_residual_path():
    """Silencing the SKA branch must leave the input passing through untouched.

    LSConv is `bn(ska(x, lkp(x))) + x`. Zeroing the branch BN's affine
    parameters makes that term identically zero, so the output must equal the
    input exactly. This pins down the residual without assuming anything about
    the relative scale of the two paths at initialisation.
    """
    m = LSConv(32).eval()
    with torch.no_grad():
        m.bn.weight.zero_()
        m.bn.bias.zero_()
        x = torch.randn(1, 32, 12, 12)
        y = m(x)
    assert torch.allclose(y, x, atol=1e-6), (y - x).abs().max()


def test_triton_and_fallback_agree():
    """Only meaningful on a CUDA box with Triton; skipped otherwise."""
    if not (HAS_TRITON and torch.cuda.is_available()):
        print("  (skipped: no CUDA/Triton)")
        return
    from lsconv.ska import SkaFn

    torch.manual_seed(0)
    n, c, h, w, groups = 2, 32, 13, 11, 8
    x = torch.randn(n, c, h, w, device="cuda")
    weight = torch.randn(n, c // groups, 9, h, w, device="cuda")

    got = SkaFn.apply(x, weight)
    want = ska_fallback(x, weight)
    assert torch.allclose(got, want, atol=1e-4), (got - want).abs().max()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
