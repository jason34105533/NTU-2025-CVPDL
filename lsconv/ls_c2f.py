"""LS-C2f: putting LSConv inside the YOLOv8 C2f bottleneck.

A stock YOLOv8 `Bottleneck` is::

    x -> Conv(c1, c_, 3x3) -> Conv(c_, c2, 3x3) -> (+x if shortcut)
         ^ cv1                ^ cv2

Both convs are 3x3, so the block only ever "sees small". We replace **cv2**
with a sequential `LSConv -> Conv3x3`::

    x -> Conv(c1, c_, 3x3) -> [ LSConv(c_) -> Conv(c_, c2, 3x3) ] -> (+x)

The trailing 3x3 conv is not decoration: LSConv is channel-preserving, so
something still has to map c_ -> c2. Keeping a real 3x3 there also means the
block's output stage is unchanged and the only new capability is LSConv's
large-kernel context.

We patch the modules of an already-built model rather than editing Ultralytics'
source or shipping a custom YAML. That keeps the baseline and the variant on
literally the same code path — the only difference is this substitution.
"""

from typing import Optional

import torch.nn as nn

from .lsconv import LSConv


def _ultralytics_blocks():
    """Import Ultralytics lazily so this package is usable without it."""
    from ultralytics.nn.modules import C2f, Conv, Bottleneck
    return C2f, Conv, Bottleneck


class LSBottleneck(nn.Module):
    """A YOLOv8 Bottleneck whose second 3x3 conv is preceded by LSConv.

    Built to be a drop-in replacement: same constructor signature and same
    forward semantics as `ultralytics.nn.modules.Bottleneck`.
    """

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        _, Conv, _ = _ultralytics_blocks()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = nn.Sequential(
            LSConv(c_),
            Conv(c_, c2, k[1], 1, g=g),
        )
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


def convert_c2f_to_lsc2f(model: nn.Module, verbose: bool = True) -> int:
    """Replace every `Bottleneck.cv2` inside every `C2f` with `LSConv -> Conv3x3`.

    Operates in place on a *built* model and returns how many bottlenecks were
    converted. Weights of `cv1` and of the trailing 3x3 are preserved, so this
    can be applied on top of pretrained weights as well as a fresh model.
    """
    C2f, Conv, Bottleneck = _ultralytics_blocks()
    n_converted = 0

    for module in model.modules():
        if not isinstance(module, C2f):
            continue
        for bottleneck in module.m:
            if not isinstance(bottleneck, Bottleneck):
                continue
            old_cv2 = bottleneck.cv2
            if isinstance(old_cv2, nn.Sequential):
                continue  # already converted
            c_ = old_cv2.conv.in_channels
            device = old_cv2.conv.weight.device
            dtype = old_cv2.conv.weight.dtype
            bottleneck.cv2 = nn.Sequential(
                LSConv(c_),
                old_cv2,  # keep the original 3x3 (and its weights)
            ).to(device=device, dtype=dtype)
            n_converted += 1

    if verbose:
        print(f"[LS-C2f] converted {n_converted} bottleneck(s) to LSConv -> Conv3x3")
    return n_converted


def build_lsc2f_trainer(overrides: Optional[dict] = None):
    """Return a `DetectionTrainer` subclass that builds the LS-C2f model.

    Why a trainer subclass instead of `model.train()`?

    `YOLO.train()` re-instantiates the model from its YAML at the start of the
    run, which silently throws away any module surgery done beforehand. The
    trainer's `get_model` hook is the point where the model is created inside
    the training run, so patching there is the only way the substitution
    survives to the first optimisation step.
    """
    from ultralytics.models.yolo.detect import DetectionTrainer

    class LSC2fDetectionTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            convert_c2f_to_lsc2f(model, verbose=verbose)
            return model

    return LSC2fDetectionTrainer(overrides=overrides or {})
