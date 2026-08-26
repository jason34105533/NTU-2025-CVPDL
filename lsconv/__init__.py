"""LSConv transplant experiments.

Can Large-Small Convolution improve existing backbones? This package puts the
LSConv operator from LSNet (CVPR 2025) into two established detection backbones
and measures the difference:

    ls_c2f          YOLOv8's C2f bottleneck        -> LS-C2f
    ls_mobilenet    MobileNetV2's depthwise conv   -> LS-MobileNet
    resnet50_lsconv ResNet50 + Faster R-CNN        (phase-1 experiment)

`lsconv.py` and the Triton kernels in `ska.py` are vendored from the official
LSNet release so the operator under test is the authors' own.
"""

from .lsconv import LSConv, LKP, Conv2d_BN
from .ska import SKA, ska_fallback, HAS_TRITON

__all__ = [
    "LSConv",
    "LKP",
    "Conv2d_BN",
    "SKA",
    "ska_fallback",
    "HAS_TRITON",
]
