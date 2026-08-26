"""LS-MobileNet: MobileNetV2 with LSConv in place of the 3x3 depthwise conv.

MobileNetV2's inverted residual is expand -> 3x3 depthwise -> project. The
depthwise conv is the only spatially-aware operation in the block, and it is
deliberately tiny, which is exactly the "see small, focus small" limitation
LSConv targets. So::

    1x1 expand -> [3x3 DW] -> 1x1 project          (MobileNetV2)
    1x1 expand -> [LSConv] -> 1x1 project          (LS-MobileNet)

One wrinkle the diagram in the slides glosses over: LSConv is stride-1 by
construction. For the stride-2 blocks we keep a 3x3 depthwise conv to do the
downsampling and run LSConv before it, so the block still halves the resolution
while gaining the large-kernel context. Stride-1 blocks use LSConv alone.

Both backbones here feed the same YOLOv8 C2f head, so any mAP difference is
attributable to the backbone rather than to the detector.
"""

import torch
import torch.nn as nn

from .lsconv import LSConv


def _make_divisible(v, divisor=8, min_value=None):
    """Round channel counts to a multiple of 8 (standard MobileNet helper)."""
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:  # never drop more than 10%
        new_v += divisor
    return new_v


class ConvBNReLU(nn.Sequential):
    def __init__(self, c1, c2, k=3, s=1, groups=1):
        super().__init__(
            nn.Conv2d(c1, c2, k, s, (k - 1) // 2, groups=groups, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU6(inplace=True),
        )


class InvertedResidual(nn.Module):
    """Stock MobileNetV2 inverted residual (the baseline)."""

    def __init__(self, c1, c2, stride, expand_ratio):
        super().__init__()
        assert stride in (1, 2)
        self.stride = stride
        hidden = int(round(c1 * expand_ratio))
        self.use_res = stride == 1 and c1 == c2

        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNReLU(c1, hidden, k=1))
        layers += [
            ConvBNReLU(hidden, hidden, k=3, s=stride, groups=hidden),  # depthwise
            nn.Conv2d(hidden, c2, 1, 1, 0, bias=False),                # project
            nn.BatchNorm2d(c2),
        ]
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.conv(x) if self.use_res else self.conv(x)


class LSInvertedResidual(nn.Module):
    """Inverted residual with the 3x3 depthwise replaced by LSConv."""

    def __init__(self, c1, c2, stride, expand_ratio):
        super().__init__()
        assert stride in (1, 2)
        self.stride = stride
        hidden = int(round(c1 * expand_ratio))
        self.use_res = stride == 1 and c1 == c2

        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNReLU(c1, hidden, k=1))

        # LSConv needs hidden % groups == 0 (groups=8 upstream) and hidden//2
        # channels internally, so fall back to a plain depthwise conv on the
        # very narrow early blocks where that does not hold.
        if hidden % 16 == 0:
            layers.append(LSConv(hidden))
            layers.append(nn.BatchNorm2d(hidden))
            layers.append(nn.ReLU6(inplace=True))
            if stride == 2:
                # LSConv is stride-1; keep a depthwise conv for downsampling.
                layers.append(ConvBNReLU(hidden, hidden, k=3, s=2, groups=hidden))
        else:
            layers.append(ConvBNReLU(hidden, hidden, k=3, s=stride, groups=hidden))

        layers += [
            nn.Conv2d(hidden, c2, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c2),
        ]
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.conv(x) if self.use_res else self.conv(x)


class MobileNetV2Backbone(nn.Module):
    """MobileNetV2 feature extractor emitting P3/P4/P5 for a YOLOv8 head.

    `use_lsconv=True` gives LS-MobileNet.

    Following the report, the two variants do *not* use the same stage layout:

      * baseline    -> `SETTINGS`, standard full-scale MobileNetV2.
      * LS-MobileNet -> `LS_SETTINGS`, a streamlined backbone with fewer repeats
        and smaller expansion ratios.

    That asymmetry is deliberate. LSConv is more expensive per call than a 3x3
    depthwise conv, so swapping it in one-for-one would leave the variant with a
    large compute advantage and any mAP gain would be unattributable. Trimming
    depth and expansion buys most of that cost back, so the comparison reflects
    the operator rather than a bigger network.
    """

    # t (expand), c (out), n (repeats), s (stride)
    SETTINGS = [
        (1, 16, 1, 1),
        (6, 24, 2, 2),   # P2
        (6, 32, 3, 2),   # P3  <- output
        (6, 64, 4, 2),   # P4
        (6, 96, 3, 1),   # P4  <- output
        (6, 160, 3, 2),  # P5
        (6, 320, 1, 1),  # P5  <- output
    ]

    # Streamlined variant used with LSConv: one fewer block in the deep stages
    # and expansion cut from 6 to 4 where the feature maps are widest, which is
    # where the extra cost of LSConv would otherwise concentrate.
    LS_SETTINGS = [
        (1, 16, 1, 1),
        (6, 24, 2, 2),   # P2
        (6, 32, 3, 2),   # P3  <- output
        (4, 64, 3, 2),   # P4   (was n=4, t=6)
        (4, 96, 3, 1),   # P4  <- output
        (4, 160, 3, 2),  # P5
        (4, 320, 1, 1),  # P5  <- output
    ]

    def __init__(self, width_mult=1.0, use_lsconv=False, out_indices=(2, 4, 6)):
        super().__init__()
        block = LSInvertedResidual if use_lsconv else InvertedResidual
        self.settings = self.LS_SETTINGS if use_lsconv else self.SETTINGS
        self.out_indices = out_indices

        in_c = _make_divisible(32 * width_mult)
        self.stem = ConvBNReLU(3, in_c, k=3, s=2)

        self.stages = nn.ModuleList()
        for t, c, n, s in self.settings:
            out_c = _make_divisible(c * width_mult)
            stage = []
            for i in range(n):
                stage.append(block(in_c, out_c, s if i == 0 else 1, t))
                in_c = out_c
            self.stages.append(nn.Sequential(*stage))

        self.out_channels = [
            _make_divisible(self.settings[i][1] * width_mult) for i in out_indices
        ]

    def forward(self, x):
        x = self.stem(x)
        feats = []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i in self.out_indices:
                feats.append(x)
        return feats  # [P3, P4, P5]


# --------------------------------------------------------------------------- #
# Ultralytics glue
# --------------------------------------------------------------------------- #
class MobileNetV2Stem(nn.Module):
    """Wraps the backbone so it can be referenced from a YOLOv8 YAML.

    Emits the three feature maps as a list in one shot; the YAML then uses
    Ultralytics' built-in `Index` module to pull out P3/P4/P5. `Index` is used
    rather than a custom picker because `parse_model` special-cases it to take
    its output channel count from the YAML args, which is what keeps the head's
    channel bookkeeping correct.

    Note the signature takes no `c1`: unrecognised modules receive their YAML
    args verbatim, so these are exactly the args written in the config.
    """

    def __init__(self, width_mult=1.0, use_lsconv=False):
        super().__init__()
        self.body = MobileNetV2Backbone(width_mult=width_mult, use_lsconv=use_lsconv)
        self.out_channels = self.body.out_channels

    def forward(self, x):
        return self.body(x)


def register_backbone_modules():
    """Make `MobileNetV2Stem` visible to Ultralytics' YAML parser.

    `parse_model` resolves module names with `globals()[m]` evaluated inside
    `ultralytics.nn.tasks`, so the class has to live in that module's namespace.
    Must be called before building a model from one of our configs.
    """
    import ultralytics.nn.tasks as tasks

    tasks.__dict__["MobileNetV2Stem"] = MobileNetV2Stem


if __name__ == "__main__":
    for use_ls in (False, True):
        net = MobileNetV2Backbone(use_lsconv=use_ls)
        outs = net(torch.randn(1, 3, 256, 256))
        name = "LS-MobileNet" if use_ls else "MobileNetV2"
        params = sum(p.numel() for p in net.parameters()) / 1e6
        print(f"{name:14s} params={params:.2f}M  feats={[tuple(o.shape) for o in outs]}")
