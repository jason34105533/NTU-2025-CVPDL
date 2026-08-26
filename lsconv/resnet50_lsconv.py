"""Phase 1: ResNet50 + LSConv as a Faster R-CNN backbone.

This is the first experiment we ran, before moving to YOLOv8. It exists because
our original task (real/fake face classification) turned out to be far too easy
to be informative — ResNet50 reached ~96% accuracy within two or three epochs,
so a backbone change made no measurable difference. We switched to object
detection and compared mAP instead, which is what the rest of this repo does.

The substitution here mirrors the paper's own ResNet ablation: inside each
`Bottleneck`, the 3x3 conv (`conv2`) is the only one with spatial extent, so
that is where LSConv goes. LSConv is channel-preserving and stride-1, so:

  * stride-1 blocks:  conv2 -> LSConv(width) then the original 3x3
  * stride-2 blocks:  the original 3x3 keeps the downsampling; LSConv runs
                      before it, at the higher input resolution.

Kept for the record. The headline results come from `ls_c2f.py` and
`ls_mobilenet.py`.
"""

import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign

from .lsconv import LSConv


class ResNet50Backbone(nn.Module):
    """ResNet50 truncated after layer4, optionally with LSConv in every block.

    Returns an OrderedDict-like `{'0': feature_map}` because that is what
    `MultiScaleRoIAlign(featmap_names=['0'])` expects.
    """

    def __init__(self, use_lsconv: bool = True, pretrained: bool = True):
        super().__init__()
        weights = torchvision.models.ResNet50_Weights.DEFAULT if pretrained else None
        net = torchvision.models.resnet50(weights=weights)

        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2 = net.layer1, net.layer2
        self.layer3, self.layer4 = net.layer3, net.layer4

        # FasterRCNN reads this to size the RPN head.
        self.out_channels = 2048

        if use_lsconv:
            self.n_lsconv = inject_lsconv_into_resnet(self)
        else:
            self.n_lsconv = 0

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return {"0": x}


def inject_lsconv_into_resnet(module: nn.Module, verbose: bool = True) -> int:
    """Prefix every torchvision ResNet `Bottleneck.conv2` with an LSConv."""
    from torchvision.models.resnet import Bottleneck as TVBottleneck

    n = 0
    for m in module.modules():
        if not isinstance(m, TVBottleneck):
            continue
        if isinstance(m.conv2, nn.Sequential):
            continue  # already injected
        width = m.conv2.in_channels
        m.conv2 = nn.Sequential(LSConv(width), m.conv2)
        n += 1

    if verbose:
        print(f"[ResNet50-LSConv] injected LSConv into {n} bottleneck(s)")
    return n


def get_custom_resnet50_model(num_classes: int, use_lsconv: bool = True,
                              pretrained: bool = True) -> FasterRCNN:
    """Faster R-CNN on top of the (LSConv-)ResNet50 backbone."""
    # 1. Instantiate our custom LSConv backbone
    backbone = ResNet50Backbone(use_lsconv=use_lsconv, pretrained=pretrained)

    # 2. Define the RPN anchor generator
    #    ResNet50 layer4 downsamples 32x, so we run a single feature map with
    #    a full spread of anchor sizes rather than one size per FPN level.
    anchor_generator = AnchorGenerator(
        sizes=((32, 64, 128, 256, 512),),
        aspect_ratios=((0.5, 1.0, 2.0),),
    )

    # 3. Define ROI Align
    #    featmap_names=['0'] matches the key returned by backbone.forward()
    roi_pooler = MultiScaleRoIAlign(
        featmap_names=["0"],
        output_size=7,
        sampling_ratio=2,
    )

    # 4. Create Faster R-CNN
    model = FasterRCNN(
        backbone,
        num_classes=num_classes,
        rpn_anchor_generator=anchor_generator,
        box_roi_pool=roi_pooler,
    )
    return model


if __name__ == "__main__":
    model = get_custom_resnet50_model(num_classes=2, pretrained=False)
    model.eval()
    with torch.no_grad():
        out = model([torch.randn(3, 320, 320)])
    print("boxes:", out[0]["boxes"].shape, "scores:", out[0]["scores"].shape)
