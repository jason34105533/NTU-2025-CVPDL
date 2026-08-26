# Can Large-Small Convolution Improve Existing Backbones?

**NTU 2025 CVPDL — Final Project, Group 14**
朱誼學 (111062332) · 余承祐 (111062233) · 林威盛 (111062201) · 余則緯 (114164516)

Transplanting **LSConv** from [LSNet: *See Large, Focus Small*](https://arxiv.org/abs/2503.23135)
(CVPR 2025) into **YOLOv8** and **MobileNetV2**, to find out whether the operator
carries its own weight or whether LSNet's results come from the architecture
built around it.

---

## The question

LSNet reports strong numbers, but it only ever evaluates LSConv **inside its own
network**. That confounds two things: the operator, and everything else the
authors designed around it. The only way to separate them is to drop LSConv into
backbones it was not designed for and hold everything else fixed.

So we did that twice, each against a matched baseline:

| Host | Layer replaced | Variant |
|---|---|---|
| YOLOv8n | 2nd 3x3 conv of the C2f `Bottleneck` | **LS-C2f** |
| MobileNetV2 | 3x3 depthwise conv of the inverted residual | **LS-MobileNet** |

## Results

mAP50-95, four detection datasets, AdamW, trained from scratch, matched schedules.

**LSConv inside the YOLOv8 C2f bottleneck**

| Dataset | YOLOv8 | LS-C2f | Δ |
|---|---|---|---|
| Swine / pig detection (HW1) | 0.816 | **0.818** | +0.002 |
| Drone-based, long-tailed (HW2) | 0.271 | **0.276** | +0.005 |
| Underwater (Aquarium) | 0.356 | **0.360** | +0.004 |
| WiderPerson | 0.229 | **0.231** | +0.002 |

**LSConv inside the MobileNetV2 backbone** (both feed the same YOLOv8s C2f head)

| Dataset | MobileNetV2 | LS-MobileNet | Δ |
|---|---|---|---|
| Swine / pig detection (HW1) | 0.632 | **0.643** | +0.011 |
| Drone-based, long-tailed (HW2) | 0.129 | **0.159** | **+0.030** |
| Underwater (Aquarium) | 0.150 | **0.157** | +0.007 |
| WiderPerson | 0.063 | **0.073** | +0.010 |

### What this says

**LSConv does carry its own weight** — the gains transfer to backbones its
authors did not design, so LSNet's results are not purely an architectural
artifact.

**But the effect is strongly conditional.** The gain is roughly inversely
proportional to how much global context the host already has. YOLOv8's neck
already fuses multiple scales and the C2f block's other conv is untouched, so
LSConv recovers only a fraction of a point. MobileNetV2 has no FPN-style neck and
its 3x3 depthwise conv is genuinely its only source of spatial context — there,
LSConv adds a capability the architecture previously lacked, and the long-tailed
drone dataset gains **+23% relative**. That conditionality is invisible in the
original paper, where LSConv is only ever measured inside a network built for it.

**Caveat:** single runs per cell, not averaged over seeds. The LS-C2f margins sit
close to expected run-to-run variance; what makes the trend credible is that all
eight comparisons point the same way, not any individual number.

---

## Repository layout

```
lsconv/
  ska.py             SKA. Triton kernels vendored from THU-MIG/lsnet,
                     plus our pure-PyTorch fallback and the dispatch logic.
  lsconv.py          Conv2d_BN, LKP, LSConv — vendored from THU-MIG/lsnet.
  ls_c2f.py          LS-C2f: the C2f bottleneck surgery + the custom trainer.
  ls_mobilenet.py    LS-MobileNet backbone and its Ultralytics glue.
  resnet50_lsconv.py Phase-1 experiment: ResNet50 + LSConv under Faster R-CNN.
configs/
  yolov8s-mobilenetv2.yaml   baseline backbone + YOLOv8s head
  yolov8s-lsmobilenet.yaml   identical but for one flag on layer 0
notebooks/
  LSConv_YOLOv8.ipynb        the walkthrough: operator, both transplants, results
tests/test_lsconv.py         correctness checks on the fallback SKA
train.py                     one CLI for all four arms
Report.pdf, LSConv_as_backbone_slide.pdf
```

**Attribution:** `lsconv/lsconv.py` and the Triton kernels in `lsconv/ska.py` are
vendored from the official [LSNet release](https://github.com/THU-MIG/lsnet) so
the operator under test is the authors' own, not our reading of the paper. Our
own contributions are the fallback SKA, both integrations, the configs and the
evaluation.

## Setup

```bash
pip install -r requirements.txt
python tests/test_lsconv.py     # 6/6 should pass
```

Triton is optional and CUDA-only. Without it, `lsconv/ska.py` falls back to a
pure-PyTorch SKA, so everything runs on CPU, MPS and Windows as well.

## Running

```bash
python train.py --variant yolov8       --data pig.yaml --epochs 50
python train.py --variant ls-c2f       --data pig.yaml --epochs 50
python train.py --variant mobilenet    --data pig.yaml --epochs 50
python train.py --variant ls-mobilenet --data pig.yaml --epochs 50
```

Keep `--epochs`, `--imgsz`, `--batch` and `--seed` identical across any pair you
compare — the margins are small enough that an unmatched schedule will swamp them.

---

## Notes on the implementation

**LSConv is channel- and resolution-preserving** (`(N,C,H,W) -> (N,C,H,W)`).
Unlike `Conv2d(c1, c2, 3)` it cannot change channel count, which drives every
integration decision here — each host block needs a projection beside it:

- *LS-C2f*: `cv2` becomes `nn.Sequential(LSConv(c_), Conv(c_, c2, 3))`. The
  trailing 3x3 is load-bearing, not cosmetic — something has to map `c_ -> c2`.
- *LS-MobileNet*: LSConv is also stride-1, so stride-2 blocks keep a depthwise
  conv for downsampling and run LSConv before it.

**The LS-MobileNet backbone is deliberately streamlined** (fewer blocks, smaller
expansion ratios in the deep stages). LSConv costs more than a 3x3 depthwise, so
a one-for-one swap would hand the variant a large compute advantage and make any
mAP gain unattributable. As built: 21.2 vs 33.3 GFLOPs at 640px.

## References

1. A. Wang, H. Chen, Z. Lin, J. Han, G. Ding. *LSNet: See Large, Focus Small.* arXiv:2503.23135, 2025.
2. M. A. Cohen, D. C. Dennett, N. Kanwisher. *What is the bandwidth of perceptual experience?* TiCS, 2016.
3. G. Jocher, A. Chaurasia, J. Qiu. *YOLO by Ultralytics*, 2023.
4. M. Sandler et al. *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* arXiv:1801.04381, 2019.
5. Roboflow. *Aquarium Object Detection Dataset*, 2021.
6. S. Zhang et al. *WiderPerson: A Diverse Dataset for Dense Pedestrian Detection in the Wild.* arXiv:1909.12118, 2019.
