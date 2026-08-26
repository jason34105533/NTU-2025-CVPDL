#!/usr/bin/env python3
"""Run one arm of the LSConv study.

Four model variants, so that every LSConv result has a matched control:

    yolov8            stock YOLOv8n                       (baseline for ls-c2f)
    ls-c2f            YOLOv8n with LSConv in the C2f bottleneck
    mobilenet         YOLOv8s head + MobileNetV2 backbone (baseline for ls-mobilenet)
    ls-mobilenet      YOLOv8s head + LS-MobileNet backbone

Examples
--------
    python train.py --variant yolov8       --data pig.yaml --epochs 50
    python train.py --variant ls-c2f       --data pig.yaml --epochs 50
    python train.py --variant mobilenet    --data pig.yaml --epochs 50
    python train.py --variant ls-mobilenet --data pig.yaml --epochs 50

Keep --epochs, --imgsz, --batch and --seed identical across the pair you intend
to compare; the reported mAP gaps are small, so an unmatched schedule will
swamp the effect being measured.
"""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIGS = ROOT / "configs"

VARIANTS = ("yolov8", "ls-c2f", "mobilenet", "ls-mobilenet")


def build_trainer(variant: str, overrides: dict):
    """Return a configured Ultralytics trainer for the requested variant."""
    if variant == "ls-c2f":
        # Model surgery has to happen inside the trainer; see ls_c2f.py.
        from lsconv.ls_c2f import build_lsc2f_trainer

        overrides.setdefault("model", "yolov8n.yaml")
        return build_lsc2f_trainer(overrides)

    from ultralytics.models.yolo.detect import DetectionTrainer

    if variant == "yolov8":
        overrides.setdefault("model", "yolov8n.yaml")
    else:
        from lsconv.ls_mobilenet import register_backbone_modules

        register_backbone_modules()
        cfg = "yolov8s-lsmobilenet.yaml" if variant == "ls-mobilenet" else "yolov8s-mobilenetv2.yaml"
        overrides.setdefault("model", str(CONFIGS / cfg))

    return DetectionTrainer(overrides=overrides)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--data", required=True, help="Ultralytics dataset YAML")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0", help="'0', '0,1', 'cpu', 'mps'")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--optimizer", default="AdamW")
    p.add_argument("--project", default="runs/lsconv")
    p.add_argument("--name", default=None, help="defaults to the variant name")
    p.add_argument("--pretrained", action="store_true",
                   help="off by default: the report trains from scratch")
    args = p.parse_args()

    overrides = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        optimizer=args.optimizer,
        project=args.project,
        name=args.name or args.variant,
        pretrained=args.pretrained,
        exist_ok=True,
    )

    trainer = build_trainer(args.variant, overrides)
    trainer.train()

    metrics = getattr(trainer, "metrics", None)
    if metrics:
        print(f"\n=== {args.variant} on {args.data} ===")
        for k in ("metrics/mAP50(B)", "metrics/mAP50-95(B)"):
            if k in metrics:
                print(f"{k}: {metrics[k]:.4f}")


if __name__ == "__main__":
    main()
