import argparse
import glob
import os
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from ultralytics import YOLO


def iou_xywh(box1: np.ndarray, box2: np.ndarray) -> float:
    # boxes in [x_center, y_center, w, h] normalized or absolute but same scale
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    x1_min, y1_min = x1 - w1 / 2, y1 - h1 / 2
    x1_max, y1_max = x1 + w1 / 2, y1 + h1 / 2
    x2_min, y2_min = x2 - w2 / 2, y2 - h2 / 2
    x2_max, y2_max = x2 + w2 / 2, y2 + h2 / 2
    inter_w = max(0.0, min(x1_max, x2_max) - min(x1_max, x2_max, max(x1_min, x2_min)))
    inter_h = max(0.0, min(y1_max, y2_max) - min(y1_max, y2_max, max(y1_min, y2_min)))
    # The above is less clear; compute properly:
    inter_w = max(0.0, min(x1_max, x2_max) - max(x1_min, x2_min))
    inter_h = max(0.0, min(y1_max, y2_max) - max(y1_min, y2_min))
    inter = inter_w * inter_h
    area1 = (x1_max - x1_min) * (y1_max - y1_min)
    area2 = (x2_max - x2_min) * (y2_max - y2_min)
    union = area1 + area2 - inter + 1e-9
    return inter / union


def load_gt_boxes(label_path: str) -> List[np.ndarray]:
    # YOLO pose label: cls xc yc w h (then kpts...)
    with open(label_path, "r", encoding="utf-8") as f:
        line = f.read().strip()
    if not line:
        return []
    parts = line.split()
    if len(parts) < 5:
        return []
    xc, yc, w, h = map(float, parts[1:5])
    return [np.array([xc, yc, w, h], dtype=np.float32)]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot ROC/AUC on validation set for YOLOv8 pose model")
    p.add_argument("--weights", type=str, required=True, help="path to trained weights (.pt)")
    p.add_argument("--data", type=str, default="data.yaml", help="data.yaml (to resolve val images path)")
    p.add_argument("--imgsz", type=int, default=640, help="inference image size")
    p.add_argument("--device", type=str, default="0", help="CUDA device id or 'cpu'")
    p.add_argument("--iou_thres", type=float, default=0.5, help="IoU threshold to define positives")
    p.add_argument("--save", action="store_true", help="save roc.png next to weights")
    return p.parse_args()


def resolve_val_images(data_yaml: str) -> str:
    # very small resolver: data.yaml has "val: ../valid/images"
    import yaml
    with open(data_yaml, "r", encoding="utf-8") as f:
        y = yaml.safe_load(f)
    return y["val"]


def main() -> None:
    args = parse_args()
    model = YOLO(args.weights)

    val_images_dir = resolve_val_images(args.data)
    img_paths = sorted(glob.glob(os.path.join(val_images_dir, "*.jpg")) + glob.glob(os.path.join(val_images_dir, "*.png")))

    y_true: List[int] = []
    y_score: List[float] = []

    for result in model.predict(source=img_paths, stream=True, imgsz=args.imgsz, device=args.device, conf=0.001, verbose=False):
        frame_path = result.path
        base = os.path.splitext(os.path.basename(frame_path))[0]
        label_path = os.path.join(os.path.dirname(val_images_dir).replace("images", "labels"), base + ".txt")
        gts = load_gt_boxes(label_path)  # list of one (roboflow导出通常一只老鼠)

        preds_xywh = []
        scores = []
        if result.boxes is not None and len(result.boxes) > 0:
            xyxy = result.boxes.xyxy.cpu().numpy()
            conf = result.boxes.conf.cpu().numpy()
            # convert to xywh normalized using image size
            h, w = result.orig_img.shape[:2]
            for (x1, y1, x2, y2), sc in zip(xyxy, conf):
                xc = (x1 + x2) / 2 / w
                yc = (y1 + y2) / 2 / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                preds_xywh.append(np.array([xc, yc, bw, bh], dtype=np.float32))
                scores.append(float(sc))

        # 生成样本：每个预测作为一个样本，标签是是否与任一GT IoU>=阈值
        for pred, sc in zip(preds_xywh, scores):
            ious = [iou_xywh(pred, gt) for gt in gts]
            hit = 1 if (len(ious) > 0 and max(ious) >= args.iou_thres) else 0
            y_true.append(hit)
            y_score.append(sc)

        # 另外，对于未被任何预测覆盖的GT，补充一个负样本（score=0）保证曲线稳定
        if len(preds_xywh) == 0 and len(gts) > 0:
            y_true.append(1)
            y_score.append(0.0)

    if len(set(y_true)) < 2:
        print("Not enough positive/negative samples to compute ROC/AUC.")
        return

    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)

    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label=f"AUC={auc:.4f}")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (validation)")
    plt.legend(loc="lower right")
    plt.grid(True, ls="--", alpha=0.3)

    if args.save:
        out_dir = Path(args.weights).parent
        out_path = out_dir / "roc.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"ROC saved to {out_path}")
    else:
        plt.show()


if __name__ == "__main__":
    main()



