import argparse
import shutil
from pathlib import Path
from typing import Dict, Any

from ultralytics import YOLO


DEFAULT_CONFIG: Dict[str, Any] = {
    "model": "yolov8n-pose.pt",
    "data": "data.yaml",
    "imgsz": 640,
    "epochs": 100,
    "batch": 16,
    "device": "0",  # 如果没有 GPU，可改为 'cpu'
    "patience": 20,
    "save_period": 0,
    "lr0": 0.01,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8-Pose on mice dataset")
    parser.add_argument("--model", type=str, help="base model")
    parser.add_argument("--data", type=str, help="data config path")
    parser.add_argument("--imgsz", type=int, help="training image size")
    parser.add_argument("--epochs", type=int, help="number of epochs")
    parser.add_argument("--batch", type=int, help="batch size")
    parser.add_argument("--device", type=str, help="CUDA device or 'cpu'")
    parser.add_argument("--patience", type=int, help="early stopping patience (epochs)")
    parser.add_argument("--save_period", type=int, help="save weights every N epochs (0=only best/last)")
    parser.add_argument("--lr0", type=float, help="initial learning rate")
    parser.set_defaults(**DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)

    # 打印最终配置，便于查看默认参数
    resolved_cfg = {k: getattr(args, k) for k in DEFAULT_CONFIG}
    print("Training configuration:", resolved_cfg)

    def sync_current_callback(trainer) -> None:
        save_dir = Path(trainer.save_dir)
        weights_dir = save_dir / "weights"
        last = weights_dir / "last.pt"
        current = weights_dir / "current.pt"
        if last.exists():
            try:
                shutil.copyfile(last, current)
            except Exception:
                pass

    model.add_callback("on_fit_epoch_end", sync_current_callback)

    model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        patience=args.patience,
        save_period=args.save_period,
        lr0=args.lr0,
    )


if __name__ == "__main__":
    main()


