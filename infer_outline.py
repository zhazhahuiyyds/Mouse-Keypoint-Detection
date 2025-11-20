import argparse
import os
from typing import List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


Color = Tuple[int, int, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Infer mice outline using YOLOv8-Pose")
    parser.add_argument("--weights", type=str, default="runs/pose/train/weights/best.pt",
                        help="path to trained weights (.pt)")
    parser.add_argument("--source", type=str, default="test/images",
                        help="image/video path, folder, or camera index (e.g., 0)")
    parser.add_argument("--imgsz", type=int, default=640, help="inference image size")
    parser.add_argument("--device", type=str, default="0", help="CUDA device id or 'cpu'")
    parser.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    parser.add_argument("--show", action="store_true", default=True, help="show window")
    parser.add_argument("--save", action="store_true", help="save visualized outputs")
    parser.add_argument("--out", type=str, default="runs/outline", help="output directory")
    parser.add_argument("--vis_only", action="store_true",
                        help="use only visible keypoints when drawing polygon")
    parser.add_argument("--no_points", action="store_true", help="do not draw points, only polygon")
    return parser.parse_args()


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def draw_polygon(frame: np.ndarray, kpts_xyv: List[Tuple[float, float, float]],
                 color: Color = (0, 255, 0), thick: int = 2,
                 draw_points: bool = True, vis_only: bool = False) -> None:
    points = kpts_xyv if not vis_only else [p for p in kpts_xyv if p[2] > 0]
    pts = np.array([[int(p[0]), int(p[1])]
                    for p in points], dtype=np.int32)
    if len(pts) >= 3:
        cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=thick)
    if draw_points:
        for (x, y, v) in points:
            cv2.circle(frame, (int(x), int(y)), 3, (0, 255, 255), -1)


def save_frame(out_dir: str, src_name: str, idx: int, frame: np.ndarray) -> None:
    ensure_dir(out_dir)
    fname = f"{os.path.splitext(os.path.basename(src_name))[0]}_{idx:06d}.jpg"
    cv2.imwrite(os.path.join(out_dir, fname), frame)


def main() -> None:
    args = parse_args()
    model = YOLO(args.weights)

    # Ultralytics 会自动处理文件/文件夹/通配/摄像头
    stream = model.predict(
        source=0 if args.source.isdigit() else args.source,
        stream=True,
        imgsz=args.imgsz,
        device=args.device,
        conf=args.conf,
        verbose=False,
    )

    if args.save:
        ensure_dir(args.out)

    frame_index = 0
    src_name = str(args.source)

    for result in stream:
        frame = result.orig_img.copy()
        if result.keypoints is not None:
            xy = result.keypoints.xy  # [N, K, 2]
            conf = result.keypoints.conf  # [N, K] or None
            n_instances = xy.shape[0]
            k = xy.shape[1]
            for i in range(n_instances):
                kxy = xy[i].cpu().numpy()
                kcf = (conf[i].cpu().numpy()
                       if conf is not None else np.ones((k,), dtype=np.float32))
                kpts_xyv = [(float(kxy[j, 0]), float(kxy[j, 1]), float(kcf[j])) for j in range(k)]
                draw_polygon(frame, kpts_xyv,
                             color=(0, 255, 0),
                             thick=2,
                             draw_points=not args.no_points,
                             vis_only=args.vis_only)

        if args.show:
            cv2.imshow("mice-outline", frame)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC 退出
                break

        if args.save:
            save_frame(args.out, src_name, frame_index, frame)

        frame_index += 1

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


