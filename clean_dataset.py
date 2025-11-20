import argparse
import glob
import os
from typing import List, Tuple


def read_txt(path: str) -> List[str]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def expected_tokens(kpt_shape: Tuple[int, int]) -> int:
    # one line: class + bbox(4) + K * (x y v)
    k = kpt_shape[0]
    return 1 + 4 + k * 3


def is_line_valid(parts: List[str], kpt_shape: Tuple[int, int]) -> bool:
    if len(parts) != expected_tokens(kpt_shape):
        return False
    try:
        # class id
        int(float(parts[0]))
        # all others numeric
        for p in parts[1:]:
            float(p)
    except Exception:
        return False

    # basic range checks for normalized coords
    xs = [float(x) for i, x in enumerate(parts[1:], start=1) if i in {1, 3} or (i >= 5 and (i - 5) % 3 == 0)]
    ys = [float(y) for i, y in enumerate(parts[1:], start=1) if i in {2, 4} or (i >= 6 and (i - 6) % 3 == 0)]
    if not all(0.0 <= v <= 1.0 for v in xs + ys):
        return False
    return True


def clean_split(split_dir: str, kpt_shape: Tuple[int, int], apply: bool) -> Tuple[int, int]:
    img_dir = os.path.join(split_dir, "images")
    lbl_dir = os.path.join(split_dir, "labels")
    removed = 0
    kept = 0

    img_paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")) + glob.glob(os.path.join(img_dir, "*.png")))
    for img_path in img_paths:
        base = os.path.splitext(os.path.basename(img_path))[0]
        lbl_path = os.path.join(lbl_dir, base + ".txt")
        if not os.path.exists(lbl_path):
            if apply:
                os.remove(img_path)
            removed += 1
            continue
        # validate label content: single-line per sample (roboflow export), tokens match, ranges ok
        lines = read_txt(lbl_path)
        if len(lines) != 1:
            if apply:
                os.remove(img_path)
                os.remove(lbl_path)
            removed += 1
            continue
        parts = lines[0].split()
        if not is_line_valid(parts, kpt_shape):
            if apply:
                os.remove(img_path)
                os.remove(lbl_path)
            removed += 1
            continue
        kept += 1

    # remove orphan labels (no image)
    lbl_paths = sorted(glob.glob(os.path.join(lbl_dir, "*.txt")))
    for lbl_path in lbl_paths:
        base = os.path.splitext(os.path.basename(lbl_path))[0]
        img_jpg = os.path.join(img_dir, base + ".jpg")
        img_png = os.path.join(img_dir, base + ".png")
        if not (os.path.exists(img_jpg) or os.path.exists(img_png)):
            if apply:
                os.remove(lbl_path)
            removed += 1

    return kept, removed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Clean YOLOv8 pose dataset")
    p.add_argument("--kpt", type=int, default=7, help="number of keypoints (K)")
    p.add_argument("--data-root", type=str, default=".", help="project root that contains train/valid/test folders")
    p.add_argument("--apply", action="store_true", help="actually delete bad files (otherwise dry-run)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    kpt_shape = (args.kpt, 3)
    total_kept = 0
    total_removed = 0
    for split in ["train", "valid", "test"]:
        split_dir = os.path.join(args.data_root, split)
        if not os.path.isdir(split_dir):
            continue
        kept, removed = clean_split(split_dir, kpt_shape, args.apply)
        total_kept += kept
        total_removed += removed
        print(f"{split}: kept {kept}, removed {removed}")
    print(f"TOTAL: kept {total_kept}, removed {total_removed}. apply={args.apply}")


if __name__ == "__main__":
    main()



