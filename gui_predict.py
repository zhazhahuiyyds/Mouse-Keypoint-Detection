import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO

from infer_outline import draw_polygon

try:
    RESAMPLE = Image.Resampling.LANCZOS  # Pillow >= 9.1
except AttributeError:  # pragma: no cover - fallback for older Pillow
    RESAMPLE = Image.LANCZOS


class PredictorUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("鼠轮廓预测")
        self.model: Optional[YOLO] = None
        self.worker_thread: Optional[threading.Thread] = None
        self.is_running = False
        self.stop_event = threading.Event()

        self.weights_path = tk.StringVar(value="runs/pose/train/weights/best.pt")
        self.imgsz = tk.IntVar(value=640)
        self.conf = tk.DoubleVar(value=0.25)
        self.device = tk.StringVar(value="0")
        self.vis_only = tk.BooleanVar(value=False)
        self.draw_points = tk.BooleanVar(value=True)
        self.save_results = tk.BooleanVar(value=True)
        self.save_dir = tk.StringVar(value="runs/gui_outputs")
        self.tk_image: Optional[ImageTk.PhotoImage] = None

        self._build_ui()

    def _build_ui(self) -> None:
        pad = {"padx": 8, "pady": 4}

        tk.Label(self.root, text="权重路径:").grid(row=0, column=0, sticky="e", **pad)
        tk.Entry(self.root, textvariable=self.weights_path, width=45).grid(row=0, column=1, columnspan=2, sticky="we", **pad)
        tk.Button(self.root, text="浏览", command=self._browse_weights).grid(row=0, column=3, **pad)

        tk.Label(self.root, text="输入尺寸:").grid(row=1, column=0, sticky="e", **pad)
        tk.Entry(self.root, textvariable=self.imgsz, width=10).grid(row=1, column=1, sticky="w", **pad)

        tk.Label(self.root, text="置信度:").grid(row=1, column=2, sticky="e", **pad)
        tk.Entry(self.root, textvariable=self.conf, width=10).grid(row=1, column=3, sticky="w", **pad)

        tk.Label(self.root, text="设备:").grid(row=2, column=0, sticky="e", **pad)
        tk.Entry(self.root, textvariable=self.device, width=10).grid(row=2, column=1, sticky="w", **pad)

        tk.Checkbutton(self.root, text="仅使用可见点", variable=self.vis_only).grid(row=2, column=2, sticky="w", **pad)
        tk.Checkbutton(self.root, text="绘制关键点", variable=self.draw_points).grid(row=2, column=3, sticky="w", **pad)

        tk.Checkbutton(self.root, text="保存结果", variable=self.save_results).grid(row=3, column=0, sticky="w", **pad)
        tk.Entry(self.root, textvariable=self.save_dir, width=35).grid(row=3, column=1, columnspan=2, sticky="we", **pad)
        tk.Button(self.root, text="保存目录", command=self._browse_save_dir).grid(row=3, column=3, sticky="ew", **pad)

        self.file_button = tk.Button(self.root, text="选择图片/视频预测", command=self._select_file)
        self.file_button.grid(row=4, column=0, columnspan=2, sticky="ew", **pad)
        self.camera_button = tk.Button(self.root, text="打开摄像头预测", command=self._open_camera)
        self.camera_button.grid(row=4, column=2, sticky="ew", **pad)
        self.stop_button = tk.Button(self.root, text="停止", command=self._stop_inference, state="disabled")
        self.stop_button.grid(row=4, column=3, sticky="ew", **pad)

        self.status_var = tk.StringVar(value="准备就绪")
        tk.Label(self.root, textvariable=self.status_var, fg="blue").grid(row=5, column=0, columnspan=4, sticky="w", padx=8, pady=(4, 2))

        self.preview_label = tk.Label(self.root, text="预测结果显示区", relief="sunken", bg="#1e1e1e", fg="#cccccc")
        self.preview_label.grid(row=6, column=0, columnspan=4, padx=8, pady=(4, 10), sticky="nsew")
        self.root.grid_rowconfigure(6, weight=1)
        self.root.grid_columnconfigure(1, weight=1)

    def _browse_weights(self) -> None:
        path = filedialog.askopenfilename(title="选择权重文件", filetypes=[("PyTorch Weights", "*.pt"), ("All Files", "*.*")])
        if path:
            self.weights_path.set(path)

    def _select_file(self) -> None:
        filetypes = [
            ("媒体文件", "*.jpg *.jpeg *.png *.bmp *.mp4 *.avi *.mov"),
            ("图像", "*.jpg *.jpeg *.png *.bmp"),
            ("视频", "*.mp4 *.avi *.mov"),
            ("所有文件", "*.*"),
        ]
        path = filedialog.askopenfilename(title="选择图片或视频文件", filetypes=filetypes)
        if path:
            self._run_inference(path)

    def _open_camera(self) -> None:
        self._run_inference("0")

    def _browse_save_dir(self) -> None:
        path = filedialog.askdirectory(title="选择保存目录")
        if path:
            self.save_dir.set(path)

    def _set_status(self, msg: str) -> None:
        self.status_var.set(msg)
        self.root.update_idletasks()

    def _load_model(self) -> bool:
        weights = self.weights_path.get()
        if not weights:
            messagebox.showwarning("提示", "请先选择权重文件")
            return False
        if self.model is not None and getattr(self.model, "weights", None):
            current_weights = getattr(self.model, "weights", [None])[0]
            if current_weights and str(current_weights) == weights:
                return True
        try:
            self._set_status(f"加载模型: {weights}")
            self.model = YOLO(weights)
            self._set_status("模型加载完成")
            return True
        except Exception as exc:
            messagebox.showerror("错误", f"加载模型失败: {exc}")
            self._set_status("模型加载失败")
            return False

    def _run_inference(self, source: str) -> None:
        if self.is_running:
            messagebox.showinfo("提示", "预测进行中，请稍候完成后再操作。")
            return

        if not self._load_model():
            return

        self.stop_event.clear()
        self._set_controls_state(True)

        def worker() -> None:
            save_info: Optional[Tuple[str, Path]] = None
            try:
                self.is_running = True
                src = 0 if source == "0" else source
                show_name = "摄像头" if source == "0" else source
                self._set_status(f"预测中: {show_name}")
                stream = self.model.predict(
                    source=src,
                    stream=True,
                    imgsz=self.imgsz.get(),
                    device=self.device.get(),
                    conf=self.conf.get(),
                    verbose=False,
                )

                if self.save_results.get():
                    save_info = self._prepare_save_path(source)

                frame_idx = 0
                for result in stream:
                    if self.stop_event.is_set():
                        break
                    frame = result.orig_img.copy()
                    if result.keypoints is not None:
                        xy = result.keypoints.xy
                        conf = result.keypoints.conf
                        n_instances = xy.shape[0]
                        k = xy.shape[1]
                        for i in range(n_instances):
                            kxy = xy[i].cpu().numpy()
                            if conf is not None:
                                kcf = conf[i].cpu().numpy()
                            else:
                                kcf = np.ones((k,), dtype=np.float32)
                            kpts_xyv = [(float(kxy[j, 0]), float(kxy[j, 1]), float(kcf[j])) for j in range(k)]
                            draw_polygon(
                                frame,
                                kpts_xyv,
                                color=(0, 255, 0),
                                thick=2,
                                draw_points=self.draw_points.get(),
                                vis_only=self.vis_only.get(),
                            )
                    self._update_preview(frame)
                    if save_info is not None:
                        self._save_frame(frame, save_info, frame_idx)
                    frame_idx += 1
                if self.stop_event.is_set():
                    self._set_status("预测已停止。")
                else:
                    if save_info is not None:
                        target = save_info[1]
                        self._set_status(f"预测完成，结果已保存到: {target}")
                    else:
                        self._set_status("预测完成，可继续选择文件。")
            except Exception as exc:
                messagebox.showerror("错误", f"预测失败: {exc}")
                self._set_status("预测失败")
            finally:
                self.is_running = False
                self._set_controls_state(False)

        self.worker_thread = threading.Thread(target=worker, daemon=False)
        self.worker_thread.start()

    def _stop_inference(self) -> None:
        if self.is_running:
            self.stop_event.set()
            self._set_status("停止中...")

    def _set_controls_state(self, running: bool) -> None:
        state = "disabled" if running else "normal"
        self.file_button.config(state=state)
        self.camera_button.config(state=state)
        self.stop_button.config(state="normal" if running else "disabled")

    def _prepare_save_path(self, source: str) -> Tuple[str, Path]:
        out_dir = Path(self.save_dir.get())
        out_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if source == "0":
            target_dir = out_dir / f"camera_{timestamp}"
            target_dir.mkdir(parents=True, exist_ok=True)
            return "dir", target_dir
        src_path = Path(source)
        if src_path.is_file():
            suffix = src_path.suffix.lower()
            if suffix in {".jpg", ".jpeg", ".png", ".bmp"}:
                target_path = out_dir / f"{src_path.stem}_{timestamp}{suffix}"
                return "file", target_path
            target_dir = out_dir / f"{src_path.stem}_{timestamp}"
            target_dir.mkdir(parents=True, exist_ok=True)
            return "dir", target_dir
        target_dir = out_dir / f"{src_path.name or 'output'}_{timestamp}"
        target_dir.mkdir(parents=True, exist_ok=True)
        return "dir", target_dir

    def _save_frame(self, frame: np.ndarray, save_info: Tuple[str, Path], frame_idx: int) -> Path:
        mode, path = save_info
        if mode == "file":
            cv2.imwrite(str(path), frame)
            return path
        target_path = path / f"{frame_idx:06d}.jpg"
        cv2.imwrite(str(target_path), frame)
        return target_path

    def _update_preview(self, frame: np.ndarray) -> None:
        def callback() -> None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            max_width, max_height = 900, 600
            w, h = img.size
            scale = min(max_width / w, max_height / h, 1.0)
            if scale < 1.0:
                new_size = (int(w * scale), int(h * scale))
                img = img.resize(new_size, RESAMPLE)
            self.tk_image = ImageTk.PhotoImage(img)
            self.preview_label.config(image=self.tk_image, text="")

        self.root.after(0, callback)


def main() -> None:
    root = tk.Tk()
    app = PredictorUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()


