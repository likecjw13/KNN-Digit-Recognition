
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
from pathlib import Path
from PIL import Image, ImageDraw, ImageTk
import numpy as np
from scipy.ndimage import center_of_mass, shift

from knn import KNN
from evaluate import load_data, evaluate, extract_features


BG = "#f0f4f8"
BLUE = "#2563eb"
DARK = "#17365d"


class DigitApp:
    def __init__(self, root):
        self.root = root
        self.root.title("KNN 智能手写数字识别系统")
        self.root.geometry("1150x850")
        self.root.configure(bg=BG)

        # 加载基础训练数据
        (
            self.X_train,
            self.X_test,
            self.y_train,
            self.y_test,
            self.images_train
        ) = load_data()

        self.model = KNN(5)
        self.model.fit(self.X_train, self.y_train)

        # 个人样本存储路径
        self.personal_file = (
            Path(__file__).parent / "personal_samples.npz"
        )

        self.load_personal_samples()

        # 初始化画板
        self.image = Image.new("L", (280, 280), 0)
        self.draw = ImageDraw.Draw(self.image)

        self.last = None
        self.photos = []
        self.preview_photo = None
        self.pending = None

        self.k_var = tk.IntVar(value=5)
        self.pen_var = tk.IntVar(value=20)
        self.auto_var = tk.BooleanVar(value=True)

        self.create_ui()

    # ==========================
    # 创建界面
    # ==========================

    def create_ui(self):
        tk.Label(
            self.root,
            text="KNN 智能手写数字识别系统",
            font=("Microsoft YaHei", 24, "bold"),
            fg=DARK,
            bg=BG
        ).pack(pady=(15, 5))

        tk.Label(
            self.root,
            text="MNIST · Feature Fusion · Weighted KNN",
            font=("Arial", 12),
            fg="#64748b",
            bg=BG
        ).pack()

        body = tk.Frame(self.root, bg=BG)
        body.pack(pady=15)

        # 左侧：手写画板
        left = tk.Frame(body, bg=BG)
        left.grid(row=0, column=0, padx=15)

        tk.Label(
            left,
            text="手写数字输入",
            font=("Microsoft YaHei", 14, "bold"),
            bg=BG
        ).pack(pady=8)

        self.canvas = tk.Canvas(
            left,
            width=280,
            height=280,
            bg="black",
            highlightthickness=0
        )
        self.canvas.pack()

        self.canvas.bind(
            "<Button-1>", self.start_draw
        )

        self.canvas.bind(
            "<B1-Motion>", self.paint
        )

        self.canvas.bind(
            "<ButtonRelease-1>", self.stop_draw
        )

        buttons = tk.Frame(left, bg=BG)
        buttons.pack(pady=8)

        ttk.Button(
            buttons,
            text="开始识别",
            command=self.recognize
        ).pack(side="left", padx=5)

        ttk.Button(
            buttons,
            text="清空画板",
            command=self.clear
        ).pack(side="left", padx=5)

        ttk.Checkbutton(
            left,
            text="自动识别",
            variable=self.auto_var
        ).pack()

        tk.Scale(
            left,
            label="笔画粗细",
            from_=10,
            to=35,
            orient="horizontal",
            variable=self.pen_var,
            length=220,
            bg=BG,
            highlightthickness=0
        ).pack()

        # 中间：预处理图像
        middle = tk.Frame(body, bg=BG)
        middle.grid(row=0, column=1, padx=15)

        tk.Label(
            middle,
            text="预处理图像",
            font=("Microsoft YaHei", 13, "bold"),
            bg=BG
        ).pack(pady=10)

        self.preview = tk.Label(
            middle, bg="black"
        )
        self.preview.pack()

        self.reset_preview()

        tk.Label(
            middle,
            text="28 × 28 像素",
            bg=BG
        ).pack(pady=8)

        tk.Label(
            middle,
            text="裁剪 → 缩放 → 居中\n"
                 "HOG + 像素 + 封闭区域",
            justify="center",
            font=("Microsoft YaHei", 10),
            fg="#64748b",
            bg=BG
        ).pack(pady=8)

        # 右侧：识别结果
        right = tk.Frame(
            body,
            bg="white",
            padx=20,
            pady=10
        )
        right.grid(row=0, column=2, padx=15)

        tk.Label(
            right,
            text="模型预测结果",
            font=("Microsoft YaHei", 15, "bold"),
            bg="white"
        ).pack()

        self.result = tk.Label(
            right,
            text="?",
            font=("Arial", 65, "bold"),
            fg=BLUE,
            bg="white"
        )
        self.result.pack()

        self.info = tk.Label(
            right,
            text="等待输入",
            font=("Microsoft YaHei", 11),
            bg="white"
        )
        self.info.pack(pady=5)

        tk.Label(
            right,
            text="前三候选数字及投票得分",
            font=("Microsoft YaHei", 11, "bold"),
            bg="white"
        ).pack(pady=5)

        self.score_rows = []

        for i in range(3):
            row = tk.Frame(right, bg="white")
            row.pack(fill="x", pady=3)

            label = tk.Label(
                row,
                text="-",
                width=3,
                font=("Arial", 13, "bold"),
                bg="white"
            )
            label.pack(side="left")

            bar = ttk.Progressbar(
                row,
                length=150,
                maximum=100
            )
            bar.pack(side="left", padx=5)

            percent = tk.Label(
                row,
                text="0.0%",
                width=7,
                bg="white"
            )
            percent.pack(side="left")

            self.score_rows.append(
                (label, bar, percent)
            )

        tk.Scale(
            right,
            label="最近邻数量 K",
            from_=1,
            to=15,
            resolution=2,
            orient="horizontal",
            variable=self.k_var,
            length=220,
            bg="white",
            highlightthickness=0,
            command=self.on_k_change
        ).pack(pady=5)

        ttk.Button(
            right,
            text="模型评估 / 混淆矩阵",
            command=self.run_evaluation
        ).pack(pady=5)

        # 新增个人学习功能
        ttk.Button(
            right,
            text="识别错误？教会模型",
            command=self.learn_sample
        ).pack(pady=5)

        self.personal_info = tk.Label(
            right,
            text="",
            font=("Microsoft YaHei", 10),
            fg="#15803d",
            bg="white"
        )
        self.personal_info.pack(pady=5)

        ttk.Button(
            right,
            text="清除个人学习记录",
            command=self.reset_personal_samples
        ).pack(pady=5)

        # 最近邻展示
        tk.Label(
            self.root,
            text="距离最近的训练样本（最多展示7个）",
            font=("Microsoft YaHei", 14, "bold"),
            bg=BG
        ).pack(pady=10)

        self.neighbor_frame = tk.Frame(
            self.root,
            bg=BG
        )
        self.neighbor_frame.pack()

        self.footer = tk.Label(
            self.root,
            text="",
            font=("Microsoft YaHei", 10),
            fg="#64748b",
            bg=BG
        )
        self.footer.pack(pady=15)

        self.refresh_personal_info()

    # ==========================
    # 个人样本学习
    # ==========================

    def load_personal_samples(self):
        self.personal_images = np.empty(
            (0, 28, 28), dtype=np.uint8
        )

        self.personal_labels = np.empty(
            (0,), dtype=int
        )

        if self.personal_file.exists():
            try:
                with np.load(
                    self.personal_file,
                    allow_pickle=False
                ) as data:
                    images = data["images"]
                    labels = data["labels"]

                    if (
                        images.ndim != 3
                        or images.shape[1:] != (28, 28)
                        or labels.ndim != 1
                        or len(images) != len(labels)
                        or np.any(labels < 0)
                        or np.any(labels > 9)
                    ):
                        raise ValueError("个人样本格式错误")

                    self.personal_images = images.astype(
                        np.uint8
                    )

                    self.personal_labels = labels.astype(
                        int
                    )

                print(
                    f"已加载个人样本："
                    f"{len(self.personal_labels)} 个"
                )

            except Exception as e:
                messagebox.showwarning(
                    "个人样本读取失败",
                    f"{e}\n本次使用基础模型。"
                )

        self.update_personal_model()

    def update_personal_model(self):
        if len(self.personal_labels) == 0:
            self.model.fit(
                self.X_train,
                self.y_train
            )
            return

        personal_features = np.asarray([
            extract_features(img)
            for img in self.personal_images
        ], dtype=np.float32)

        all_features = np.concatenate([
            self.X_train,
            personal_features
        ], axis=0)

        all_labels = np.concatenate([
            self.y_train,
            self.personal_labels
        ])

        self.model.fit(
            all_features,
            all_labels
        )

    def refresh_personal_info(self):
        count = len(self.personal_labels)

        self.personal_info.config(
            text=f"已学习个人样本：{count} 个"
        )

        self.footer.config(
            text=(
                f"基础训练集：{len(self.X_train)}"
                f"  |  个人样本：{count}"
                f"  |  测试集：{len(self.X_test)}"
                "  |  多特征融合 + 加权KNN"
            )
        )

    def learn_sample(self):
        self.cancel_pending()

        data = self.preprocess()

        if data is None:
            messagebox.showwarning(
                "提示",
                "请先手写一个数字！"
            )
            return

        label = simpledialog.askinteger(
            "个人样本学习",
            "请输入这个数字的正确答案（0~9）：",
            minvalue=0,
            maxvalue=9,
            parent=self.root
        )

        if label is None:
            return

        image = np.rint(data).astype(np.uint8)

        # 防止重复保存同一个样本
        if len(self.personal_labels) > 0:
            same_images = np.all(
                self.personal_images == image,
                axis=(1, 2)
            )

            if np.any(same_images):
                messagebox.showinfo(
                    "提示",
                    "该图像已经学习过，请重新书写。"
                )
                return

        new_images = np.concatenate([
            self.personal_images,
            image.reshape(1, 28, 28)
        ])

        new_labels = np.append(
            self.personal_labels,
            label
        )

        # 保存个人训练样本
        try:
            np.savez_compressed(
                self.personal_file,
                images=new_images,
                labels=new_labels
            )
        except Exception as e:
            messagebox.showerror(
                "保存失败",
                str(e)
            )
            return

        self.personal_images = new_images
        self.personal_labels = new_labels

        self.update_personal_model()
        self.refresh_personal_info()

        messagebox.showinfo(
            "学习成功",
            f"已学习数字 {label}！\n"
            f"个人样本总数："
            f"{len(self.personal_labels)}"
        )

        self.recognize()

    def reset_personal_samples(self):
        confirm = messagebox.askyesno(
            "确认清除",
            "确定删除全部个人学习记录吗？\n"
            "基础MNIST训练数据不会受到影响。"
        )

        if not confirm:
            return

        try:
            if self.personal_file.exists():
                self.personal_file.unlink()
        except Exception as e:
            messagebox.showerror(
                "删除失败",
                str(e)
            )
            return

        self.personal_images = np.empty(
            (0, 28, 28),
            dtype=np.uint8
        )

        self.personal_labels = np.empty(
            (0,),
            dtype=int
        )

        self.update_personal_model()
        self.refresh_personal_info()
        self.clear()

        messagebox.showinfo(
            "提示",
            "个人学习记录已清除。"
        )

    # ==========================
    # 画板功能
    # ==========================

    def reset_preview(self):
        blank = Image.new(
            "L", (140, 140), 0
        )

        self.preview_photo = ImageTk.PhotoImage(
            blank
        )

        self.preview.config(
            image=self.preview_photo
        )

    def cancel_pending(self):
        if self.pending is not None:
            self.root.after_cancel(
                self.pending
            )
            self.pending = None

    def start_draw(self, event):
        self.cancel_pending()

        self.last = (event.x, event.y)

        r = self.pen_var.get() // 2

        coords = (
            event.x - r,
            event.y - r,
            event.x + r,
            event.y + r
        )

        self.canvas.create_oval(
            *coords,
            fill="white",
            outline="white"
        )

        self.draw.ellipse(
            coords,
            fill=255
        )

    def paint(self, event):
        if self.last is not None:
            x, y = self.last

            width = self.pen_var.get()
            r = width // 2

            self.canvas.create_line(
                x, y,
                event.x, event.y,
                fill="white",
                width=width,
                capstyle=tk.ROUND
            )

            self.draw.line(
                (x, y, event.x, event.y),
                fill=255,
                width=width
            )

            self.draw.ellipse(
                (
                    event.x - r,
                    event.y - r,
                    event.x + r,
                    event.y + r
                ),
                fill=255
            )

        self.last = (event.x, event.y)

    def stop_draw(self, event):
        self.last = None

        if self.auto_var.get():
            self.schedule_recognition()

    def schedule_recognition(self):
        self.cancel_pending()

        self.pending = self.root.after(
            350,
            self.auto_recognize
        )

    def auto_recognize(self):
        self.pending = None

        if self.auto_var.get():
            self.recognize(silent=True)

    def on_k_change(self, value):
        if self.image.getbbox() is not None:
            if self.auto_var.get():
                self.schedule_recognition()

    def clear(self):
        self.cancel_pending()

        self.canvas.delete("all")

        self.image = Image.new(
            "L", (280, 280), 0
        )

        self.draw = ImageDraw.Draw(
            self.image
        )

        self.last = None

        self.result.config(text="?")
        self.info.config(text="等待输入")

        self.reset_preview()

        for label, bar, percent in self.score_rows:
            label.config(text="-")
            bar["value"] = 0
            percent.config(text="0.0%")

        for widget in self.neighbor_frame.winfo_children():
            widget.destroy()

        self.photos.clear()

    # ==========================
    # 图像预处理
    # ==========================

    def preprocess(self):
        bbox = self.image.getbbox()

        if bbox is None:
            return None

        cropped = self.image.crop(bbox)

        width, height = cropped.size

        scale = 20.0 / max(width, height)

        new_width = max(
            1, round(width * scale)
        )

        new_height = max(
            1, round(height * scale)
        )

        cropped = cropped.resize(
            (new_width, new_height),
            Image.Resampling.LANCZOS
        )

        centered = Image.new(
            "L", (28, 28), 0
        )

        centered.paste(
            cropped,
            (
                (28 - new_width) // 2,
                (28 - new_height) // 2
            )
        )

        data = np.asarray(
            centered,
            dtype=np.float32
        )

        if data.sum() == 0:
            return None

        cy, cx = center_of_mass(data)

        data = shift(
            data,
            shift=(
                13.5 - cy,
                13.5 - cx
            ),
            order=1,
            mode="constant",
            cval=0
        )

        # 与个人训练样本保持相同的像素格式
        return np.rint(
            np.clip(data, 0, 255)
        ).astype(np.uint8)

    # ==========================
    # 数字识别
    # ==========================

    def recognize(self, silent=False):
        self.cancel_pending()

        data = self.preprocess()

        if data is None:
            if not silent:
                messagebox.showwarning(
                    "提示",
                    "请先手写一个数字！"
                )
            return

        # 显示预处理图像
        img = Image.fromarray(data)

        img = img.resize(
            (140, 140),
            Image.Resampling.NEAREST
        )

        self.preview_photo = ImageTk.PhotoImage(
            img
        )

        self.preview.config(
            image=self.preview_photo
        )

        # 提取融合特征
        features = extract_features(data)

        self.model.k = self.k_var.get()

        # 加权KNN分类
        scores = self.model.predict_proba(
            features
        )

        prediction = int(
            np.argmax(scores)
        )

        ranking = np.argsort(-scores)[:3]

        self.result.config(
            text=str(prediction)
        )

        self.info.config(
            text=(
                f"K = {self.model.k}\n"
                f"加权得分："
                f"{scores[prediction]:.1%}"
            )
        )

        # 显示前三候选数字
        for i, digit in enumerate(ranking):
            label, bar, percent = (
                self.score_rows[i]
            )

            score = float(
                scores[digit]
            ) * 100

            label.config(
                text=str(digit) if score > 0 else "-"
            )

            bar["value"] = score

            percent.config(
                text=f"{score:.1f}%"
            )

        indices, distances = (
            self.model.get_neighbors(features)
        )

        self.show_neighbors(
            indices,
            distances
        )

    # ==========================
    # 最近邻样本展示
    # ==========================

    def show_neighbors(self, indices, distances):
        for widget in self.neighbor_frame.winfo_children():
            widget.destroy()

        self.photos.clear()

        base_count = len(self.images_train)

        for i, index in enumerate(indices[:7]):
            # 判断样本来源
            if index < base_count:
                pixels = self.images_train[
                    index
                ].reshape(28, 28)

                source = "MNIST"
                source_color = "#64748b"

            else:
                personal_index = (
                    index - base_count
                )

                pixels = self.personal_images[
                    personal_index
                ]

                source = "个人样本"
                source_color = "#15803d"

            img = Image.fromarray(
                pixels.astype(np.uint8)
            )

            img = img.resize(
                (75, 75),
                Image.Resampling.NEAREST
            )

            photo = ImageTk.PhotoImage(img)
            self.photos.append(photo)

            frame = tk.Frame(
                self.neighbor_frame,
                bg="white"
            )
            frame.pack(side="left", padx=6)

            tk.Label(
                frame,
                image=photo,
                bg="white"
            ).pack()

            tk.Label(
                frame,
                text=(
                    f"数字："
                    f"{self.model.y_train[index]}"
                ),
                bg="white"
            ).pack()

            tk.Label(
                frame,
                text=f"d={distances[i]:.2f}",
                bg="white"
            ).pack()

            tk.Label(
                frame,
                text=source,
                fg=source_color,
                font=("Microsoft YaHei", 9),
                bg="white"
            ).pack()

    # ==========================
    # 基础模型评估
    # ==========================

    def run_evaluation(self):
        self.cancel_pending()

        messagebox.showinfo(
            "模型评估",
            "本次评估使用基础MNIST模型，"
            "不包含个人学习样本。"
        )

        evaluate(self.k_var.get())


if __name__ == "__main__":
    root = tk.Tk()
    app = DigitApp(root)
    root.mainloop()
