
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image
from scipy.ndimage import rotate, shift, binary_fill_holes
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
from skimage.feature import hog

from knn import KNN


CACHE = Path(__file__).parent / "mnist_final_cache.npz"


# 多特征融合
def extract_features(image):
    image = np.asarray(image, dtype=np.float32)
    image = image.reshape(28, 28)

    if image.max() > 0:
        image = image / image.max()

    # 1. HOG方向梯度特征
    hog_features = hog(
        image,
        orientations=9,
        pixels_per_cell=(4, 4),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    # 2. 原始像素特征
    small = Image.fromarray(
        (image * 255).astype(np.uint8)
    )

    small = small.resize(
        (14, 14),
        Image.Resampling.LANCZOS
    )

    pixels = np.asarray(
        small, dtype=np.float32
    ).flatten() / 255.0

    pixels = pixels * 0.5

    # 3. 封闭区域特征
    binary = image > 0.35

    filled = binary_fill_holes(binary)

    holes = filled & ~binary

    hole_features = []

    for region in np.array_split(holes, 3, axis=0):
        hole_features.append(
            np.sqrt(region.sum()) * 0.3
        )

    # 融合三种特征
    features = np.concatenate([
        hog_features,
        pixels,
        hole_features
    ])

    return features.astype(np.float32)


# 数据增强
def augment_image(image, rng):
    image = image.reshape(28, 28).astype(np.float32)

    # 随机旋转
    angle = rng.uniform(-15, 15)

    image = rotate(
        image,
        angle,
        reshape=False,
        order=1,
        mode="constant",
        cval=0
    )

    # 随机平移
    image = shift(
        image,
        shift=(
            rng.uniform(-1.5, 1.5),
            rng.uniform(-1.5, 1.5)
        ),
        order=1,
        mode="constant",
        cval=0
    )

    return np.clip(
        image, 0, 255
    ).astype(np.uint8).flatten()


# 加载数据
def load_data():
    if CACHE.exists():
        print("正在读取最终版特征缓存...")

        with np.load(CACHE) as data:
            return (
                data["X_train"],
                data["X_test"],
                data["y_train"],
                data["y_test"],
                data["images_train"]
            )

    print("正在加载MNIST数据集...")

    X, y = fetch_openml(
        "mnist_784",
        version=1,
        return_X_y=True,
        as_frame=False,
        parser="liac-arff"
    )

    X = np.asarray(X, dtype=np.uint8)
    y = np.asarray(y, dtype=int)

    # 恢复上一版本的数据划分
    indices = np.arange(len(X))

    old_indices, remaining = train_test_split(
        indices,
        train_size=11000,
        random_state=42,
        stratify=y
    )

    train_indices, test_indices = train_test_split(
        old_indices,
        test_size=1000,
        random_state=42,
        stratify=y[old_indices]
    )

    # 增加10000个原始训练样本
    extra_indices, _ = train_test_split(
        remaining,
        train_size=10000,
        random_state=42,
        stratify=y[remaining]
    )

    train_indices = np.concatenate([
        train_indices,
        extra_indices
    ])

    images_train = X[train_indices]
    y_train = y[train_indices]

    images_test = X[test_indices]
    y_test = y[test_indices]

    # 生成10000个增强样本
    rng = np.random.default_rng(42)

    selected = rng.choice(
        len(images_train),
        size=10000,
        replace=False
    )

    augmented_images = []
    augmented_labels = []

    print("正在进行数据增强...")

    for i, index in enumerate(selected):
        augmented_images.append(
            augment_image(images_train[index], rng)
        )

        augmented_labels.append(y_train[index])

        if (i + 1) % 2000 == 0:
            print(f"增强进度：{i + 1}/10000")

    images_train = np.concatenate([
        images_train,
        np.asarray(augmented_images)
    ])

    y_train = np.concatenate([
        y_train,
        np.asarray(augmented_labels)
    ])

    # 提取训练集特征
    print("正在提取训练集融合特征...")

    train_features = []

    for i, img in enumerate(images_train):
        train_features.append(
            extract_features(img)
        )

        if (i + 1) % 2000 == 0:
            print(
                f"训练集进度："
                f"{i + 1}/{len(images_train)}"
            )

    X_train = np.asarray(
        train_features,
        dtype=np.float32
    )

    # 提取测试集特征
    print("正在提取测试集特征...")

    X_test = np.asarray([
        extract_features(img)
        for img in images_test
    ], dtype=np.float32)

    # 保存缓存
    print("正在保存特征缓存...")

    np.savez_compressed(
        CACHE,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        images_train=images_train
    )

    print("数据处理完成！")

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        images_train
    )


# 模型评估
def evaluate(k=5):
    X_train, X_test, y_train, y_test, _ = load_data()

    model = KNN(k)
    model.fit(X_train, y_train)

    print("正在评估加权KNN模型...")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test, predictions
    )

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=range(10)
    )

    print("\n========== 最终版KNN模型评估 ==========")
    print(f"K值：{k}")
    print(f"训练集数量：{len(X_train)}")
    print(f"测试集数量：{len(X_test)}")
    print(f"正确数量：{sum(predictions == y_test)}")
    print(f"错误数量：{sum(predictions != y_test)}")
    print(f"模型准确率：{accuracy:.2%}")

    print("\n混淆矩阵：")
    print(cm)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=range(10)
    )

    disp.plot(cmap="Blues")

    plt.title(
        f"MNIST + Feature Fusion + Weighted KNN (K={k})"
    )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    evaluate()
