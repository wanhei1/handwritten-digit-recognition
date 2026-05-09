import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
import joblib
import os


def load_model_and_data():
    """加载模型和数据"""
    # 加载原始digits数据
    digits = datasets.load_digits()

    # 加载我们的模型
    if os.path.exists("optimized_handwritten_digit_model.pkl"):
        model = joblib.load("optimized_handwritten_digit_model.pkl")
        scaler = (
            joblib.load("feature_scaler.pkl")
            if os.path.exists("feature_scaler.pkl")
            else None
        )
        print("✅ 加载优化模型")
    elif os.path.exists("handwritten_digit_model.pkl"):
        model = joblib.load("handwritten_digit_model.pkl")
        scaler = None
        print("✅ 加载原始模型")
    else:
        print("❌ 未找到模型文件")
        return None, None, None

    return model, scaler, digits


def analyze_training_data(digits):
    """分析训练数据特征"""
    print("\n=== 训练数据分析 ===")
    print(f"数据形状: {digits.data.shape}")
    print(f"数据范围: {digits.data.min():.2f} - {digits.data.max():.2f}")
    print(f"数据平均值: {digits.data.mean():.2f}")
    print(f"数据标准差: {digits.data.std():.2f}")

    # 分析每个数字的特征
    for digit in range(10):
        digit_data = digits.data[digits.target == digit]
        print(
            f"数字 {digit}: 样本数={len(digit_data)}, 平均亮度={digit_data.mean():.2f}, 标准差={digit_data.std():.2f}"
        )


def test_model_predictions(model, scaler, digits):
    """测试模型在原始数据上的表现"""
    print("\n=== 模型测试 ===")

    # 测试几个样本
    for i in range(0, 50, 10):
        sample = digits.data[i : i + 1]
        true_label = digits.target[i]

        if scaler:
            sample_scaled = scaler.transform(sample)
        else:
            sample_scaled = sample

        prediction = model.predict(sample_scaled)[0]

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(sample_scaled)[0]
            confidence = proba.max()
            print(
                f"样本 {i}: 真实={true_label}, 预测={prediction}, 置信度={confidence:.3f}"
            )
        else:
            print(f"样本 {i}: 真实={true_label}, 预测={prediction}")


def create_test_images():
    """创建测试图像，模拟不同的输入情况"""
    print("\n=== 创建测试图像 ===")

    # 1. 全黑图像
    black_image = np.zeros(64)

    # 2. 全白图像
    white_image = np.ones(64) * 16

    # 3. 随机噪声
    noise_image = np.random.random(64) * 16

    # 4. 简单的数字形状（比如1）
    simple_1 = np.zeros(64).reshape(8, 8)
    simple_1[1:7, 3:5] = 16  # 垂直线
    simple_1 = simple_1.flatten()

    # 5. 简单的数字形状（比如0）
    simple_0 = np.zeros(64).reshape(8, 8)
    simple_0[1:7, 1] = 16  # 左边
    simple_0[1:7, 6] = 16  # 右边
    simple_0[1, 1:7] = 16  # 顶部
    simple_0[6, 1:7] = 16  # 底部
    simple_0 = simple_0.flatten()

    test_images = {
        "black": black_image,
        "white": white_image,
        "noise": noise_image,
        "simple_1": simple_1,
        "simple_0": simple_0,
    }

    return test_images


def test_artificial_images(model, scaler, test_images):
    """测试人工创建的图像"""
    print("\n=== 测试人工图像 ===")

    for name, image in test_images.items():
        # 确保图像格式正确
        image_reshaped = image.reshape(1, -1)

        if scaler:
            image_scaled = scaler.transform(image_reshaped)
        else:
            image_scaled = image_reshaped

        prediction = model.predict(image_scaled)[0]

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(image_scaled)[0]
            confidence = proba.max()
            # 显示前3个预测
            top3_idx = np.argsort(proba)[-3:][::-1]
            top3_str = ", ".join([f"{idx}({proba[idx]:.2f})" for idx in top3_idx])
            print(
                f"{name:10}: 预测={prediction}, 置信度={confidence:.3f}, Top3=[{top3_str}]"
            )
        else:
            print(f"{name:10}: 预测={prediction}")


def visualize_images(test_images, digits):
    """可视化图像"""
    print("\n=== 图像可视化 ===")

    fig, axes = plt.subplots(2, 6, figsize=(15, 6))

    # 显示一些训练样本
    for i in range(5):
        ax = axes[0, i]
        ax.imshow(digits.images[i], cmap="gray")
        ax.set_title(f"训练样本: {digits.target[i]}")
        ax.axis("off")

    # 显示训练数据的平均特征
    ax = axes[0, 5]
    mean_image = digits.data.mean(axis=0).reshape(8, 8)
    ax.imshow(mean_image, cmap="gray")
    ax.set_title("平均图像")
    ax.axis("off")

    # 显示测试图像
    for i, (name, image) in enumerate(test_images.items()):
        if i < 6:
            ax = axes[1, i]
            ax.imshow(image.reshape(8, 8), cmap="gray")
            ax.set_title(f"测试: {name}")
            ax.axis("off")

    plt.tight_layout()
    plt.savefig("debug_images.png", dpi=150, bbox_inches="tight")
    plt.show()


def main():
    """主函数"""
    print("🔍 手写数字识别调试工具")
    print("=" * 50)

    # 加载模型和数据
    model, scaler, digits = load_model_and_data()
    if model is None:
        return

    # 分析训练数据
    analyze_training_data(digits)

    # 测试模型在原始数据上的表现
    test_model_predictions(model, scaler, digits)

    # 创建测试图像
    test_images = create_test_images()

    # 测试人工图像
    test_artificial_images(model, scaler, test_images)

    # 可视化
    visualize_images(test_images, digits)

    print("\n" + "=" * 50)
    print("调试完成！请查看 debug_images.png 文件")


if __name__ == "__main__":
    main()
