import numpy as np
import joblib
from sklearn.datasets import load_digits
import matplotlib.pyplot as plt


def analyze_model_behavior():
    """分析模型行为，找出为什么总是预测4"""

    print("=== 手写数字识别问题诊断 ===")

    # 1. 加载模型和数据
    try:
        if joblib.os.path.exists("optimized_handwritten_digit_model.pkl"):
            model = joblib.load("optimized_handwritten_digit_model.pkl")
            scaler = (
                joblib.load("feature_scaler.pkl")
                if joblib.os.path.exists("feature_scaler.pkl")
                else None
            )
            print("✅ 加载优化模型成功")
        else:
            model = joblib.load("handwritten_digit_model.pkl")
            scaler = None
            print("✅ 加载基础模型成功")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    # 2. 加载原始digits数据集
    digits = load_digits()
    X_test = digits.data[:100]  # 取前100个样本测试
    y_test = digits.target[:100]

    if scaler:
        X_test = scaler.transform(X_test)

    # 3. 测试模型在原始数据上的表现
    predictions = model.predict(X_test)
    accuracy = (predictions == y_test).mean()
    print(f"模型在原始数据上的准确率: {accuracy:.3f}")

    # 4. 分析预测分布
    unique, counts = np.unique(predictions, return_counts=True)
    print("预测数字分布:")
    for digit, count in zip(unique, counts):
        print(f"  数字 {digit}: {count} 次 ({count / len(predictions) * 100:.1f}%)")

    # 5. 检查是否模型有偏向
    if len(unique) == 1:
        print(f"⚠️ 警告：模型总是预测数字 {unique[0]}!")
        print("这表明模型或数据预处理有严重问题")

    # 6. 创建一些测试用的"空白"或"噪声"数据
    print("\n=== 测试边界情况 ===")

    # 全零数据
    zero_data = np.zeros((1, 64))
    if scaler:
        zero_data = scaler.transform(zero_data)
    zero_pred = model.predict(zero_data)[0]
    print(f"全零数据预测: {zero_pred}")

    # 全白数据
    white_data = np.ones((1, 64)) * 16
    if scaler:
        white_data = scaler.transform(white_data)
    white_pred = model.predict(white_data)[0]
    print(f"全白数据预测: {white_pred}")

    # 随机噪声数据
    noise_data = np.random.rand(1, 64) * 16
    if scaler:
        noise_data = scaler.transform(noise_data)
    noise_pred = model.predict(noise_data)[0]
    print(f"随机噪声预测: {noise_pred}")

    # 7. 如果模型支持概率，检查概率分布
    if hasattr(model, "predict_proba"):
        print("\n=== 概率分析 ===")

        # 对一些测试数据检查概率
        test_cases = [zero_data, white_data, noise_data]
        test_names = ["全零", "全白", "噪声"]

        for data, name in zip(test_cases, test_names):
            probs = model.predict_proba(data)[0]
            pred = model.predict(data)[0]
            confidence = probs.max()
            print(f"{name}数据:")
            print(f"  预测: {pred}, 置信度: {confidence:.3f}")
            print(f"  所有概率: {[f'{i}:{p:.3f}' for i, p in enumerate(probs)]}")

    # 8. 检查标准化器的参数
    if scaler:
        print(f"\n=== 标准化器信息 ===")
        print(f"均值范围: {scaler.mean_.min():.3f} - {scaler.mean_.max():.3f}")
        print(f"标准差范围: {scaler.scale_.min():.3f} - {scaler.scale_.max():.3f}")

        # 检查是否有异常的标准化参数
        if np.any(scaler.scale_ == 0):
            print("⚠️ 警告：标准化器中存在零方差特征！")
        if np.any(np.isnan(scaler.mean_)) or np.any(np.isnan(scaler.scale_)):
            print("⚠️ 警告：标准化器参数包含NaN值！")

    print("\n=== 建议 ===")
    if len(unique) == 1:
        print("1. 模型可能过拟合或训练数据有问题")
        print("2. 标准化过程可能有误")
        print("3. 尝试重新训练模型")
        print("4. 检查图像预处理是否正确")
    else:
        print("模型在原始数据上表现正常，问题可能在图像预处理环节")


if __name__ == "__main__":
    analyze_model_behavior()
