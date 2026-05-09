# 1. 导入所需的库
# 导入手写数字数据集加载器
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import numpy as np
import joblib  # 用于保存和加载模型

print("--- Scikit-learn 手写数字分类示例 ---")

# 2. 加载数据集
# 现在我们加载手写数字数据集 [1, 2]
digits = load_digits()  # [1]
X = digits.data  # 特征数据 (64维，来自8x8像素图像) [1]
y = digits.target  # 目标标签 (数字0-9) [1]

print(f"数据集中的特征数量 (每个图像的像素数): {X.shape[1]}")  # [1]
print(f"数据集中的样本数量 (图像数量): {X.shape[0]}")  # [1]
print(f"目标类别名称 (数字): {digits.target_names}")  # [1]

# 3. 数据分割
# 将数据分为训练集和测试集。
# test_size=0.3 表示将30%的数据用作测试集，70%用作训练集。 [2, 3]
# random_state 用于确保每次运行代码时数据分割的结果一致。 [3]
# stratify=y 确保训练集和测试集中每个类别的样本比例与原始数据集中相同。 [2]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)  # [2, 3]

print(f"\n训练集样本数量: {X_train.shape[0]}")
print(f"测试集样本数量: {X_test.shape[0]}")

# 4. 创建模型
# 仍然使用K-近邻 (K-Nearest Neighbors) 分类器。
# 你可以尝试不同的n_neighbors值。 [5]
knn = KNeighborsClassifier(n_neighbors=5)  # [5]

# 5. 训练模型
print("\n正在训练K-近邻模型...")
knn.fit(X_train, y_train)  # [5]
print("模型训练完成！")

# 6. 进行预测
y_pred = knn.predict(X_test)

# 7. 评估模型
accuracy = accuracy_score(y_test, y_pred)  # [4]

print(f"\n模型在测试集上的预测准确率: {accuracy:.2f}")

# 尝试用模型预测一个新样本
# 假设我们有一个新的 8x8 图像，表示数字 '8' (这是一个简化的示例，实际中你会从图像中提取像素值)
# 为了演示，我们随机取测试集中的一个样本，然后用模型预测
sample_index = 0  # 取测试集中的第一个样本
new_digit_features = X_test[sample_index].reshape(
    1, -1
)  # reshape(-1) ensures it's 2D for prediction [6]
actual_digit = y_test[sample_index]
predicted_digit_index = knn.predict(new_digit_features)
predicted_digit = digits.target_names[predicted_digit_index[0]]

print(f"\n测试集中索引为 {sample_index} 的真实数字是: {actual_digit}")
print(f"模型预测的数字是: {predicted_digit}")

# 保存训练好的模型
model_filename = "handwritten_digit_model.pkl"
print(f"\n正在保存模型到文件: {model_filename}")
joblib.dump(knn, model_filename)
print("模型保存完成！")
print(f"模型文件位置: {model_filename}")

# 如果你想可视化这个样本，可以：
# import matplotlib.pyplot as plt
# plt.imshow(new_digit_features.reshape(8, 8), cmap=plt.cm.gray_r, interpolation='nearest')
# plt.title(f"Predicted: {predicted_digit}, Actual: {actual_digit}")
# plt.show()
