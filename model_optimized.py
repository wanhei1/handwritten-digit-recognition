# 优化版本的手写数字分类模型训练
# 包含多种算法对比和改进的数据预处理

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

print("=== 优化版手写数字识别模型训练 ===")

# 1. 加载数据集
digits = load_digits()
X = digits.data  # 64维特征 (8x8像素)
y = digits.target  # 标签 (0-9)

print(f"数据集信息:")
print(f"- 样本数量: {X.shape[0]}")
print(f"- 特征数量: {X.shape[1]} (8x8像素)")
print(f"- 类别数量: {len(np.unique(y))} (数字0-9)")
print(f"- 数据类型: {X.dtype}")
print(f"- 像素值范围: {X.min():.1f} - {X.max():.1f}")

# 2. 数据预处理
print("\n=== 数据预处理 ===")

# 标准化特征
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("✅ 完成特征标准化")

# 数据分割 - 使用更大的测试集来更好评估性能
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42, stratify=y
)

print(f"✅ 数据分割完成:")
print(f"- 训练集: {X_train.shape[0]} 样本")
print(f"- 测试集: {X_test.shape[0]} 样本")

# 3. 模型对比和选择
print("\n=== 多种算法性能对比 ===")

models = {
    "KNN": KNeighborsClassifier(n_neighbors=3),
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(kernel="rbf", random_state=42),
    "Neural Network": MLPClassifier(
        hidden_layer_sizes=(100, 50), max_iter=500, random_state=42
    ),
}

best_score = 0
best_model = None
best_name = ""
results = {}

for name, model in models.items():
    print(f"\n训练 {name}...")

    # 交叉验证
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
    mean_score = cv_scores.mean()
    std_score = cv_scores.std()

    # 训练模型
    model.fit(X_train, y_train)

    # 测试集预测
    test_score = model.score(X_test, y_test)

    results[name] = {
        "cv_mean": mean_score,
        "cv_std": std_score,
        "test_score": test_score,
        "model": model,
    }

    print(f"✅ {name}:")
    print(f"   交叉验证准确率: {mean_score:.4f} (±{std_score:.4f})")
    print(f"   测试集准确率: {test_score:.4f}")

    if test_score > best_score:
        best_score = test_score
        best_model = model
        best_name = name

print(f"\n🏆 最佳模型: {best_name} (准确率: {best_score:.4f})")

# 4. 超参数优化
print(f"\n=== 对最佳模型进行超参数优化 ===")

if "KNN" in best_name:
    # KNN 超参数优化
    param_grid = {
        "n_neighbors": range(1, 21),
        "weights": ["uniform", "distance"],
        "metric": ["euclidean", "manhattan", "minkowski"],
    }
    grid_search = GridSearchCV(
        KNeighborsClassifier(), param_grid, cv=5, scoring="accuracy", n_jobs=-1
    )
elif "Random Forest" in best_name:
    # Random Forest 超参数优化
    param_grid = {
        "n_estimators": [50, 100, 200],
        "max_depth": [10, 20, None],
        "min_samples_split": [2, 5, 10],
    }
    grid_search = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
    )
else:
    # 对于其他模型，使用原始最佳模型
    grid_search = None

if grid_search:
    print(f"正在进行网格搜索优化...")
    grid_search.fit(X_train, y_train)
    optimized_model = grid_search.best_estimator_
    optimized_score = grid_search.score(X_test, y_test)

    print(f"✅ 优化完成!")
    print(f"最佳参数: {grid_search.best_params_}")
    print(f"优化后准确率: {optimized_score:.4f}")
    print(f"提升: {optimized_score - best_score:.4f}")

    if optimized_score > best_score:
        best_model = optimized_model
        best_score = optimized_score
        print("🎉 使用优化后的模型")
    else:
        print("📝 原模型已经是最优的")

# 5. 详细评估最佳模型
print(f"\n=== 最佳模型详细评估 ===")

# 预测
y_pred = best_model.predict(X_test)

# 分类报告
print("分类报告:")
print(classification_report(y_test, y_pred, target_names=[str(i) for i in range(10)]))

# 计算每个数字的准确率
print("\n各数字识别准确率:")
for digit in range(10):
    mask = y_test == digit
    if mask.sum() > 0:
        digit_accuracy = (y_pred[mask] == digit).mean()
        print(f"数字 {digit}: {digit_accuracy:.3f} ({mask.sum()} 个样本)")

# 6. 保存优化后的模型和预处理器
print(f"\n=== 保存模型 ===")

# 保存模型
model_filename = "optimized_handwritten_digit_model.pkl"
joblib.dump(best_model, model_filename)
print(f"✅ 模型已保存: {model_filename}")

# 保存标准化器
scaler_filename = "feature_scaler.pkl"
joblib.dump(scaler, scaler_filename)
print(f"✅ 标准化器已保存: {scaler_filename}")

# 保存模型信息
model_info = {
    "model_type": best_name,
    "accuracy": best_score,
    "feature_scaler": scaler_filename,
    "input_shape": (8, 8),
    "n_features": 64,
    "n_classes": 10,
}

info_filename = "model_info.pkl"
joblib.dump(model_info, info_filename)
print(f"✅ 模型信息已保存: {info_filename}")

print(f"\n🎯 最终模型性能: {best_score:.4f}")
print(f"📁 生成的文件:")
print(f"   - {model_filename} (主模型)")
print(f"   - {scaler_filename} (特征标准化器)")
print(f"   - {info_filename} (模型信息)")


# 7. 可视化（可选）
def visualize_results():
    """可视化结果"""
    try:
        # 混淆矩阵
        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title("混淆矩阵")
        plt.xlabel("预测值")
        plt.ylabel("真实值")

        # 模型性能对比
        plt.subplot(1, 2, 2)
        model_names = list(results.keys())
        scores = [results[name]["test_score"] for name in model_names]

        plt.barh(model_names, scores)
        plt.xlabel("准确率")
        plt.title("模型性能对比")
        plt.xlim(0.9, 1.0)

        for i, score in enumerate(scores):
            plt.text(score + 0.001, i, f"{score:.3f}", va="center")

        plt.tight_layout()
        plt.savefig("model_evaluation.png", dpi=300, bbox_inches="tight")
        print(f"✅ 评估图表已保存: model_evaluation.png")
        plt.show()

    except ImportError:
        print("📝 跳过可视化 (需要安装 matplotlib 和 seaborn)")


# 如果有matplotlib，则生成可视化
try:
    visualize_results()
except:
    pass

print("\n🎉 优化完成！现在可以运行 main_optimized.py 使用优化后的模型")
