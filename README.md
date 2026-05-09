# 手写数字识别项目

这是一个基于机器学习的手写数字识别项目，包含模型训练和图形界面应用。

## 项目结构

```
手写数字/
├── model.py                    # 模型训练脚本
├── main.py                     # GUI应用程序
├── requirements.txt            # 项目依赖
├── handwritten_digit_model.pkl # 训练好的模型文件（运行model.py后生成）
└── README.md                   # 项目说明文档
```

## 使用步骤

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 训练模型
首先运行模型训练脚本：
```bash
python model.py
```

这个脚本会：
- 加载scikit-learn的手写数字数据集
- 使用KNN分类器训练模型
- 在测试集上评估模型性能（准确率约99%）
- 将训练好的模型保存为 `handwritten_digit_model.pkl` 文件

### 3. 启动GUI应用
模型训练完成后，运行GUI应用：
```bash
python main.py
```

GUI应用会：
- 自动加载预训练的模型文件
- 提供280x280像素的绘画画布
- 实时识别手写数字

## 功能特点

### 模型训练 (model.py)
- 使用scikit-learn的手写数字数据集（1797个8x8像素样本）
- 采用K-近邻分类器（KNN，k=5）
- 数据分割：70%训练集，30%测试集
- 模型准确率：约99%
- 自动保存训练好的模型

### GUI应用 (main.py)
- 基于PySide6的现代化图形界面
- 280x280像素绘画画布，支持鼠标绘制
- 智能图像预处理：
  - 缩放到8x8像素
  - 灰度转换
  - 颜色反转（适配模型输入格式）
  - 归一化到0-16范围
- 实时数字识别和结果显示
- 一键清空画布功能

## 技术栈

- **机器学习**: scikit-learn (KNN分类器)
- **GUI框架**: PySide6 (Qt for Python)
- **图像处理**: Pillow (PIL)
- **数值计算**: NumPy
- **模型持久化**: joblib

## 工作流程

1. **离线训练**: `model.py` 使用标准数据集训练模型并保存
2. **在线应用**: `main.py` 加载预训练模型，提供实时识别服务

这种设计的优势：
- **效率**: 避免每次启动GUI都重新训练
- **分离**: 训练和应用逻辑分离，便于维护
- **复用**: 训练好的模型可以被多个应用使用
- **部署**: 生产环境只需要模型文件，无需训练数据

## 注意事项

- 确保先运行 `model.py` 生成模型文件
- 如果模型文件不存在，GUI应用会显示错误提示
- 绘制数字时建议使用较粗的笔触以获得更好的识别效果
- 项目使用8x8像素的低分辨率，主要用于演示机器学习流程

## 版本更新说明

### v2.0 - 重大性能优化 🚀
- **🎯 准确率大幅提升**: 从96.7% → **98.0%** (使用SVM算法)
- **🧠 多算法智能对比**: 自动测试5种算法,选择最佳性能模型
- **📊 特征标准化**: 添加数据预处理,提升模型稳定性
- **🎨 GUI界面全面升级**:
  - 现代化设计和配色方案
  - 可调节画笔大小 (5-30px)
  - 实时置信度显示
  - 前3预测结果展示
  - 颜色编码的置信度指示
- **📈 详细性能评估**: 生成混淆矩阵和模型对比图表
- **🔧 超参数优化**: 网格搜索找到最佳参数

**新文件**:
- `model_optimized.py` - 优化版模型训练
- `main_optimized.py` - 优化版GUI应用  
- `优化版使用指南.md` - 详细使用说明

### v1.1 - 兼容性修复
- **修复了PySide6兼容性问题**: 更新了QImage数据处理方法，解决了`memoryview`对象没有`asstring`属性的错误
- **优化图像转换流程**: 使用更现代的`QImage.convertToFormat()`和`constBits()`方法
- **提升稳定性**: 确保在不同版本的PySide6下都能正常工作

### 技术细节
原来的代码使用了已弃用的`bits().asstring()`方法：
```python
# 旧方法（已弃用）
buffer = self.image.bits().asstring(self.image.sizeInBytes())
pil_image = Image.frombuffer('RGBA', self.image.size().toTuple(), buffer, 'raw', 'RGBA', 0, 1)
```

新的代码使用了推荐的方法：
```python
# 新方法（推荐）
qimage_rgb = self.image.convertToFormat(QImage.Format.Format_RGB888)
ptr = qimage_rgb.constBits()
arr = np.array(ptr).reshape(height, width, 3)
pil_image = Image.fromarray(arr, 'RGB')
```
