import sys
import numpy as np
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QLabel,
    QSizePolicy,
)
from PySide6.QtGui import QPainter, QPen, QImage, QColor, QPixmap
from PySide6.QtCore import Qt, QPoint, QSize
import joblib  # 用于加载保存的模型
from PIL import Image  # 用于图像处理，如缩放、灰度转换
import os  # 用于检查文件是否存在


class DrawingCanvas(QWidget):
    """
    一个自定义的QWidget，用作数字绘画的画布。
    用户可以在上面用鼠标画图。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(280, 280)  # 设定固定大小，便于绘制和预览
        self.image = QImage(self.size(), QImage.Format_RGB32)
        self.image.fill(Qt.GlobalColor.white)  # 初始画布为白色背景
        self.last_point = QPoint()
        self.pen_size = 20  # 画笔粗细，模拟粗笔触以便识别
        self.pen_color = Qt.GlobalColor.black  # 黑色画笔

        # 设置鼠标追踪，即使鼠标不按下也能触发mouseMoveEvent，但我们只在按下时绘制
        self.setMouseTracking(False)
        self.drawing = False

    def paintEvent(self, event):
        """当QWidget需要绘制时被调用，用于绘制图像。"""
        painter = QPainter(self)
        painter.drawImage(0, 0, self.image)

    def mousePressEvent(self, event):
        """鼠标按下事件，开始绘制。"""
        if event.button() == Qt.MouseButton.LeftButton:
            self.last_point = event.position().toPoint()
            self.drawing = True

    def mouseMoveEvent(self, event):
        """鼠标移动事件，进行绘制。"""
        if (event.buttons() & Qt.MouseButton.LeftButton) and self.drawing:
            painter = QPainter(self.image)
            painter.setPen(
                QPen(
                    self.pen_color,
                    self.pen_size,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                )
            )
            painter.drawLine(self.last_point, event.position().toPoint())
            self.last_point = event.position().toPoint()
            self.update()  # 更新QWidget，触发paintEvent重绘

    def mouseReleaseEvent(self, event):
        """鼠标释放事件，停止绘制。"""
        if event.button() == Qt.MouseButton.LeftButton:
            self.drawing = False

    def clear_canvas(self):
        """清空画布。"""
        self.image.fill(Qt.GlobalColor.white)
        self.update()

    def get_image_data_for_prediction(self):
        """
        获取画布图像数据，并将其预处理成Scikit-learn模型所需的格式。
        - 缩放到 8x8 像素。
        - 转换为灰度。
        - 颜色反转（黑色数字在白色背景 -> 白色数字在黑色背景）。
        - 归一化到 0-16 范围。
        - 展平为 1x64 的 NumPy 数组。
        """
        # 将 QImage 转换为 PIL Image
        # 使用新的方法处理QImage数据
        width = self.image.width()
        height = self.image.height()

        # 将QImage转换为RGB格式，然后转换为numpy数组
        qimage_rgb = self.image.convertToFormat(QImage.Format.Format_RGB888)
        ptr = qimage_rgb.constBits()
        arr = np.array(ptr).reshape(height, width, 3)  # RGB 3通道

        # 将numpy数组转换为PIL图像
        pil_image = Image.fromarray(arr, "RGB")

        # 转换为灰度图
        pil_image = pil_image.convert("L")  # 'L' 代表灰度

        # 缩放图像到 8x8 像素
        # Image.LANCZOS 是一个高质量的下采样滤波器
        pil_image = pil_image.resize((8, 8), Image.Resampling.LANCZOS)

        # 将PIL图像转换为NumPy数组
        img_array = np.array(pil_image)

        # 对像素值进行处理：
        # 1. 颜色反转：digits数据集是白色数字在黑色背景上 (0是黑，16是白)。
        #    我们的画板是黑色笔迹在白色背景上 (0是黑，255是白)。
        #    所以需要反转颜色： new_val = 255 - old_val
        # 2. 归一化：将 0-255 范围缩放到 0-16 范围。
        #    new_val_scaled = (new_val / 255.0) * 16.0
        # 组合起来： (255 - old_val) / 255.0 * 16.0
        processed_array = ((255 - img_array) / 255.0) * 16.0

        # 将其展平为 (1, 64) 的数组，符合Scikit-learn模型的输入要求
        processed_array = processed_array.flatten().reshape(1, -1)

        return processed_array


class DigitRecognizerApp(QMainWindow):
    """
    主应用程序窗口，包含画板、按钮和结果显示。
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle("手写数字识别器")
        self.setGeometry(100, 100, 400, 500)  # x, y, width, height

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QVBoxLayout(self.central_widget)

        # 1. 画布区域
        self.canvas = DrawingCanvas()
        self.main_layout.addWidget(self.canvas, alignment=Qt.AlignmentFlag.AlignCenter)

        # 2. 按钮区域
        self.button_layout = QHBoxLayout()
        self.predict_button = QPushButton("识别数字")
        self.predict_button.clicked.connect(self.predict_digit)
        self.button_layout.addWidget(self.predict_button)

        self.clear_button = QPushButton("清空画板")
        self.clear_button.clicked.connect(self.canvas.clear_canvas)
        self.button_layout.addWidget(self.clear_button)

        self.main_layout.addLayout(self.button_layout)

        # 3. 结果显示区域
        self.result_label = QLabel("请在画板上绘制一个数字！")
        self.result_label.setFont(self.result_label.font())
        font = self.result_label.font()
        font.setPointSize(24)  # 增大字体
        self.result_label.setFont(font)
        self.result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.result_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.main_layout.addWidget(self.result_label)
        self.main_layout.addStretch()  # 添加一个伸缩器，让内容靠上

        # 4. 加载预训练的模型
        self.model = None
        self.load_trained_model()

    def load_trained_model(self):
        """加载预先训练好的手写数字识别模型。"""
        model_filename = "handwritten_digit_model.pkl"
        print(f"--- 正在加载预训练模型: {model_filename} ---")

        try:
            # 检查模型文件是否存在
            if not os.path.exists(model_filename):
                print(f"错误: 模型文件 '{model_filename}' 不存在！")
                print("请先运行 model.py 来训练并保存模型。")
                self.result_label.setText(
                    "模型文件不存在！请先运行 model.py 训练模型。"
                )
                return

            # 加载模型
            self.model = joblib.load(model_filename)
            print("--- 模型加载完成 ---")
            print("准备就绪，可以开始识别手写数字！")

        except Exception as e:
            print(f"模型加载失败: {e}")
            self.result_label.setText(f"模型加载失败: {e}")

    def load_and_train_model(self):
        """加载手写数字数据集并训练K-近邻分类器。"""
        print("--- 正在加载并训练Scikit-learn模型 ---")
        try:
            digits = load_digits()  # [1]
            X = digits.data  # [1]
            y = digits.target  # [1]

            # 拆分训练集和测试集 (这里我们只用训练集训练，测试集不用于GUI预测)
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )  # [2]

            self.model = KNeighborsClassifier(n_neighbors=3)  # [3]
            self.model.fit(X_train, y_train)  # [3]

            # 评估一下模型在测试集上的表现 (可选，仅用于验证模型训练效果)
            accuracy = self.model.score(X_test, y_test)  # [4]
            print(f"模型在内置测试集上的准确率: {accuracy:.2f}")
            print("--- 模型训练完成 ---")
        except Exception as e:
            print(f"模型加载或训练失败: {e}")
            self.result_label.setText("模型加载失败！")

    def predict_digit(self):
        """当“识别数字”按钮被点击时调用，进行数字识别。"""
        if self.model is None:
            self.result_label.setText("模型未加载！")
            return

        # 获取预处理后的图像数据
        processed_image_data = self.canvas.get_image_data_for_prediction()

        try:
            # 使用训练好的模型进行预测
            prediction = self.model.predict(processed_image_data)  # [5]
            predicted_digit = prediction[0]
            self.result_label.setText(f"您画的是: {predicted_digit}")
        except Exception as e:
            self.result_label.setText(f"识别失败: {e}")
            print(f"预测错误: {e}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = DigitRecognizerApp()
    window.show()
    sys.exit(app.exec())
