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
    QSlider,
    QFrame,
)
from PySide6.QtGui import QPainter, QPen, QImage, QColor, QPixmap, QFont
from PySide6.QtCore import Qt, QPoint, QSize
import joblib  # 用于加载保存的模型
from PIL import Image  # 用于图像处理，如缩放、灰度转换
import os  # 用于检查文件是否存在


class DrawingCanvas(QWidget):
    """
    优化版的绘画画布，支持可调画笔大小
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(280, 280)
        self.image = QImage(self.size(), QImage.Format.Format_RGB32)
        self.image.fill(Qt.GlobalColor.white)
        self.last_point = QPoint()
        self.pen_size = 15  # 默认画笔大小
        self.pen_color = Qt.GlobalColor.black
        self.setMouseTracking(False)
        self.drawing = False

        # 设置样式
        self.setStyleSheet("""
            DrawingCanvas {
                border: 2px solid #cccccc;
                border-radius: 5px;
                background-color: white;
            }
        """)

    def set_pen_size(self, size):
        """设置画笔大小"""
        self.pen_size = size

    def paintEvent(self, event):
        """绘制事件"""
        painter = QPainter(self)
        painter.drawImage(0, 0, self.image)

    def mousePressEvent(self, event):
        """鼠标按下事件"""
        if event.button() == Qt.MouseButton.LeftButton:
            self.last_point = event.position().toPoint()
            self.drawing = True

    def mouseMoveEvent(self, event):
        """鼠标移动事件"""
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
            self.update()

    def mouseReleaseEvent(self, event):
        """鼠标释放事件"""
        if event.button() == Qt.MouseButton.LeftButton:
            self.drawing = False

    def clear_canvas(self):
        """清空画布"""
        self.image.fill(Qt.GlobalColor.white)
        self.update()

    def get_image_data_for_prediction(self):
        """
        优化版图像预处理 - 兼容新的标准化模型
        """
        # 获取图像尺寸
        width = self.image.width()
        height = self.image.height()

        # 将QImage转换为RGB格式
        qimage_rgb = self.image.convertToFormat(QImage.Format.Format_RGB888)
        ptr = qimage_rgb.constBits()
        arr = np.array(ptr).reshape(height, width, 3)

        # 转换为PIL图像并处理
        pil_image = Image.fromarray(arr, "RGB")
        pil_image = pil_image.convert("L")  # 转为灰度

        # 缩放到8x8像素
        pil_image = pil_image.resize((8, 8), Image.Resampling.LANCZOS)

        # 转换为numpy数组
        img_array = np.array(pil_image)

        # 颜色反转和归一化 (适配scikit-learn digits数据集格式)
        # digits数据集: 0=黑色背景, 16=白色数字
        # 我们的画布: 255=白色背景, 0=黑色数字
        processed_array = ((255 - img_array) / 255.0) * 16.0

        # 展平为64维向量
        processed_array = processed_array.flatten().reshape(1, -1)

        return processed_array


class OptimizedDigitRecognizerApp(QMainWindow):
    """
    优化版手写数字识别应用
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle("优化版手写数字识别器 v2.0")
        self.setGeometry(100, 100, 450, 650)

        # 应用样式
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f5f5f5;
            }
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 10px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:pressed {
                background-color: #3d8b40;
            }
            QLabel {
                color: #333333;
            }
        """)

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QVBoxLayout(self.central_widget)
        self.main_layout.setSpacing(15)
        self.main_layout.setContentsMargins(20, 20, 20, 20)

        # 标题
        title_label = QLabel("🎯 优化版手写数字识别器")
        title_font = QFont()
        title_font.setPointSize(18)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.main_layout.addWidget(title_label)

        # 画布
        canvas_frame = QFrame()
        canvas_frame.setFrameStyle(QFrame.Shape.Box)
        canvas_frame.setStyleSheet("background-color: white; border-radius: 10px;")
        canvas_layout = QVBoxLayout(canvas_frame)
        canvas_layout.setContentsMargins(10, 10, 10, 10)

        self.canvas = DrawingCanvas()
        canvas_layout.addWidget(self.canvas, alignment=Qt.AlignmentFlag.AlignCenter)
        self.main_layout.addWidget(canvas_frame)

        # 画笔大小控制
        pen_frame = QFrame()
        pen_layout = QHBoxLayout(pen_frame)

        pen_label = QLabel("画笔大小:")
        pen_layout.addWidget(pen_label)

        self.pen_slider = QSlider(Qt.Orientation.Horizontal)
        self.pen_slider.setRange(5, 30)
        self.pen_slider.setValue(15)
        self.pen_slider.valueChanged.connect(self.canvas.set_pen_size)
        pen_layout.addWidget(self.pen_slider)

        self.pen_size_label = QLabel("15px")
        self.pen_slider.valueChanged.connect(
            lambda v: self.pen_size_label.setText(f"{v}px")
        )
        pen_layout.addWidget(self.pen_size_label)

        self.main_layout.addWidget(pen_frame)

        # 按钮区域
        button_layout = QHBoxLayout()

        self.predict_button = QPushButton("🔍 识别数字")
        self.predict_button.clicked.connect(self.predict_digit)
        button_layout.addWidget(self.predict_button)

        self.clear_button = QPushButton("🗑️ 清空画板")
        self.clear_button.clicked.connect(self.canvas.clear_canvas)
        self.clear_button.setStyleSheet("""
            QPushButton {
                background-color: #f44336;
            }
            QPushButton:hover {
                background-color: #d32f2f;
            }
            QPushButton:pressed {
                background-color: #b71c1c;
            }
        """)
        button_layout.addWidget(self.clear_button)

        self.main_layout.addLayout(button_layout)

        # 结果显示区域
        result_frame = QFrame()
        result_frame.setFrameStyle(QFrame.Shape.Box)
        result_frame.setStyleSheet("""
            background-color: white; 
            border-radius: 10px;
            border: 2px solid #e0e0e0;
        """)
        result_layout = QVBoxLayout(result_frame)

        self.result_label = QLabel("请在画板上绘制一个数字！")
        result_font = QFont()
        result_font.setPointSize(20)
        result_font.setBold(True)
        self.result_label.setFont(result_font)
        self.result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.result_label.setStyleSheet("color: #2196F3; padding: 20px;")
        result_layout.addWidget(self.result_label)

        self.confidence_label = QLabel("")
        self.confidence_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.confidence_label.setStyleSheet("color: #666666; padding: 10px;")
        result_layout.addWidget(self.confidence_label)

        self.main_layout.addWidget(result_frame)

        # 状态信息
        self.status_label = QLabel("正在加载模型...")
        self.status_label.setStyleSheet("color: #666666; font-size: 12px;")
        self.main_layout.addWidget(self.status_label)

        self.main_layout.addStretch()

        # 加载模型
        self.model = None
        self.scaler = None
        self.model_info = None
        self.load_optimized_model()

    def load_optimized_model(self):
        """加载优化后的模型"""
        try:
            # 检查优化模型文件
            if os.path.exists("optimized_handwritten_digit_model.pkl"):
                model_file = "optimized_handwritten_digit_model.pkl"
                scaler_file = "feature_scaler.pkl"
                info_file = "model_info.pkl"

                self.model = joblib.load(model_file)

                if os.path.exists(scaler_file):
                    self.scaler = joblib.load(scaler_file)

                if os.path.exists(info_file):
                    self.model_info = joblib.load(info_file)

                self.status_label.setText(
                    f"✅ 优化模型加载成功! (准确率: {self.model_info.get('accuracy', 'N/A'):.3f})"
                )

            elif os.path.exists("handwritten_digit_model.pkl"):
                # 回退到原始模型
                self.model = joblib.load("handwritten_digit_model.pkl")
                self.status_label.setText("✅ 原始模型加载成功!")

            else:
                self.status_label.setText(
                    "❌ 未找到模型文件! 请先运行 model_optimized.py"
                )
                self.result_label.setText("请先训练模型!")

        except Exception as e:
            self.status_label.setText(f"❌ 模型加载失败: {e}")
            self.result_label.setText("模型加载失败!")

    def predict_digit(self):
        """进行数字识别"""
        if self.model is None:
            self.result_label.setText("模型未加载!")
            return

        try:
            # 获取预处理后的图像数据
            image_data = self.canvas.get_image_data_for_prediction()

            # 如果有标准化器，则使用它
            if self.scaler is not None:
                image_data = self.scaler.transform(image_data)

            # 预测
            prediction = self.model.predict(image_data)[0]

            # 如果模型支持概率预测，获取置信度
            confidence_text = ""
            if hasattr(self.model, "predict_proba"):
                probabilities = self.model.predict_proba(image_data)[0]
                confidence = probabilities.max()
                confidence_text = f"置信度: {confidence:.1%}"

                # 显示前3个最可能的预测
                top3_indices = np.argsort(probabilities)[-3:][::-1]
                top3_text = " | ".join(
                    [f"{i}: {probabilities[i]:.1%}" for i in top3_indices]
                )
                confidence_text += f"\n前3预测: {top3_text}"

            # 更新显示
            self.result_label.setText(f"识别结果: {prediction}")
            self.confidence_label.setText(confidence_text)

            # 根据置信度调整颜色
            if confidence_text and "置信度" in confidence_text:
                conf_value = (
                    float(confidence_text.split("置信度: ")[1].split("%")[0]) / 100
                )
                if conf_value > 0.8:
                    color = "#4CAF50"  # 绿色 - 高置信度
                elif conf_value > 0.6:
                    color = "#FF9800"  # 橙色 - 中等置信度
                else:
                    color = "#f44336"  # 红色 - 低置信度
                self.result_label.setStyleSheet(f"color: {color}; padding: 20px;")

        except Exception as e:
            self.result_label.setText(f"识别失败: {e}")
            self.confidence_label.setText("")
            print(f"预测错误: {e}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = OptimizedDigitRecognizerApp()
    window.show()
    sys.exit(app.exec())
