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
    QSlider,
    QFrame,
    QCheckBox,
)
from PySide6.QtGui import QPainter, QPen, QImage, QFont
from PySide6.QtCore import Qt, QPoint
import joblib
from PIL import Image, ImageFilter
import os


class ImprovedDrawingCanvas(QWidget):
    """
    改进版绘画画布 - 修复识别问题
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(280, 280)
        self.image = QImage(self.size(), QImage.Format.Format_RGB32)
        self.image.fill(Qt.GlobalColor.white)
        self.last_point = QPoint()
        self.pen_size = 25  # 增大默认画笔
        self.pen_color = Qt.GlobalColor.black
        self.setMouseTracking(False)
        self.drawing = False
        self.enhance_mode = True  # 增强模式

        self.setStyleSheet("""
            ImprovedDrawingCanvas {
                border: 2px solid #cccccc;
                border-radius: 5px;
                background-color: white;
            }
        """)

    def set_pen_size(self, size):
        """设置画笔大小"""
        self.pen_size = size

    def set_enhance_mode(self, enabled):
        """设置增强模式"""
        self.enhance_mode = enabled

    def paintEvent(self, event):
        """绘制事件"""
        painter = QPainter(self)
        painter.drawImage(0, 0, self.image)

    def mousePressEvent(self, event):
        """鼠标按下事件"""
        if event.button() == Qt.MouseButton.LeftButton:
            self.last_point = event.position().toPoint()
            self.drawing = True
            # 在按下的位置画一个点
            self.draw_point(self.last_point)

    def mouseMoveEvent(self, event):
        """鼠标移动事件"""
        if (event.buttons() & Qt.MouseButton.LeftButton) and self.drawing:
            current_point = event.position().toPoint()
            self.draw_line(self.last_point, current_point)
            self.last_point = current_point

    def mouseReleaseEvent(self, event):
        """鼠标释放事件"""
        if event.button() == Qt.MouseButton.LeftButton:
            self.drawing = False

    def draw_point(self, point):
        """在指定位置画点"""
        painter = QPainter(self.image)
        painter.setPen(
            QPen(
                self.pen_color,
                self.pen_size,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
            )
        )
        painter.drawPoint(point)
        self.update()

    def draw_line(self, start, end):
        """画线"""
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
        painter.drawLine(start, end)
        self.update()

    def clear_canvas(self):
        """清空画布"""
        self.image.fill(Qt.GlobalColor.white)
        self.update()

    def get_image_data_for_prediction(self):
        """
        改进版图像预处理 - 更好地匹配训练数据
        """
        # 获取图像尺寸
        width = self.image.width()
        height = self.image.height()

        # 转换为RGB格式
        qimage_rgb = self.image.convertToFormat(QImage.Format.Format_RGB888)
        ptr = qimage_rgb.constBits()
        arr = np.array(ptr).reshape(height, width, 3)

        # 转换为PIL图像
        pil_image = Image.fromarray(arr, "RGB")
        pil_image = pil_image.convert("L")

        # 增强处理
        if self.enhance_mode:
            # 1. 轻微模糊以减少噪声
            pil_image = pil_image.filter(ImageFilter.GaussianBlur(radius=1))

            # 2. 增强对比度
            img_array = np.array(pil_image)

            # 找到图像的边界框（非白色区域）
            non_white = img_array < 250
            if np.any(non_white):
                rows = np.any(non_white, axis=1)
                cols = np.any(non_white, axis=0)
                rmin, rmax = np.where(rows)[0][[0, -1]]
                cmin, cmax = np.where(cols)[0][[0, -1]]

                # 添加一些边距
                margin = 20
                rmin = max(0, rmin - margin)
                rmax = min(height, rmax + margin)
                cmin = max(0, cmin - margin)
                cmax = min(width, cmax + margin)

                # 裁剪到内容区域
                cropped = img_array[rmin : rmax + 1, cmin : cmax + 1]

                # 转换回PIL图像
                pil_image = Image.fromarray(cropped)

        # 缩放到8x8像素
        pil_image = pil_image.resize((8, 8), Image.Resampling.LANCZOS)

        # 转换为numpy数组
        img_array = np.array(pil_image)

        # 改进的颜色反转和归一化
        # 确保有足够的对比度
        min_val = img_array.min()
        max_val = img_array.max()

        if max_val > min_val:
            # 归一化到0-255范围
            img_array = ((img_array - min_val) / (max_val - min_val) * 255).astype(
                np.uint8
            )

        # 颜色反转: 黑色笔迹 -> 白色数字
        inverted = 255 - img_array

        # 缩放到0-16范围（匹配digits数据集）
        processed_array = (inverted / 255.0) * 16.0

        # 确保有足够的信号强度
        if processed_array.max() < 8:  # 如果信号太弱，增强它
            processed_array = (
                processed_array * (12.0 / processed_array.max())
                if processed_array.max() > 0
                else processed_array
            )

        # 展平为64维向量
        processed_array = processed_array.flatten().reshape(1, -1)

        return processed_array


class FixedDigitRecognizerApp(QMainWindow):
    """
    修复版手写数字识别应用
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle("修复版手写数字识别器 v2.1")
        self.setGeometry(100, 100, 450, 700)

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
        """)

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QVBoxLayout(self.central_widget)
        self.main_layout.setSpacing(15)
        self.main_layout.setContentsMargins(20, 20, 20, 20)

        # 标题
        title_label = QLabel("🔧 修复版手写数字识别器")
        title_font = QFont()
        title_font.setPointSize(18)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.main_layout.addWidget(title_label)

        # 提示信息
        tip_label = QLabel("💡 提示：请画粗一些，在画布中央绘制数字")
        tip_label.setStyleSheet("color: #666666; font-size: 12px; padding: 5px;")
        tip_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.main_layout.addWidget(tip_label)

        # 画布
        canvas_frame = QFrame()
        canvas_frame.setFrameStyle(QFrame.Shape.Box)
        canvas_frame.setStyleSheet("background-color: white; border-radius: 10px;")
        canvas_layout = QVBoxLayout(canvas_frame)
        canvas_layout.setContentsMargins(10, 10, 10, 10)

        self.canvas = ImprovedDrawingCanvas()
        canvas_layout.addWidget(self.canvas, alignment=Qt.AlignmentFlag.AlignCenter)
        self.main_layout.addWidget(canvas_frame)

        # 画笔设置
        settings_frame = QFrame()
        settings_layout = QVBoxLayout(settings_frame)

        # 画笔大小
        pen_layout = QHBoxLayout()
        pen_label = QLabel("画笔大小:")
        pen_layout.addWidget(pen_label)

        self.pen_slider = QSlider(Qt.Orientation.Horizontal)
        self.pen_slider.setRange(10, 40)
        self.pen_slider.setValue(25)
        self.pen_slider.valueChanged.connect(self.canvas.set_pen_size)
        pen_layout.addWidget(self.pen_slider)

        self.pen_size_label = QLabel("25px")
        self.pen_slider.valueChanged.connect(
            lambda v: self.pen_size_label.setText(f"{v}px")
        )
        pen_layout.addWidget(self.pen_size_label)

        settings_layout.addLayout(pen_layout)

        # 增强模式
        self.enhance_checkbox = QCheckBox("图像增强模式 (推荐)")
        self.enhance_checkbox.setChecked(True)
        self.enhance_checkbox.toggled.connect(self.canvas.set_enhance_mode)
        settings_layout.addWidget(self.enhance_checkbox)

        self.main_layout.addWidget(settings_frame)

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
        """)
        button_layout.addWidget(self.clear_button)

        self.main_layout.addLayout(button_layout)

        # 结果显示
        result_frame = QFrame()
        result_frame.setFrameStyle(QFrame.Shape.Box)
        result_frame.setStyleSheet(
            "background-color: white; border-radius: 10px; border: 2px solid #e0e0e0;"
        )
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
        self.confidence_label.setStyleSheet(
            "color: #666666; padding: 10px; font-size: 12px;"
        )
        result_layout.addWidget(self.confidence_label)

        self.main_layout.addWidget(result_frame)

        # 状态信息
        self.status_label = QLabel("正在加载模型...")
        self.status_label.setStyleSheet("color: #666666; font-size: 12px;")
        self.main_layout.addWidget(self.status_label)

        # 调试信息
        self.debug_label = QLabel("")
        self.debug_label.setStyleSheet("color: #999999; font-size: 10px;")
        self.debug_label.setWordWrap(True)
        self.main_layout.addWidget(self.debug_label)

        self.main_layout.addStretch()

        # 加载模型
        self.model = None
        self.scaler = None
        self.model_info = None
        self.load_model()

    def load_model(self):
        """加载模型"""
        try:
            # 优先加载优化模型
            if os.path.exists("optimized_handwritten_digit_model.pkl"):
                self.model = joblib.load("optimized_handwritten_digit_model.pkl")

                if os.path.exists("feature_scaler.pkl"):
                    self.scaler = joblib.load("feature_scaler.pkl")

                if os.path.exists("model_info.pkl"):
                    self.model_info = joblib.load("model_info.pkl")

                accuracy = (
                    self.model_info.get("accuracy", "N/A") if self.model_info else "N/A"
                )
                self.status_label.setText(
                    f"✅ 优化模型加载成功! (准确率: {accuracy:.3f})"
                )

            elif os.path.exists("handwritten_digit_model.pkl"):
                self.model = joblib.load("handwritten_digit_model.pkl")
                self.status_label.setText("✅ 原始模型加载成功!")

            else:
                self.status_label.setText("❌ 未找到模型文件!")
                self.result_label.setText("请先训练模型!")

        except Exception as e:
            self.status_label.setText(f"❌ 模型加载失败: {e}")

    def predict_digit(self):
        """进行数字识别"""
        if self.model is None:
            self.result_label.setText("模型未加载!")
            return

        try:
            # 获取预处理后的图像数据
            image_data = self.canvas.get_image_data_for_prediction()

            # 显示调试信息
            debug_info = (
                f"图像数据范围: {image_data.min():.2f} - {image_data.max():.2f}"
            )

            # 标准化
            if self.scaler is not None:
                image_data = self.scaler.transform(image_data)
                debug_info += (
                    f" | 标准化后: {image_data.min():.2f} - {image_data.max():.2f}"
                )

            self.debug_label.setText(debug_info)

            # 预测
            prediction = self.model.predict(image_data)[0]

            # 获取置信度
            confidence_text = ""
            if hasattr(self.model, "predict_proba"):
                probabilities = self.model.predict_proba(image_data)[0]
                confidence = probabilities.max()
                confidence_text = f"置信度: {confidence:.1%}"

                # 显示前3个预测
                top3_indices = np.argsort(probabilities)[-3:][::-1]
                top3_text = " | ".join(
                    [f"{i}: {probabilities[i]:.1%}" for i in top3_indices]
                )
                confidence_text += f"\n前3预测: {top3_text}"

            # 更新显示
            self.result_label.setText(f"识别结果: {prediction}")
            self.confidence_label.setText(confidence_text)

            # 颜色编码
            if confidence_text and "置信度" in confidence_text:
                conf_value = (
                    float(confidence_text.split("置信度: ")[1].split("%")[0]) / 100
                )
                if conf_value > 0.8:
                    color = "#4CAF50"
                elif conf_value > 0.6:
                    color = "#FF9800"
                else:
                    color = "#f44336"
                self.result_label.setStyleSheet(f"color: {color}; padding: 20px;")

        except Exception as e:
            self.result_label.setText(f"识别失败: {e}")
            self.confidence_label.setText("")
            print(f"预测错误: {e}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = FixedDigitRecognizerApp()
    window.show()
    sys.exit(app.exec())
