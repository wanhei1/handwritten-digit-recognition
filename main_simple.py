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
)
from PySide6.QtGui import QPainter, QPen, QImage, QFont
from PySide6.QtCore import Qt, QPoint
import joblib
from PIL import Image
import os


class SimpleDrawingCanvas(QWidget):
    """
    简化版绘画画布 - 重点解决识别问题
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(280, 280)
        self.image = QImage(self.size(), QImage.Format.Format_RGB32)
        self.image.fill(Qt.GlobalColor.white)
        self.last_point = QPoint()
        self.pen_size = 30  # 更大的默认画笔
        self.pen_color = Qt.GlobalColor.black
        self.setMouseTracking(False)
        self.drawing = False

        self.setStyleSheet("""
            SimpleDrawingCanvas {
                border: 2px solid #cccccc;
                border-radius: 5px;
                background-color: white;
            }
        """)

    def set_pen_size(self, size):
        self.pen_size = size

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.drawImage(0, 0, self.image)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.last_point = event.position().toPoint()
            self.drawing = True
            # 画一个点
            painter = QPainter(self.image)
            painter.setPen(
                QPen(
                    self.pen_color,
                    self.pen_size,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                )
            )
            painter.drawPoint(self.last_point)
            self.update()

    def mouseMoveEvent(self, event):
        if (event.buttons() & Qt.MouseButton.LeftButton) and self.drawing:
            current_point = event.position().toPoint()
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
            painter.drawLine(self.last_point, current_point)
            self.last_point = current_point
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drawing = False

    def clear_canvas(self):
        self.image.fill(Qt.GlobalColor.white)
        self.update()

    def get_image_data_for_prediction(self):
        """
        简化但有效的图像预处理
        """
        # 转换为numpy数组
        width = self.image.width()
        height = self.image.height()

        qimage_rgb = self.image.convertToFormat(QImage.Format.Format_RGB888)
        ptr = qimage_rgb.constBits()
        arr = np.array(ptr).reshape(height, width, 3)

        # 转换为灰度
        gray = np.mean(arr, axis=2)

        # 简单的边界检测和裁剪
        # 找到有内容的区域
        threshold = 240  # 非白色阈值
        rows = np.any(gray < threshold, axis=1)
        cols = np.any(gray < threshold, axis=0)

        if np.any(rows) and np.any(cols):
            # 找到边界
            row_indices = np.where(rows)[0]
            col_indices = np.where(cols)[0]

            rmin, rmax = row_indices[0], row_indices[-1]
            cmin, cmax = col_indices[0], col_indices[-1]

            # 添加边距并确保是正方形
            margin = 30
            rmin = max(0, rmin - margin)
            rmax = min(height - 1, rmax + margin)
            cmin = max(0, cmin - margin)
            cmax = min(width - 1, cmax + margin)

            # 确保区域是正方形
            h = rmax - rmin + 1
            w = cmax - cmin + 1
            size = max(h, w)

            # 调整为正方形
            if h < size:
                diff = size - h
                rmin = max(0, rmin - diff // 2)
                rmax = min(height - 1, rmin + size - 1)
            if w < size:
                diff = size - w
                cmin = max(0, cmin - diff // 2)
                cmax = min(width - 1, cmin + size - 1)

            # 裁剪图像
            cropped = gray[rmin : rmax + 1, cmin : cmax + 1]
        else:
            # 如果没有找到内容，使用整个图像
            cropped = gray

        # 转换为PIL图像并缩放到8x8
        pil_image = Image.fromarray(cropped.astype(np.uint8), "L")
        pil_image = pil_image.resize((8, 8), Image.Resampling.LANCZOS)

        # 转换为numpy数组
        img_array = np.array(pil_image)

        # 反转颜色并归一化（黑色笔迹变成白色数字）
        inverted = 255 - img_array
        normalized = (inverted / 255.0) * 16.0

        # 确保有足够的对比度
        if normalized.max() > 0:
            # 拉伸到合适的范围
            normalized = (normalized / normalized.max()) * 16.0

        # 展平
        processed_array = normalized.flatten().reshape(1, -1)

        return processed_array, img_array, normalized


class SimpleDigitRecognizerApp(QMainWindow):
    """
    简化版手写数字识别应用
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle("简化修复版手写数字识别器 v2.2")
        self.setGeometry(100, 100, 500, 750)

        self.setStyleSheet("""
            QMainWindow {
                background-color: #f0f0f0;
            }
            QPushButton {
                background-color: #2196F3;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 12px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #1976D2;
            }
            QPushButton:pressed {
                background-color: #1565C0;
            }
        """)

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QVBoxLayout(self.central_widget)
        self.main_layout.setSpacing(20)
        self.main_layout.setContentsMargins(25, 25, 25, 25)

        # 标题
        title_label = QLabel("🎯 简化修复版数字识别器")
        title_font = QFont()
        title_font.setPointSize(20)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.main_layout.addWidget(title_label)

        # 重要提示
        tip_label = QLabel("⚡ 关键提示：使用粗画笔在画布中央画大一些的数字")
        tip_label.setStyleSheet(
            "color: #E91E63; font-size: 14px; font-weight: bold; padding: 10px; background-color: #FCE4EC; border-radius: 5px;"
        )
        tip_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.main_layout.addWidget(tip_label)

        # 画布
        canvas_frame = QFrame()
        canvas_frame.setFrameStyle(QFrame.Shape.Box)
        canvas_frame.setStyleSheet(
            "background-color: white; border-radius: 15px; border: 3px solid #ddd;"
        )
        canvas_layout = QVBoxLayout(canvas_frame)
        canvas_layout.setContentsMargins(15, 15, 15, 15)

        self.canvas = SimpleDrawingCanvas()
        canvas_layout.addWidget(self.canvas, alignment=Qt.AlignmentFlag.AlignCenter)
        self.main_layout.addWidget(canvas_frame)

        # 画笔大小控制
        pen_frame = QFrame()
        pen_frame.setStyleSheet(
            "background-color: white; border-radius: 10px; padding: 10px;"
        )
        pen_layout = QHBoxLayout(pen_frame)

        pen_label = QLabel("画笔大小:")
        pen_label.setStyleSheet("font-weight: bold;")
        pen_layout.addWidget(pen_label)

        self.pen_slider = QSlider(Qt.Orientation.Horizontal)
        self.pen_slider.setRange(15, 50)
        self.pen_slider.setValue(30)
        self.pen_slider.valueChanged.connect(self.canvas.set_pen_size)
        pen_layout.addWidget(self.pen_slider)

        self.pen_size_label = QLabel("30px")
        self.pen_size_label.setStyleSheet("font-weight: bold; color: #2196F3;")
        self.pen_slider.valueChanged.connect(
            lambda v: self.pen_size_label.setText(f"{v}px")
        )
        pen_layout.addWidget(self.pen_size_label)

        self.main_layout.addWidget(pen_frame)

        # 按钮
        button_layout = QHBoxLayout()

        self.predict_button = QPushButton("🔍 识别数字")
        self.predict_button.clicked.connect(self.predict_digit)
        button_layout.addWidget(self.predict_button)

        self.clear_button = QPushButton("🗑️ 清空")
        self.clear_button.clicked.connect(self.canvas.clear_canvas)
        self.clear_button.setStyleSheet("""
            QPushButton {
                background-color: #FF5722;
            }
            QPushButton:hover {
                background-color: #E64A19;
            }
        """)
        button_layout.addWidget(self.clear_button)

        self.main_layout.addLayout(button_layout)

        # 结果显示
        result_frame = QFrame()
        result_frame.setFrameStyle(QFrame.Shape.Box)
        result_frame.setStyleSheet(
            "background-color: white; border-radius: 15px; border: 2px solid #ddd;"
        )
        result_layout = QVBoxLayout(result_frame)

        self.result_label = QLabel("请绘制一个数字")
        result_font = QFont()
        result_font.setPointSize(24)
        result_font.setBold(True)
        self.result_label.setFont(result_font)
        self.result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.result_label.setStyleSheet("color: #2196F3; padding: 25px;")
        result_layout.addWidget(self.result_label)

        self.confidence_label = QLabel("")
        self.confidence_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.confidence_label.setStyleSheet(
            "color: #666; padding: 15px; font-size: 13px;"
        )
        result_layout.addWidget(self.confidence_label)

        self.main_layout.addWidget(result_frame)

        # 调试信息
        self.debug_label = QLabel("")
        self.debug_label.setStyleSheet("color: #999; font-size: 11px; padding: 5px;")
        self.debug_label.setWordWrap(True)
        self.main_layout.addWidget(self.debug_label)

        # 状态
        self.status_label = QLabel("加载中...")
        self.status_label.setStyleSheet("color: #666; font-size: 12px;")
        self.main_layout.addWidget(self.status_label)

        self.main_layout.addStretch()

        # 加载模型
        self.model = None
        self.scaler = None
        self.load_model()

    def load_model(self):
        try:
            if os.path.exists("optimized_handwritten_digit_model.pkl"):
                self.model = joblib.load("optimized_handwritten_digit_model.pkl")
                if os.path.exists("feature_scaler.pkl"):
                    self.scaler = joblib.load("feature_scaler.pkl")
                self.status_label.setText("✅ 优化模型加载完成")
            elif os.path.exists("handwritten_digit_model.pkl"):
                self.model = joblib.load("handwritten_digit_model.pkl")
                self.status_label.setText("✅ 基础模型加载完成")
            else:
                self.status_label.setText("❌ 请先训练模型")
                self.result_label.setText("未找到模型文件")
        except Exception as e:
            self.status_label.setText(f"❌ 模型加载失败: {e}")

    def predict_digit(self):
        if self.model is None:
            self.result_label.setText("模型未加载")
            return

        try:
            # 获取处理后的图像数据
            image_data, original_8x8, processed_8x8 = (
                self.canvas.get_image_data_for_prediction()
            )

            # 显示8x8矩阵用于调试
            debug_info = f"8x8原始范围: {original_8x8.min()}-{original_8x8.max()} | 处理后范围: {processed_8x8.min():.1f}-{processed_8x8.max():.1f}"

            # 标准化
            if self.scaler is not None:
                image_data = self.scaler.transform(image_data)
                debug_info += (
                    f" | 标准化后: {image_data.min():.2f}-{image_data.max():.2f}"
                )

            self.debug_label.setText(debug_info)

            # 打印8x8矩阵到控制台用于调试
            print("=== 8x8处理后矩阵 ===")
            print(processed_8x8)
            print(
                f"最大值: {processed_8x8.max():.2f}, 最小值: {processed_8x8.min():.2f}"
            )

            # 预测
            prediction = self.model.predict(image_data)[0]

            # 获取概率
            confidence_text = ""
            if hasattr(self.model, "predict_proba"):
                probs = self.model.predict_proba(image_data)[0]
                confidence = probs.max()
                confidence_text = f"置信度: {confidence:.1%}"

                # 显示前3个预测
                top3 = np.argsort(probs)[-3:][::-1]
                top3_text = " | ".join([f"{i}:{probs[i]:.1%}" for i in top3])
                confidence_text += f"\n前3预测: {top3_text}"

            # 更新显示
            self.result_label.setText(f"识别结果: {prediction}")
            self.confidence_label.setText(confidence_text)

            # 根据置信度设置颜色
            if confidence_text:
                conf_val = (
                    float(confidence_text.split("置信度: ")[1].split("%")[0]) / 100
                )
                if conf_val > 0.8:
                    color = "#4CAF50"  # 绿色
                elif conf_val > 0.6:
                    color = "#FF9800"  # 橙色
                else:
                    color = "#F44336"  # 红色
                self.result_label.setStyleSheet(f"color: {color}; padding: 25px;")

        except Exception as e:
            self.result_label.setText(f"识别失败: {e}")
            print(f"错误: {e}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = SimpleDigitRecognizerApp()
    window.show()
    sys.exit(app.exec())
