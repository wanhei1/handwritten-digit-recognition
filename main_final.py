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
    QTextEdit,
)
from PySide6.QtGui import QPainter, QPen, QImage, QFont
from PySide6.QtCore import Qt, QPoint
import joblib
from PIL import Image
import os


class FinalDrawingCanvas(QWidget):
    """
    最终解决方案的绘画画布
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(280, 280)
        self.image = QImage(self.size(), QImage.Format.Format_RGB32)
        self.image.fill(Qt.GlobalColor.white)
        self.last_point = QPoint()
        self.pen_size = 35  # 非常粗的画笔
        self.pen_color = Qt.GlobalColor.black
        self.setMouseTracking(False)
        self.drawing = False

    def set_pen_size(self, size):
        self.pen_size = size

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.drawImage(0, 0, self.image)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.last_point = event.position().toPoint()
            self.drawing = True
            # 画一个粗点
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
        最终版图像预处理 - 确保产生有意义的特征
        """
        # 转换为numpy数组
        width = self.image.width()
        height = self.image.height()

        qimage_rgb = self.image.convertToFormat(QImage.Format.Format_RGB888)
        ptr = qimage_rgb.constBits()
        arr = np.array(ptr).reshape(height, width, 3)

        # 转换为灰度
        gray = np.mean(arr, axis=2)

        # 找到非白色区域（笔画区域）
        ink_threshold = 200  # 低于这个值认为是笔画
        ink_mask = gray < ink_threshold

        if not np.any(ink_mask):
            # 如果没有笔画，返回全零
            return np.zeros((1, 64)), gray, np.zeros((8, 8))

        # 找到笔画的边界框
        ink_rows = np.any(ink_mask, axis=1)
        ink_cols = np.any(ink_mask, axis=0)

        row_indices = np.where(ink_rows)[0]
        col_indices = np.where(ink_cols)[0]

        # 计算边界
        top, bottom = row_indices[0], row_indices[-1]
        left, right = col_indices[0], col_indices[-1]

        # 计算边界框的中心和大小
        center_row = (top + bottom) // 2
        center_col = (left + right) // 2

        # 确定正方形边界框的大小（取较大的维度，并添加边距）
        box_height = bottom - top + 1
        box_width = right - left + 1
        box_size = max(box_height, box_width)

        # 添加边距（至少30像素）
        margin = max(30, box_size // 4)
        box_size += margin * 2

        # 计算正方形边界框
        half_size = box_size // 2
        new_top = max(0, center_row - half_size)
        new_bottom = min(height - 1, center_row + half_size)
        new_left = max(0, center_col - half_size)
        new_right = min(width - 1, center_col + half_size)

        # 确保是正方形
        actual_height = new_bottom - new_top + 1
        actual_width = new_right - new_left + 1
        target_size = min(actual_height, actual_width)

        # 重新居中
        new_top = center_row - target_size // 2
        new_bottom = new_top + target_size - 1
        new_left = center_col - target_size // 2
        new_right = new_left + target_size - 1

        # 边界检查
        if new_top < 0:
            diff = -new_top
            new_top = 0
            new_bottom = min(height - 1, new_bottom + diff)
        if new_bottom >= height:
            diff = new_bottom - height + 1
            new_bottom = height - 1
            new_top = max(0, new_top - diff)
        if new_left < 0:
            diff = -new_left
            new_left = 0
            new_right = min(width - 1, new_right + diff)
        if new_right >= width:
            diff = new_right - width + 1
            new_right = width - 1
            new_left = max(0, new_left - diff)

        # 裁剪图像
        cropped = gray[new_top : new_bottom + 1, new_left : new_right + 1]

        # 转换为PIL图像并缩放
        pil_image = Image.fromarray(cropped.astype(np.uint8), "L")
        pil_image = pil_image.resize((8, 8), Image.Resampling.LANCZOS)

        # 转换为numpy数组
        img_8x8 = np.array(pil_image)

        # 应用更强的对比度增强
        # 1. 找到最暗和最亮的像素
        min_val = img_8x8.min()
        max_val = img_8x8.max()

        if max_val > min_val:
            # 拉伸对比度到全范围
            enhanced = ((img_8x8 - min_val) / (max_val - min_val) * 255).astype(
                np.uint8
            )
        else:
            enhanced = img_8x8

        # 2. 反转颜色（黑色笔画变成白色数字）
        inverted = 255 - enhanced

        # 3. 归一化到0-16范围（匹配训练数据）
        normalized = (inverted / 255.0) * 16.0

        # 4. 确保有足够的信号强度
        if normalized.max() > 1.0:  # 只有当有明显信号时才进行
            # 进一步增强对比度
            normalized = np.clip(normalized * 1.2, 0, 16)

        # 5. 展平为特征向量
        features = normalized.flatten().reshape(1, -1)

        return features, cropped, normalized


class FinalDigitRecognizerApp(QMainWindow):
    """
    最终解决版本的手写数字识别应用
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle("🎯 最终解决版手写数字识别器 v3.0")
        self.setGeometry(100, 100, 600, 900)

        # 样式
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f8f9fa;
            }
            QPushButton {
                background-color: #007bff;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 15px;
                font-size: 16px;
                font-weight: bold;
                min-height: 20px;
            }
            QPushButton:hover {
                background-color: #0056b3;
            }
            QPushButton:pressed {
                background-color: #004085;
            }
        """)

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QVBoxLayout(self.central_widget)
        self.main_layout.setSpacing(20)
        self.main_layout.setContentsMargins(30, 30, 30, 30)

        # 标题
        title_label = QLabel("🎯 最终解决版数字识别器")
        title_font = QFont()
        title_font.setPointSize(24)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_label.setStyleSheet("color: #007bff; margin-bottom: 10px;")
        self.main_layout.addWidget(title_label)

        # 使用说明
        instructions = QLabel("""
📝 使用说明：
1. 使用粗画笔（30-40px）在画布中央绘制数字
2. 数字要画得大一些，占画布的60-80%
3. 确保笔画粗且清晰
4. 点击识别按钮查看结果
        """)
        instructions.setStyleSheet("""
            background-color: #e3f2fd;
            color: #1565c0;
            padding: 15px;
            border-radius: 8px;
            font-size: 14px;
            line-height: 1.4;
        """)
        self.main_layout.addWidget(instructions)

        # 画布
        canvas_frame = QFrame()
        canvas_frame.setFrameStyle(QFrame.Shape.Box)
        canvas_frame.setStyleSheet("""
            background-color: white;
            border-radius: 20px;
            border: 4px solid #dee2e6;
        """)
        canvas_layout = QVBoxLayout(canvas_frame)
        canvas_layout.setContentsMargins(20, 20, 20, 20)

        self.canvas = FinalDrawingCanvas()
        canvas_layout.addWidget(self.canvas, alignment=Qt.AlignmentFlag.AlignCenter)
        self.main_layout.addWidget(canvas_frame)

        # 画笔控制
        pen_frame = QFrame()
        pen_frame.setStyleSheet("""
            background-color: white;
            border-radius: 10px;
            padding: 15px;
            border: 2px solid #dee2e6;
        """)
        pen_layout = QHBoxLayout(pen_frame)

        pen_label = QLabel("画笔大小:")
        pen_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        pen_layout.addWidget(pen_label)

        self.pen_slider = QSlider(Qt.Orientation.Horizontal)
        self.pen_slider.setRange(20, 50)
        self.pen_slider.setValue(35)
        self.pen_slider.valueChanged.connect(self.canvas.set_pen_size)
        pen_layout.addWidget(self.pen_slider)

        self.pen_size_label = QLabel("35px")
        self.pen_size_label.setStyleSheet(
            "font-weight: bold; color: #007bff; font-size: 14px;"
        )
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

        self.clear_button = QPushButton("🗑️ 清空画板")
        self.clear_button.clicked.connect(self.canvas.clear_canvas)
        self.clear_button.setStyleSheet("""
            QPushButton {
                background-color: #dc3545;
            }
            QPushButton:hover {
                background-color: #c82333;
            }
        """)
        button_layout.addWidget(self.clear_button)

        self.main_layout.addLayout(button_layout)

        # 结果显示
        result_frame = QFrame()
        result_frame.setFrameStyle(QFrame.Shape.Box)
        result_frame.setStyleSheet("""
            background-color: white;
            border-radius: 15px;
            border: 3px solid #28a745;
        """)
        result_layout = QVBoxLayout(result_frame)

        self.result_label = QLabel("等待识别...")
        result_font = QFont()
        result_font.setPointSize(28)
        result_font.setBold(True)
        self.result_label.setFont(result_font)
        self.result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.result_label.setStyleSheet("color: #28a745; padding: 30px;")
        result_layout.addWidget(self.result_label)

        self.confidence_label = QLabel("")
        self.confidence_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.confidence_label.setStyleSheet(
            "color: #6c757d; padding: 15px; font-size: 14px;"
        )
        result_layout.addWidget(self.confidence_label)

        self.main_layout.addWidget(result_frame)

        # 调试信息
        debug_frame = QFrame()
        debug_frame.setStyleSheet("""
            background-color: #f8f9fa;
            border-radius: 8px;
            border: 1px solid #dee2e6;
        """)
        debug_layout = QVBoxLayout(debug_frame)

        debug_title = QLabel("🔧 调试信息")
        debug_title.setStyleSheet("font-weight: bold; color: #495057; padding: 5px;")
        debug_layout.addWidget(debug_title)

        self.debug_text = QTextEdit()
        self.debug_text.setMaximumHeight(100)
        self.debug_text.setStyleSheet("""
            background-color: white;
            border: 1px solid #ced4da;
            border-radius: 4px;
            padding: 8px;
            font-family: 'Courier New', monospace;
            font-size: 11px;
        """)
        debug_layout.addWidget(self.debug_text)

        self.main_layout.addWidget(debug_frame)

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
                self.debug_text.append("✅ 优化模型加载成功")
            elif os.path.exists("handwritten_digit_model.pkl"):
                self.model = joblib.load("handwritten_digit_model.pkl")
                self.debug_text.append("✅ 基础模型加载成功")
            else:
                self.debug_text.append("❌ 未找到模型文件")
                self.result_label.setText("请先训练模型")
        except Exception as e:
            self.debug_text.append(f"❌ 模型加载失败: {e}")

    def predict_digit(self):
        if self.model is None:
            self.result_label.setText("模型未加载")
            return

        try:
            # 清除之前的调试信息
            self.debug_text.clear()

            # 获取处理后的图像数据
            image_data, cropped_img, processed_8x8 = (
                self.canvas.get_image_data_for_prediction()
            )

            # 检查是否有有效输入
            if np.all(image_data == 0):
                self.result_label.setText("请先绘制数字")
                self.debug_text.append("⚠️ 未检测到绘制内容")
                return

            # 调试信息
            self.debug_text.append(
                f"原始数据范围: {image_data.min():.2f} - {image_data.max():.2f}"
            )
            self.debug_text.append(f"8x8矩阵最大值: {processed_8x8.max():.2f}")
            self.debug_text.append("8x8处理后矩阵:")

            # 显示8x8矩阵
            matrix_str = ""
            for row in processed_8x8:
                row_str = " ".join([f"{val:4.1f}" for val in row])
                matrix_str += row_str + "\\n"
            self.debug_text.append(matrix_str)

            # 标准化
            if self.scaler is not None:
                image_data = self.scaler.transform(image_data)
                self.debug_text.append(
                    f"标准化后范围: {image_data.min():.2f} - {image_data.max():.2f}"
                )

            # 预测
            prediction = self.model.predict(image_data)[0]

            # 获取概率
            confidence_text = ""
            if hasattr(self.model, "predict_proba"):
                probs = self.model.predict_proba(image_data)[0]
                confidence = probs.max()
                confidence_text = f"置信度: {confidence:.1%}"

                # 前3预测
                top3 = np.argsort(probs)[-3:][::-1]
                top3_text = " | ".join([f"{i}:{probs[i]:.1%}" for i in top3])
                confidence_text += f"\\n前3预测: {top3_text}"

                # 调试：显示所有概率
                all_probs = " | ".join([f"{i}:{p:.2f}" for i, p in enumerate(probs)])
                self.debug_text.append(f"所有概率: {all_probs}")

            # 更新显示
            self.result_label.setText(f"识别结果: {prediction}")
            self.confidence_label.setText(confidence_text)

            # 颜色编码
            if confidence_text:
                conf_val = (
                    float(confidence_text.split("置信度: ")[1].split("%")[0]) / 100
                )
                if conf_val > 0.7:
                    color = "#28a745"  # 绿色
                    border_color = "#28a745"
                elif conf_val > 0.5:
                    color = "#ffc107"  # 黄色
                    border_color = "#ffc107"
                else:
                    color = "#dc3545"  # 红色
                    border_color = "#dc3545"

                self.result_label.setStyleSheet(f"color: {color}; padding: 30px;")
                # 更新边框颜色
                result_frame = self.result_label.parent()
                result_frame.setStyleSheet(f"""
                    background-color: white;
                    border-radius: 15px;
                    border: 3px solid {border_color};
                """)

        except Exception as e:
            self.result_label.setText(f"识别失败")
            self.debug_text.append(f"❌ 错误: {e}")
            print(f"详细错误: {e}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = FinalDigitRecognizerApp()
    window.show()
    sys.exit(app.exec())
