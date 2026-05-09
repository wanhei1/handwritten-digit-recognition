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


class AntiAlways4Canvas(QWidget):
    """
    专门解决"总是预测4"问题的画布
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(320, 320)  # 稍大一些的画布
        self.image = QImage(self.size(), QImage.Format.Format_RGB32)
        self.image.fill(Qt.GlobalColor.white)
        self.last_point = QPoint()
        self.pen_size = 40  # 超粗画笔
        self.pen_color = Qt.GlobalColor.black
        self.setMouseTracking(False)
        self.drawing = False

        self.setStyleSheet("""
            AntiAlways4Canvas {
                border: 3px solid #ff4444;
                border-radius: 10px;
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
            self.draw_point(self.last_point)

    def mouseMoveEvent(self, event):
        if (event.buttons() & Qt.MouseButton.LeftButton) and self.drawing:
            current_point = event.position().toPoint()
            self.draw_line(self.last_point, current_point)
            self.last_point = current_point

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drawing = False

    def draw_point(self, point):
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
        self.image.fill(Qt.GlobalColor.white)
        self.update()

    def get_image_data_for_prediction(self):
        """
        专门解决"总是预测4"问题的图像预处理
        关键：避免产生模型认为的"无效输入"
        """
        # 转换为PIL图像
        width = self.image.width()
        height = self.image.height()

        qimage_rgb = self.image.convertToFormat(QImage.Format.Format_RGB888)
        ptr = qimage_rgb.constBits()
        arr = np.array(ptr).reshape(height, width, 3)

        pil_image = Image.fromarray(arr, "RGB").convert("L")
        img_array = np.array(pil_image)

        # 1. 严格检查绘画内容
        non_white_mask = img_array < 220  # 更宽松的阈值
        non_white_count = np.sum(non_white_mask)

        debug_info = f"有效像素: {non_white_count}"

        if non_white_count < 100:  # 严格要求
            return None, "❌ 请画得更大、更粗！至少需要100个有效像素"

        # 2. 找到真实的内容边界
        if not np.any(non_white_mask):
            return None, "❌ 未检测到绘画内容"

        rows = np.any(non_white_mask, axis=1)
        cols = np.any(non_white_mask, axis=0)

        if not (np.any(rows) and np.any(cols)):
            return None, "❌ 内容边界检测失败"

        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]

        # 3. 确保有足够的内容尺寸
        content_height = rmax - rmin + 1
        content_width = cmax - cmin + 1

        if content_height < 30 or content_width < 30:
            return None, f"❌ 内容太小 ({content_width}x{content_height})，请画得更大！"

        # 4. 智能正方形裁剪，确保数字居中
        max_dim = max(content_height, content_width)
        margin = int(max_dim * 0.4)  # 40%边距

        # 计算正方形区域
        center_r = (rmin + rmax) // 2
        center_c = (cmin + cmax) // 2

        half_size = (max_dim + 2 * margin) // 2

        crop_r1 = max(0, center_r - half_size)
        crop_r2 = min(height, center_r + half_size)
        crop_c1 = max(0, center_c - half_size)
        crop_c2 = min(width, center_c + half_size)

        # 裁剪并确保正方形
        cropped = img_array[crop_r1:crop_r2, crop_c1:crop_c2]

        # 如果不是正方形，填充为正方形
        h, w = cropped.shape
        if h != w:
            size = max(h, w)
            square = np.full((size, size), 255, dtype=np.uint8)  # 白色填充
            start_h = (size - h) // 2
            start_w = (size - w) // 2
            square[start_h : start_h + h, start_w : start_w + w] = cropped
            cropped = square

        # 5. 高质量缩放到8x8
        cropped_pil = Image.fromarray(cropped)
        resized = cropped_pil.resize((8, 8), Image.Resampling.LANCZOS)
        final_array = np.array(resized)

        # 6. 关键：确保特征向量不会被误认为"无效输入"
        # 颜色反转
        inverted = 255 - final_array

        # 归一化到0-16范围
        normalized = (inverted / 255.0) * 16.0

        # 计算特征统计
        min_val = normalized.min()
        max_val = normalized.max()
        std_val = normalized.std()
        mean_val = normalized.mean()

        debug_info += f" | 8x8范围: {min_val:.1f}-{max_val:.1f}"
        debug_info += f" | 均值: {mean_val:.1f}, 标准差: {std_val:.1f}"

        # 关键检查：避免产生"模型偏向4的无效输入"
        if max_val < 4:  # 信号太弱
            return None, "❌ 信号强度不足，请画得更黑更粗！"

        if std_val < 2:  # 变化太小，太均匀
            return None, "❌ 图像过于均匀，请画有特征的数字！"

        if mean_val < 2 or mean_val > 14:  # 平均值异常
            return None, f"❌ 图像亮度异常 (均值: {mean_val:.1f})，请重新绘制！"

        # 进一步增强对比度，确保特征明显
        if max_val < 12:  # 如果最大值偏小，适度增强
            boost_factor = min(2.0, 12.0 / max_val)
            normalized = np.clip(normalized * boost_factor, 0, 16)
            debug_info += f" | 已增强 x{boost_factor:.2f}"

        # 最终特征向量
        feature_vector = normalized.flatten().reshape(1, -1)

        # 最后检查：确保这不是一个"全零类型"或"全均匀类型"的输入
        final_std = feature_vector.std()
        final_max = feature_vector.max()

        debug_info += f" | 最终: std={final_std:.2f}, max={final_max:.2f}"

        if final_std < 1.5:  # 最后的保护
            return None, "❌ 最终特征过于平坦，请画更有特征的数字！"

        return feature_vector, debug_info


class AntiAlways4App(QMainWindow):
    """
    专门解决"总是预测4"问题的应用
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle("🔥 反4专家 - 数字识别器")
        self.setGeometry(100, 100, 500, 900)

        self.setStyleSheet("""
            QMainWindow {
                background-color: #fafafa;
            }
            QPushButton {
                background-color: #ff4444;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 15px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #cc3333;
            }
        """)

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QVBoxLayout(self.central_widget)
        self.main_layout.setSpacing(20)
        self.main_layout.setContentsMargins(25, 25, 25, 25)

        # 标题和说明
        title_label = QLabel("🔥 反4专家 - 彻底解决总是识别为4的问题")
        title_font = QFont()
        title_font.setPointSize(18)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_label.setStyleSheet("color: #ff4444; margin-bottom: 10px;")
        self.main_layout.addWidget(title_label)

        warning_label = QLabel(
            "⚠️ 重要提示：\n• 必须用超粗笔画\n• 数字要画得大且完整\n• 确保画布中央绘制\n• 避免画得太淡或太小"
        )
        warning_label.setStyleSheet("""
            background-color: #fff3cd;
            border-left: 4px solid #ffc107;
            padding: 15px;
            border-radius: 5px;
            color: #856404;
            font-weight: bold;
        """)
        self.main_layout.addWidget(warning_label)

        # 画布
        canvas_frame = QFrame()
        canvas_frame.setStyleSheet(
            "background-color: white; border-radius: 15px; border: 3px solid #ff4444;"
        )
        canvas_layout = QVBoxLayout(canvas_frame)
        canvas_layout.setContentsMargins(20, 20, 20, 20)

        self.canvas = AntiAlways4Canvas()
        canvas_layout.addWidget(self.canvas, alignment=Qt.AlignmentFlag.AlignCenter)
        self.main_layout.addWidget(canvas_frame)

        # 画笔设置
        pen_frame = QFrame()
        pen_layout = QHBoxLayout(pen_frame)

        pen_label = QLabel("🖌️ 画笔大小 (建议40+):")
        pen_label.setStyleSheet("font-weight: bold; color: #333;")
        pen_layout.addWidget(pen_label)

        self.pen_slider = QSlider(Qt.Orientation.Horizontal)
        self.pen_slider.setRange(30, 60)
        self.pen_slider.setValue(40)
        self.pen_slider.valueChanged.connect(self.canvas.set_pen_size)
        pen_layout.addWidget(self.pen_slider)

        self.pen_size_label = QLabel("40px")
        self.pen_slider.valueChanged.connect(
            lambda v: self.pen_size_label.setText(f"{v}px")
        )
        pen_layout.addWidget(self.pen_size_label)

        self.main_layout.addWidget(pen_frame)

        # 按钮
        button_layout = QHBoxLayout()

        self.predict_button = QPushButton("🎯 识别数字 (反4模式)")
        self.predict_button.clicked.connect(self.predict_digit)
        button_layout.addWidget(self.predict_button)

        self.clear_button = QPushButton("🧹 清空重画")
        self.clear_button.clicked.connect(self.clear_and_reset)
        button_layout.addWidget(self.clear_button)

        self.main_layout.addLayout(button_layout)

        # 结果显示
        result_frame = QFrame()
        result_frame.setStyleSheet(
            "background-color: white; border-radius: 15px; border: 2px solid #ddd;"
        )
        result_layout = QVBoxLayout(result_frame)

        self.result_label = QLabel("请用粗笔画一个大数字！")
        result_font = QFont()
        result_font.setPointSize(24)
        result_font.setBold(True)
        self.result_label.setFont(result_font)
        self.result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.result_label.setStyleSheet("color: #666; padding: 30px;")
        result_layout.addWidget(self.result_label)

        self.confidence_label = QLabel("")
        self.confidence_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.confidence_label.setStyleSheet(
            "color: #555; padding: 15px; font-size: 14px;"
        )
        result_layout.addWidget(self.confidence_label)

        self.main_layout.addWidget(result_frame)

        # 调试区
        debug_frame = QFrame()
        debug_frame.setStyleSheet("background-color: #f8f9fa; border-radius: 10px;")
        debug_layout = QVBoxLayout(debug_frame)

        debug_title = QLabel("🔍 反4调试信息")
        debug_title.setStyleSheet("font-weight: bold; color: #495057;")
        debug_layout.addWidget(debug_title)

        self.debug_text = QTextEdit()
        self.debug_text.setMaximumHeight(120)
        self.debug_text.setStyleSheet("""
            QTextEdit {
                background-color: white;
                border: 1px solid #ddd;
                border-radius: 5px;
                padding: 10px;
                font-family: monospace;
                font-size: 11px;
            }
        """)
        debug_layout.addWidget(self.debug_text)

        self.main_layout.addWidget(debug_frame)

        # 状态
        self.status_label = QLabel("正在加载反4专用模型...")
        self.status_label.setStyleSheet(
            "color: #666; font-size: 12px; font-style: italic;"
        )
        self.main_layout.addWidget(self.status_label)

        # 加载模型
        self.model = None
        self.scaler = None
        self.load_model()

    def load_model(self):
        """加载模型"""
        try:
            if os.path.exists("optimized_handwritten_digit_model.pkl"):
                self.model = joblib.load("optimized_handwritten_digit_model.pkl")

                if os.path.exists("feature_scaler.pkl"):
                    self.scaler = joblib.load("feature_scaler.pkl")

                self.status_label.setText("✅ 反4专用模型加载成功!")
            else:
                self.status_label.setText("❌ 未找到模型文件")
        except Exception as e:
            self.status_label.setText(f"❌ 加载失败: {e}")

    def clear_and_reset(self):
        """清空并重置"""
        self.canvas.clear_canvas()
        self.result_label.setText("请用粗笔画一个大数字！")
        self.result_label.setStyleSheet("color: #666; padding: 30px;")
        self.confidence_label.setText("")
        self.debug_text.setText("已清空，等待新的输入...")

    def predict_digit(self):
        """识别数字"""
        if self.model is None:
            self.result_label.setText("模型未加载!")
            return

        try:
            result = self.canvas.get_image_data_for_prediction()

            if result[0] is None:  # 预处理失败
                self.result_label.setText(result[1])
                self.result_label.setStyleSheet("color: #dc3545; padding: 30px;")
                self.confidence_label.setText("")
                self.debug_text.setText("❌ 预处理失败:\n" + result[1])
                return

            image_data, debug_info = result
            self.debug_text.setText("✅ 预处理成功:\n" + debug_info)

            # 标准化
            if self.scaler:
                image_data_scaled = self.scaler.transform(image_data)
                self.debug_text.append(
                    f"\n标准化: {image_data_scaled.min():.2f} 到 {image_data_scaled.max():.2f}"
                )
            else:
                image_data_scaled = image_data

            # 预测
            prediction = self.model.predict(image_data_scaled)[0]

            # 置信度
            if hasattr(self.model, "predict_proba"):
                probabilities = self.model.predict_proba(image_data_scaled)[0]
                confidence = probabilities.max()

                # 特别标注：如果预测为4，显示警告
                if prediction == 4:
                    color = "#ff6b6b"
                    warning = " ⚠️ 注意：预测为4"
                    if confidence < 0.7:
                        warning += "，置信度较低，可能是误判"
                else:
                    color = "#51cf66"
                    warning = " ✅ 非4预测，成功！"

                self.result_label.setText(f"识别结果: {prediction}{warning}")
                self.result_label.setStyleSheet(f"color: {color}; padding: 30px;")

                # 显示详细概率
                top3_indices = np.argsort(probabilities)[-3:][::-1]
                proba_text = f"置信度: {confidence:.1%}\n"
                proba_text += "前3预测: " + " | ".join(
                    [f"{i}: {probabilities[i]:.1%}" for i in top3_indices]
                )
                self.confidence_label.setText(proba_text)

                # 调试信息
                self.debug_text.append(f"\n🎯 预测结果: {prediction}")
                self.debug_text.append(
                    f"概率分布: {[f'{i}:{p:.2f}' for i, p in enumerate(probabilities)]}"
                )

                if prediction == 4:
                    self.debug_text.append("⚠️ 这是一个4的预测！如果不正确，请尝试：")
                    self.debug_text.append(
                        "1. 画得更大更粗  2. 确保数字完整  3. 增加对比度"
                    )

        except Exception as e:
            self.result_label.setText(f"识别失败: {e}")
            self.result_label.setStyleSheet("color: #dc3545; padding: 30px;")
            self.debug_text.setText(f"❌ 错误: {e}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = AntiAlways4App()
    window.show()
    sys.exit(app.exec())
