import cv2
import numpy as np

def draw_correct_strokes(ref_path, draw_path, output_path="corrected_output.png"):
    ref = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE)
    draw = cv2.imread(draw_path, cv2.IMREAD_GRAYSCALE)

    ref = cv2.resize(ref, (224, 224))
    draw = cv2.resize(draw, (224, 224))

    # 1️⃣ Extract strokes
    edges_ref = cv2.Canny(ref, 50, 150)
    edges_draw = cv2.Canny(draw, 50, 150)

    # 2️⃣ Missing strokes (teacher correction)
    correct_strokes = cv2.subtract(edges_ref, edges_draw)

    # 3️⃣ Clean strokes
    kernel = np.ones((2,2), np.uint8)
    correct_strokes = cv2.morphologyEx(correct_strokes, cv2.MORPH_OPEN, kernel)

    # 4️⃣ Overlay on drawn image
    output = cv2.cvtColor(draw, cv2.COLOR_GRAY2BGR)
    output[correct_strokes > 0] = [255, 0, 0]   # 🔵 Blue correction strokes

    cv2.imwrite(output_path, output)
    return output_path
