import cv2
import numpy as np

def extract_error_mask(ref_path, draw_path):
    ref = cv2.imread(ref_path, 0)
    draw = cv2.imread(draw_path, 0)

    ref_edges = cv2.Canny(ref, 50, 150)
    draw_edges = cv2.Canny(draw, 50, 150)

    diff = cv2.absdiff(ref_edges, draw_edges)
    _, mask = cv2.threshold(diff, 50, 255, cv2.THRESH_BINARY)

    return mask, ref_edges
