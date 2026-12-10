"""Face detection for the demo and for cropping external datasets.

OpenCV's Haar cascade (Viola & Jones) ships with opencv-python, runs in real
time on a laptop CPU, and needs no model download. It only finds roughly
frontal faces, which matches the FER2013 training distribution anyway.
"""

from __future__ import annotations

import numpy as np

from fer.data.transforms import expand_box


class FaceDetector:
    def __init__(self, min_size: int = 60, scale_factor: float = 1.1, min_neighbors: int = 5):
        import cv2

        self._cv2 = cv2
        self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if self.cascade.empty():
            raise RuntimeError("could not load OpenCV's Haar cascade")
        self.min_size = min_size
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors

    def detect(self, image: np.ndarray, bgr: bool = True) -> list[tuple[int, int, int, int]]:
        """Face boxes ``(x, y, w, h)``, largest first."""
        cv2 = self._cv2
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY if bgr else cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        boxes = self.cascade.detectMultiScale(
            cv2.equalizeHist(gray), scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors, minSize=(self.min_size, self.min_size),
        )
        return sorted((tuple(int(v) for v in b) for b in boxes), key=lambda b: b[2] * b[3], reverse=True)

    def largest_crop(self, image: np.ndarray, margin: float = 0.1, bgr: bool = True):
        """Crop of the largest face (with margin) and its box, or ``(None, None)``."""
        boxes = self.detect(image, bgr=bgr)
        if not boxes:
            return None, None
        h, w = image.shape[:2]
        x, y, bw, bh = expand_box(*boxes[0], margin=margin, frame_w=w, frame_h=h)
        return image[y:y + bh, x:x + bw], (x, y, bw, bh)
