"""Convert decoded infrared samples to the detector's 8-bit BGR input."""
import cv2
import numpy as np


def render_ir(frame):
    if frame.dtype == np.uint16:
        # Scale before quantization to preserve contrast in narrow sensor ranges.
        frame = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    elif frame.dtype != np.uint8:
        raise ValueError("IR input must be unsigned 8-bit or 16-bit")
    if frame.ndim == 2 or frame.shape[2] == 1:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    if frame.shape[2] != 3:
        raise ValueError("Unsupported infrared channel layout")
    return frame
