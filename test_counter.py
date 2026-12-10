"""Local checks: synthetic photos with known object counts."""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import counter_engine  # noqa: E402


def encode(image):
    ok, buf = cv2.imencode(".jpg", image)
    assert ok
    return buf.tobytes()


def test_demo_tray_counts_eighteen():
    summary, _ = counter_engine.count_objects(
        counter_engine.make_demo_image())
    assert summary["count"] == 18, summary["count"]


def test_dark_coins_on_light_table():
    image = np.full((500, 800, 3), 240, dtype=np.uint8)
    centres = [(120, 120), (300, 110), (480, 130), (660, 115),
               (200, 330), (420, 340), (620, 325)]
    for cx, cy in centres:
        cv2.circle(image, (cx, cy), 45, (40, 40, 40), -1)
    summary, _ = counter_engine.count_objects(encode(image), mode="dark")
    assert summary["count"] == 7, summary["count"]


def test_light_items_on_dark_tray():
    image = np.full((500, 800, 3), 25, dtype=np.uint8)
    for cx in (140, 330, 520, 690):
        cv2.rectangle(image, (cx - 45, 200), (cx + 45, 300),
                      (235, 235, 235), -1)
    summary, _ = counter_engine.count_objects(encode(image), mode="light")
    assert summary["count"] == 4, summary["count"]


def test_blank_photo_counts_zero():
    image = np.full((400, 600, 3), 240, dtype=np.uint8)
    summary, _ = counter_engine.count_objects(encode(image))
    assert summary["count"] == 0, summary["count"]


def test_bad_file_raises():
    try:
        counter_engine.count_objects(b"not an image")
    except ValueError:
        return
    raise AssertionError("expected ValueError for a bad file")


if __name__ == "__main__":
    test_demo_tray_counts_eighteen()
    test_dark_coins_on_light_table()
    test_light_items_on_dark_tray()
    test_blank_photo_counts_zero()
    test_bad_file_raises()
    print("All CountVision checks passed.")
