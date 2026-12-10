"""CountVision engine.

Counts separate objects in a photo with classic OpenCV steps:
blur, threshold, clean the mask, split touching objects with a
distance transform, then measure every contour that is left.
"""

import cv2
import numpy as np


def _decode(image_bytes):
    array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("That file could not be read as an image. "
                         "Try a JPG or a PNG photo.")
    # Keep very large phone photos fast without losing small objects.
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest > 1600:
        scale = 1600 / longest
        image = cv2.resize(image, (int(width * scale), int(height * scale)),
                           interpolation=cv2.INTER_AREA)
    return image


def _make_mask(gray, mode):
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    if mode == "dark":
        _, mask = cv2.threshold(blurred, 0, 255,
                                cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    elif mode == "light":
        _, mask = cv2.threshold(blurred, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:  # auto: objects are whichever side covers less of the frame
        _, bright = cv2.threshold(blurred, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = bright if np.count_nonzero(bright) < bright.size / 2 \
            else cv2.bitwise_not(bright)
    # Remove specks first, then close small holes inside objects.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def _split_touching(mask, separation):
    """Use distance-transform peaks as seeds so touching items split."""
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    if distance.max() == 0:
        return mask
    # A higher separation value demands a stronger peak for each object.
    ratio = 0.25 + (separation / 100.0) * 0.45
    _, seeds = cv2.threshold(distance, ratio * distance.max(), 255, 0)
    seeds = np.uint8(seeds)
    count, markers = cv2.connectedComponents(seeds)
    if count <= 2:
        return mask
    markers = markers + 1
    unknown = cv2.subtract(mask, seeds)
    markers[unknown == 255] = 0
    colour = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(colour, markers)
    split = mask.copy()
    split[markers == -1] = 0  # watershed borders become background
    return split


def count_objects(image_bytes, mode="auto", min_area=120, separation=40):
    """Return (summary dict, annotated JPEG bytes)."""
    image = _decode(image_bytes)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = _make_mask(gray, mode)
    mask = _split_touching(mask, separation)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    frame_area = image.shape[0] * image.shape[1]
    objects = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > frame_area * 0.92:
            continue
        perimeter = cv2.arcLength(contour, True)
        circularity = 0.0
        if perimeter > 0:
            circularity = float(4 * np.pi * area / (perimeter * perimeter))
        x, y, w, h = cv2.boundingRect(contour)
        moments = cv2.moments(contour)
        if moments["m00"]:
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])
        else:
            cx, cy = x + w // 2, y + h // 2
        objects.append({
            "area": round(float(area)),
            "perimeter": round(float(perimeter)),
            "circularity": round(min(circularity, 1.0), 2),
            "width": int(w), "height": int(h),
            "box": [int(x), int(y), int(w), int(h)],
            "center": [cx, cy],
            "_contour": contour,
        })

    # Reading order: top to bottom, then left to right.
    objects.sort(key=lambda item: (item["center"][1] // 40,
                                   item["center"][0]))
    areas = [item["area"] for item in objects]
    median_area = float(np.median(areas)) if areas else 0
    for index, item in enumerate(objects, start=1):
        item["id"] = index
        if not median_area:
            item["size_class"] = "Medium"
        elif item["area"] < median_area * 0.65:
            item["size_class"] = "Small"
        elif item["area"] > median_area * 1.5:
            item["size_class"] = "Large"
        else:
            item["size_class"] = "Medium"

    annotated = image.copy()
    for item in objects:
        x, y, w, h = item["box"]
        cx, cy = item["center"]
        cv2.drawContours(annotated, [item["_contour"]], -1,
                         (190, 242, 100), 2)
        cv2.rectangle(annotated, (x, y), (x + w, y + h),
                      (45, 212, 191), 2)
        label = str(item["id"])
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                       0.65, 2)
        cv2.circle(annotated, (cx, cy), max(tw, th) // 2 + 8,
                   (13, 148, 136), -1)
        cv2.putText(annotated, label, (cx - tw // 2, cy + th // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2,
                    cv2.LINE_AA)
        del item["_contour"]

    ok, encoded = cv2.imencode(".jpg", annotated,
                               [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("The result image could not be created.")

    summary = {
        "count": len(objects),
        "objects": objects,
        "average_area": round(float(np.mean(areas))) if areas else 0,
        "median_area": round(median_area),
        "largest_area": max(areas) if areas else 0,
        "smallest_area": min(areas) if areas else 0,
        "coverage_percent": round(100 * sum(areas) / frame_area, 1)
        if areas else 0,
        "image_width": int(image.shape[1]),
        "image_height": int(image.shape[0]),
        "mode": mode,
        "tip": _tip(len(objects)),
    }
    return summary, encoded.tobytes()


def _tip(count):
    if count == 0:
        return ("No objects passed the size filter. Lower the minimum "
                "size or place the items on a plain background with a "
                "strong colour contrast.")
    if count == 1:
        return ("Only one object was found. If items are touching each "
                "other, raise the separation setting and count again.")
    return ("Check the numbered markers against the real items. Spread "
            "touching items apart for the most reliable count.")


def make_demo_image():
    """A clean sample tray so visitors can try the counter at once."""
    image = np.full((720, 1080, 3), (238, 242, 240), dtype=np.uint8)
    rng = np.random.default_rng(7)
    colours = [(38, 92, 180), (30, 160, 140), (220, 120, 40),
               (90, 70, 200), (200, 60, 90)]
    placed = []
    attempts = 0
    while len(placed) < 18 and attempts < 500:
        attempts += 1
        cx, cy = int(rng.integers(80, 1000)), int(rng.integers(80, 640))
        radius = int(rng.integers(28, 52))
        if any((cx - px) ** 2 + (cy - py) ** 2 < (radius + pr + 18) ** 2
               for px, py, pr in placed):
            continue
        placed.append((cx, cy, radius))
        colour = colours[len(placed) % len(colours)]
        cv2.circle(image, (cx, cy), radius, colour, -1)
        cv2.circle(image, (cx - radius // 3, cy - radius // 3),
                   max(6, radius // 4), (255, 255, 255), -1)
    ok, encoded = cv2.imencode(".jpg", image,
                               [cv2.IMWRITE_JPEG_QUALITY, 92])
    return encoded.tobytes() if ok else b""
