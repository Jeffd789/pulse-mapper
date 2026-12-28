"""Calibration and masks in projector pixels. No device discovery."""
from pathlib import Path
import json

import cv2 as cv
import numpy as np


def pattern(size):
    width, height = size
    cell = int(min(width / 12, height / 9))
    x, y = (width - 10 * cell) // 2, (height - 7 * cell) // 2
    image = np.full((height, width, 3), 255, np.uint8)
    for i in range(7):
        for j in range(10):
            if (i + j) % 2 == 0:
                image[y+i*cell:y+(i+1)*cell, x+j*cell:x+(j+1)*cell] = 0
    points = [(x + j*cell - .5, y + i*cell - .5) for i in range(1, 7) for j in range(1, 10)]
    return image, np.float32(points)


def align(photo, size):
    """Approximate a flat surface with a camera-to-projector homography."""
    gray = cv.cvtColor(photo, cv.COLOR_BGR2GRAY)
    found, corners = cv.findChessboardCornersSB(gray, (9, 6))
    if not found:
        raise ValueError("Show the entire pattern, reduce glare and retake the photo.")
    rows = corners.reshape(6, 9, 2)
    if rows[0, :, 1].mean() > rows[-1, :, 1].mean():
        rows = rows[::-1]
    if rows[:, 0, 0].mean() > rows[:, -1, 0].mean():
        rows = rows[:, ::-1]
    points = np.ascontiguousarray(rows.reshape(-1, 2))
    target = pattern(size)[1]
    matrix, valid = cv.findHomography(points, target, cv.RANSAC, max(2., size[0] / 400))
    if matrix is None or valid.sum() < 45:
        raise ValueError("Unreliable alignment. Use a flatter area or a straighter photo.")
    return matrix


def check(size, regions):
    if not regions:
        raise ValueError("Draw at least one region.")
    for region in regions:
        p = np.asarray(region, float)
        if (p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all()
                or p.min() < 0 or (p >= size).any() or cv.contourArea(p.astype('f')) < 4):
            raise ValueError("Invalid polygon. Draw inside the projected area.")


def save_map(path, size, regions):
    check(size, regions)
    path.write_text(json.dumps(dict(size=size, regions=regions), indent=2), encoding="utf-8")


def trace(path, image, size):
    """Pick wall polygons on a rectified reference. Nothing is sent to a service."""
    regions = []
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if tuple(saved["size"]) != size:
            raise ValueError("Use a new map file for a different resolution.")
        regions = saved["regions"]
    current = []
    scale = min(1200 / size[0], 730 / size[1], 1.)
    win = "Trace | click: point   Enter: close   Z: undo   S: save   Esc: cancel"
    view = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)

    def click(event, x, y, flags, data):
        if event == cv.EVENT_LBUTTONDOWN:
            current.append([min(int(x/scale), size[0]-1), min(int(y/scale), size[1]-1)])

    cv.namedWindow(win)
    cv.setMouseCallback(win, click)
    try:
        while cv.getWindowProperty(win, cv.WND_PROP_VISIBLE) >= 1:
            overlay = view.copy()
            for region in regions:
                cv.polylines(overlay, [np.int32(np.float32(region)*scale)], True, (120, 255, 10), 2)
            if current:
                pts = np.int32(np.float32(current)*scale)
                cv.polylines(overlay, [pts], False, (0, 140, 255), 2)
                for p in pts:
                    cv.circle(overlay, tuple(p), 4, (0, 140, 255), -1)
            cv.imshow(win, overlay)
            key = cv.waitKey(30) & 255
            if key == 27:
                break
            if key in (13, 10) and len(current) >= 3:
                if cv.contourArea(np.float32(current)) >= 4:
                    regions.append(current.copy())
                    current.clear()
            if key == ord("z"):
                if current:
                    current.pop()
                elif regions:
                    current.extend(regions.pop())
            if key == ord("s") and not current and regions:
                save_map(path, size, regions)
                print("Saved", len(regions), "regions to", path)
                break
    finally:
        cv.destroyAllWindows()


def example(size):
    """Synthetic staggered tile layout with gently irregular edges."""
    rng = np.random.default_rng(815)
    w, h = size
    regions = []
    for row in range(8):
        y = (row + .4) * h / 9
        x = w * (.032 - .07 * (row % 2))
        while x < w * .94:
            left, right = max(w*.032, x), min(.968*w, x + rng.uniform(.095, .192)*w)
            x = right + .011*w
            if right - left < .038*w:
                continue
            top, bottom = y + .014*h, y + .108*h
            d = .012*w
            pts = [[left, top+d], [left+d, top], [right-d, top], [right, top+d],
                   [right, bottom-d], [right-d, bottom], [left+d, bottom], [left, bottom-d]]
            regions.append(np.int32(pts + rng.normal(0, .002*h, (8, 2))).tolist())
    return regions


class Wall:
    def __init__(self, size, regions, mode):
        check(size, regions)
        self.size = size
        self.zones = []
        self.mask = np.zeros(size[::-1], np.uint8)
        for shape in regions:
            pts = np.int32(shape)
            x, y = np.clip(pts.mean(axis=0) / size, 0, .999)
            self.zones.append((pts, x, y))
            cv.fillPoly(self.mask, [pts], 255)
        self.mode = mode

    def draw(self, t, palette, bands, pulse, label=""):
        w, h = self.size
        canvas = np.zeros((h, w, 3), np.uint8)
        thickness = max(2, round(h * .008))
        for pts, x, y in self.zones:
            meter = bands[int(12*x)]
            wave = .5 + .5*np.cos(8*x - 4*y - 3*t)
            lift = .23 + .42*wave + .7*meter + .45*pulse
            base = palette[int(y*3), int(x*6)]
            color = np.minimum(255, base * 255 * lift)
            if self.mode == "fill":
                cv.fillPoly(canvas, [pts], tuple(color*.66))
            cv.polylines(canvas, [pts], True, tuple(color), thickness, cv.LINE_AA)
        blur = cv.resize(canvas, (w//4, h//4), interpolation=cv.INTER_AREA)
        glow = cv.resize(cv.GaussianBlur(blur, (0, 0), max(1, h/190)), (w, h))
        canvas = cv.addWeighted(canvas, 1., glow, .83, 0.)
        if self.mode != "glow":
            canvas[self.mask == 0] = 0
        if label:
            face = cv.FONT_HERSHEY_DUPLEX
            scale = min(h / 320, w * .8 / max(1, cv.getTextSize(label, face, 1, 2)[0][0]))
            a, b = cv.getTextSize(label, face, scale, 2)[0]
            pos = ((w-a)//2, (h+b)//2)
            cv.putText(canvas, label, pos, face, scale, (0, 0, 0), 8, cv.LINE_AA)
            cv.putText(canvas, label, pos, face, scale, (255, 255, 255), 2, cv.LINE_AA)
        return canvas
