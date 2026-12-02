"""ProScan core: photo loading, corner detection, perspective warp, scan modes, PDF export.

A Python port of the browser version (OpenCV.js) so it can run on a Streamlit server.
"""
from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image, ImageOps

MAX_SIDE = 4096              # larger photos are reduced to keep memory low
MAX_OUT_PIXELS = 36_000_000  # safety cap for the flattened scan
MODES = {"crisp": "Smart Crisp Scan", "color": "Colour Map Scan", "bw": "High Contrast B&W"}
PAGE_PT = {"a4": (595.28, 841.89), "a3": (841.89, 1190.55)}


# ---------------------------------------------------------------- image I/O
def _flatten(img: Image.Image) -> Image.Image:
    """EXIF rotation applied, transparency turned white, RGB, capped to MAX_SIDE."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.alpha_composite(rgba)
        img = bg
    img = img.convert("RGB")
    k = min(1.0, MAX_SIDE / max(img.size))
    if k < 1:
        img = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
    return img


def load_image(data: bytes) -> np.ndarray:
    """Image bytes -> contiguous RGB uint8 array."""
    return np.ascontiguousarray(np.asarray(_flatten(Image.open(io.BytesIO(data)))))


def normalize_upload(data: bytes) -> bytes:
    """Validate a phone upload and return a compact upright JPEG (raises ValueError if not JPG/PNG)."""
    if not (data.startswith(b"\xff\xd8\xff") or data.startswith(b"\x89PNG")):
        raise ValueError("not a JPG/PNG image")
    try:
        img = _flatten(Image.open(io.BytesIO(data)))
    except Exception as exc:  # corrupt or unsupported file
        raise ValueError("image could not be opened") from exc
    out = io.BytesIO()
    img.save(out, "JPEG", quality=95)
    return out.getvalue()


def to_jpeg(arr: np.ndarray, quality: int = 92) -> bytes:
    out = io.BytesIO()
    Image.fromarray(arr).save(out, "JPEG", quality=quality)
    return out.getvalue()


def to_png(arr: np.ndarray) -> bytes:
    out = io.BytesIO()
    Image.fromarray(arr).save(out, "PNG")
    return out.getvalue()


def shrink(arr: np.ndarray, max_side: int = 1400) -> np.ndarray:
    h, w = arr.shape[:2]
    k = min(1.0, max_side / max(w, h))
    if k >= 1:
        return arr
    return cv2.resize(arr, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- corners
def full_corners(w: int, h: int) -> np.ndarray:
    return np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)


def order_corners(pts) -> np.ndarray:
    """Order as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    srt = pts[np.argsort(ang)]
    first = int(np.argmin(srt.sum(axis=1)))
    return np.roll(srt, -first, axis=0)


def is_convex_quad(p) -> bool:
    p = np.asarray(p, dtype=np.float64)
    signs = []
    for i in range(4):
        a, b, c = p[i], p[(i + 1) % 4], p[(i + 2) % 4]
        signs.append(np.sign((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])))
    return all(s != 0 and s == signs[0] for s in signs)


def detect_corners(rgb: np.ndarray):
    """Find the biggest four-sided shape (paper / map sheet). Returns ordered corners or None."""
    h, w = rgb.shape[:2]
    k = min(1.0, 800 / max(w, h))
    small = rgb if k >= 1 else cv2.resize(rgb, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    image_area = gray.shape[0] * gray.shape[1]
    best_area, best = image_area * 0.2, None
    kernel = np.ones((3, 3), np.uint8)
    for method in ("edges", "threshold"):  # edge based first, then brightness based
        if method == "edges":
            mask = cv2.dilate(cv2.Canny(gray, 50, 150), kernel)
        else:
            _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
            area = abs(cv2.contourArea(approx))
            if len(approx) == 4 and best_area < area < image_area * 0.98 and cv2.isContourConvex(approx):
                best_area = area
                best = approx.reshape(4, 2).astype(np.float64) / k
        if best is not None:
            break
    return None if best is None else order_corners(best)


def rotate_cw(rgb: np.ndarray, corners: np.ndarray):
    """Rotate photo 90 degrees clockwise; corners follow."""
    h = rgb.shape[0]
    new_pts = np.stack([h - corners[:, 1], corners[:, 0]], axis=1)
    return np.ascontiguousarray(np.rot90(rgb, k=-1)), order_corners(new_pts)


# ---------------------------------------------------------------- scanning
def warp(rgb: np.ndarray, corners: np.ndarray) -> np.ndarray:
    tl, tr, br, bl = corners
    dist = lambda a, b: float(np.hypot(*(a - b)))  # noqa: E731
    out_w = max(1, round(max(dist(tl, tr), dist(bl, br))))
    out_h = max(1, round(max(dist(tl, bl), dist(tr, br))))
    s = min(1.0, (MAX_OUT_PIXELS / (out_w * out_h)) ** 0.5)
    out_w, out_h = max(1, round(out_w * s)), max(1, round(out_h * s))
    dst = np.array([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]], np.float32)
    m = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
    return cv2.warpPerspective(rgb, m, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def scan(warped: np.ndarray, mode: str = "crisp", contrast: float = 1.8) -> np.ndarray:
    """Even out the lighting, then crisp / colour / black-and-white. Returns RGB (colour) or 2-D gray."""
    gray = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    k = min(1.0, 1000 / max(w, h))  # estimate paper lighting on a reduced copy (faster)
    small = cv2.resize(gray, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    ksize = max(31, min(small.shape) // 15) | 1
    small = cv2.GaussianBlur(small, (ksize, ksize), 0)
    bg = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    if mode == "color":  # same lighting estimate for R, G, B so hues are kept
        flat = cv2.divide(warped, cv2.cvtColor(bg, cv2.COLOR_GRAY2RGB), scale=235.0)
        a = 1 + (contrast - 1) * 0.4
        return cv2.addWeighted(flat, a, flat, 0, 255 * (1 - a) + 8)
    normalized = cv2.divide(gray, bg, scale=255.0)
    if mode == "crisp":
        blurred = cv2.GaussianBlur(normalized, (0, 0), 1.5)
        sharp = cv2.addWeighted(normalized, 1.6, blurred, -0.6, 0)
        return cv2.addWeighted(sharp, contrast, sharp, 0, 255 * (1 - contrast) + 15)
    _, out = cv2.threshold(normalized, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return out


# ---------------------------------------------------------------- PDF
def build_pdf(pages: list, size: str = "a4") -> bytes:
    """pages: list of (jpeg_bytes, width_px, height_px). size: a4 | a3 | fit."""
    from fpdf import FPDF

    pdf = FPDF(unit="pt")
    pdf.set_auto_page_break(False)
    pdf.set_margin(0)
    for jpeg, w, h in pages:
        if size == "fit":
            pw, ph, margin = w * 0.48, h * 0.48, 0  # 0.48 pt/px = 150 dpi
        else:
            pw, ph = PAGE_PT[size]
            margin = 18
            if w > h:
                pw, ph = ph, pw
        pdf.add_page(format=(pw, ph))
        k = min((pw - 2 * margin) / w, (ph - 2 * margin) / h)
        pdf.image(io.BytesIO(jpeg), x=(pw - w * k) / 2, y=(ph - h * k) / 2, w=w * k, h=h * k)
    return bytes(pdf.output())
