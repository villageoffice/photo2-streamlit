"""ProScan Studio - Streamlit version.

Deploy on Streamlit Community Cloud (main file: app.py). The phone sends a photo to the
laptop through the server, so both devices only need internet (or the same Wi-Fi when run
locally) - no IP address typing, no .bat file.
"""
import datetime
import io
import secrets
import socket

import cv2
import numpy as np
import segno
import streamlit as st

import inbox
import scanner as sc

st.set_page_config(page_title="ProScan Studio", page_icon="📄", layout="wide")

CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
CORNER_NAMES = ["Top-left", "Top-right", "Bottom-right", "Bottom-left"]
SEND_ERRORS = {
    "bad_code": "Code not found. Check the 6-character code on the PC screen (the PC page must stay open).",
    "bad_image": "Only JPG or PNG photos work. On iPhone: Settings > Camera > Formats > Most Compatible.",
    "too_big": "Photo is too large (limit 40 MB).",
}


def ss():
    return st.session_state


def init_state():
    ss().setdefault("code", "".join(secrets.choice(CODE_ALPHABET) for _ in range(6)))
    for key, default in {
        "photo": None, "result": None, "pages": [], "status": "", "loaded_id": None,
        "up_n": 0, "cam_n": 0, "studio_n": 0, "pending": None, "sent": 0, "msg": None, "bad_codes": set(),
    }.items():
        ss().setdefault(key, default)


# ------------------------------------------------------------------ photo + corners state
def corners_to_state(c, w, h):
    for i, (x, y) in enumerate(c):
        ss()[f"cx{i}"] = float(np.clip(x / w * 100, 0, 100))
        ss()[f"cy{i}"] = float(np.clip(y / h * 100, 0, 100))


def corners_from_state(w, h):
    return np.array([[ss()[f"cx{i}"] / 100 * w, ss()[f"cy{i}"] / 100 * h] for i in range(4)])


def set_photo(rgb):
    h, w = rgb.shape[:2]
    ss().photo, ss().result = rgb, None
    found = sc.detect_corners(rgb)
    corners_to_state(sc.full_corners(w, h) if found is None else found, w, h)
    ss().status = "Corners detected. Check them, then scan." if found is not None else "Corners not found. Adjust them manually."


def cb_auto():
    rgb = ss().photo
    h, w = rgb.shape[:2]
    found = sc.detect_corners(rgb)
    if found is None:
        ss().status = "Corners not found. Adjust them manually."
    else:
        corners_to_state(found, w, h)
        ss().status = "Corners detected. Check them, then scan."


def cb_full():
    h, w = ss().photo.shape[:2]
    corners_to_state(sc.full_corners(w, h), w, h)


def cb_rotate():
    h, w = ss().photo.shape[:2]
    rgb, corners = sc.rotate_cw(ss().photo, corners_from_state(w, h))
    ss().photo, ss().result = rgb, None
    corners_to_state(corners, rgb.shape[1], rgb.shape[0])


def cb_new_photo():
    ss().photo = ss().result = None
    ss().studio_n += 1


def queue_next_from_phone():
    """Move the next phone photo to a slot; studio() loads it (widget state may only be set before the sliders are drawn)."""
    data = inbox.pop(ss().code)
    if data:
        ss().pending = data


# ------------------------------------------------------------------ links / QR
def lan_addresses():
    found = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            found.append(s.getsockname()[0])
    except OSError:
        pass
    return [ip for ip in found if not ip.startswith(("127.", "0."))]


def app_base_url():
    """Public address of this app (Streamlit Cloud), or the LAN address when run on a PC."""
    override = (ss().get("url_override") or "").strip()
    if override:
        return override.rstrip("/")
    try:
        headers = st.context.headers
        host = headers.get("X-Forwarded-Host") or headers.get("Host") or ""
        proto = headers.get("X-Forwarded-Proto") or ""
    except Exception:
        host, proto = "", ""
    if host and not host.startswith(("localhost", "127.0.0.1", "[::1]")):
        return f"{proto.split(',')[0].strip() or 'https'}://{host.split(',')[0].strip()}"
    port = host.rsplit(":", 1)[1] if ":" in host else str(st.get_option("server.port"))
    ips = lan_addresses()
    return f"http://{ips[0] if ips else 'localhost'}:{port}"


@st.cache_data(show_spinner=False)
def qr_png(url: str) -> bytes:
    out = io.BytesIO()
    segno.make(url, error="m").save(out, kind="png", scale=6, border=2)
    return out.getvalue()


# ------------------------------------------------------------------ phone side
def send_photo(code, data, which):
    result = inbox.push(code, data)
    if result == "ok":
        ss().sent += 1
        ss().msg = ("ok", f"✅ Photo {ss().sent} sent to the PC. You can take the next one.")
    else:
        ss().msg = ("err", SEND_ERRORS[result])
    ss()[f"{which}_n"] += 1  # resets the widget so the next photo can be sent
    st.rerun()


def phone_view(prefill=""):
    st.subheader("📱 Send photo to PC")
    code = st.text_input("Code shown on the PC screen", value=prefill, max_chars=6, key="phone_code").strip().upper()
    if len(code) != 6:
        st.info("PC-യിൽ കാണുന്ന 6 അക്ഷര കോഡ് നൽകുക. (Enter the 6-character code from the PC.)")
        return
    if len(ss().bad_codes) >= 10:
        st.error("Too many wrong codes. Reload this page.")
        return
    if not inbox.exists(code):
        ss().bad_codes.add(code)
        st.error(SEND_ERRORS["bad_code"])
        return

    if ss().msg:
        (st.success if ss().msg[0] == "ok" else st.error)(ss().msg[1])
    st.caption("വീതി കൂടുതൽ കിട്ടാൻ ഫോൺ തിരശ്ചീനമായി (Landscape) പിടിക്കുക; 1x സൂം ഉപയോഗിക്കുക.")
    up = st.file_uploader("📷 ഫോട്ടോ എടുക്കുക / ഗാലറിയിൽ നിന്ന് എടുക്കുക", type=["jpg", "jpeg", "png"], key=f"phone_up_{ss().up_n}")
    if up is not None:
        send_photo(code, up.getvalue(), "up")
    if st.toggle("Use live camera instead (lower quality, needs https)", key="phone_cam_on"):
        cam = st.camera_input("Camera", key=f"phone_cam_{ss().cam_n}")
        if cam is not None:
            send_photo(code, cam.getvalue(), "cam")


# ------------------------------------------------------------------ PC side
@st.fragment(run_every=2)
def phone_receiver():
    waiting = inbox.count(ss().code)
    if waiting and ss().photo is None:
        queue_next_from_phone()
        st.rerun()
    elif waiting:
        st.success(f"📥 {waiting} photo(s) waiting from the phone")
        if st.button("Load next photo from phone"):
            queue_next_from_phone()
            st.rerun()
    else:
        st.caption("⏳ Waiting for a photo from the phone...")


def phone_link_panel():
    url = f"{app_base_url()}/?k={ss().code}"
    with st.expander("📲 Receive photo from phone", expanded=ss().photo is None):
        left, right = st.columns([1, 2])
        left.image(qr_png(url), width=190)
        right.markdown(f"**Scan the QR with the phone camera**, or open this link on the phone and enter the code **`{ss().code}`**:")
        right.code(url, language=None)
        phone_receiver()
        st.text_input("App link (change only if the QR link above is wrong)", key="url_override", placeholder=app_base_url())


@st.cache_data(max_entries=3, show_spinner=False)
def make_pdf(pages, size):
    return sc.build_pdf(list(pages), size)


def draw_overlay(rgb, corners, ok):
    h, w = rgb.shape[:2]
    k = min(1.0, 1000 / max(w, h))
    img = rgb.copy() if k >= 1 else cv2.resize(rgb, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    pts = (corners * k).round().astype(np.int32)
    color = (34, 197, 94) if ok else (239, 68, 68)
    cv2.polylines(img, [pts.reshape(-1, 1, 2)], True, color, 3, cv2.LINE_AA)
    for i, (x, y) in enumerate(pts):
        cv2.circle(img, (int(x), int(y)), 9, color, -1, cv2.LINE_AA)
        cv2.putText(img, str(i + 1), (int(x) + 12, int(y) - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 220, 0), 2, cv2.LINE_AA)
    return img


def run_scan(mode, corners):
    with st.spinner("Processing..."):
        out = sc.scan(sc.warp(ss().photo, corners), mode, ss().contrast)
    h, w = out.shape[:2]
    ss().result = {"mode": mode, "w": w, "h": h, "jpeg": sc.to_jpeg(out), "png": sc.to_png(out), "preview": sc.shrink(out)}
    ss().status = f"Done ({w}×{h})"


def cb_add_page():
    r = ss().result
    ss().pages.append((r["jpeg"], r["w"], r["h"]))
    ss().status = f"Page {len(ss().pages)} added"


def cb_clear_pages():
    ss().pages = []


def studio():
    if ss().pending is not None:
        data, ss().pending = ss().pending, None
        try:
            set_photo(sc.load_image(data))
        except Exception:
            st.error("The photo from the phone could not be opened.")
    left, right = st.columns(2)
    with left:
        up = st.file_uploader("Upload photo (JPG / PNG)", type=["jpg", "jpeg", "png"], key=f"studio_upload_{ss().studio_n}")
        if up is not None:
            file_id = getattr(up, "file_id", None) or (up.name, up.size)
            if ss().loaded_id != file_id:
                ss().loaded_id = file_id
                try:
                    set_photo(sc.load_image(up.getvalue()))
                except Exception:
                    st.error("This image could not be opened. Please use JPG or PNG.")
        if ss().photo is not None:
            st.button("✖ Close photo / start new", on_click=cb_new_photo)
    with right:
        phone_link_panel()

    if ss().photo is None:
        st.info("Upload a photo, or send one from the phone (QR / code).")
        return

    h, w = ss().photo.shape[:2]
    st.divider()
    b1, b2, b3, _ = st.columns([1, 1, 1, 3])
    b1.button("🔍 Auto corners", on_click=cb_auto)
    b2.button("🖼️ Full image", on_click=cb_full)
    b3.button("↻ Rotate 90°", on_click=cb_rotate)
    with st.expander("✋ Adjust corners (sliders, % of photo)"):
        cols = st.columns(4)
        for i, name in enumerate(CORNER_NAMES):
            with cols[i]:
                st.markdown(f"**{i + 1}. {name}**")
                st.slider("Left → right", 0.0, 100.0, step=0.1, key=f"cx{i}")
                st.slider("Top → bottom", 0.0, 100.0, step=0.1, key=f"cy{i}")

    corners = corners_from_state(w, h)
    ok = sc.is_convex_quad(corners)
    if ss().status:
        st.caption(ss().status)

    s1, s2, s3, s4 = st.columns([2, 1, 1, 1])
    s1.slider("Crispness", 1.1, 3.0, 1.8, 0.1, key="contrast")
    clicked = None
    for col, (mode, label) in zip((s2, s3, s4), sc.MODES.items()):
        if col.button(label, key=f"scan_{mode}", disabled=not ok, type="primary" if mode == "crisp" else "secondary"):
            clicked = mode
    if not ok:
        st.error("Invalid frame: the four corners must form a four-sided shape.")
    if clicked:
        run_scan(clicked, corners)

    photo_col, result_col = st.columns(2)
    with photo_col:
        st.markdown("**Photo** (green frame = area to scan)")
        st.image(draw_overlay(ss().photo, corners, ok))
    with result_col:
        st.markdown("**Result**")
        r = ss().result
        if r is None:
            st.caption("Press a scan button to see the result here.")
        else:
            st.image(r["preview"])
            stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            n = len(ss().pages)
            size = st.selectbox("PDF page", ["a4", "a3", "fit"], format_func=lambda s: {"a4": "A4", "a3": "A3", "fit": "Image size"}[s])
            c1, c2, c3 = st.columns(3)
            c1.button("➕ Add page", on_click=cb_add_page)
            c2.download_button("⬇ Save PNG", r["png"], f"ProScan-{stamp}.png", "image/png")
            pdf_pages = tuple(ss().pages) if n else ((r["jpeg"], r["w"], r["h"]),)
            c3.download_button(f"⬇ Save PDF ({len(pdf_pages)} page{'s' if len(pdf_pages) > 1 else ''})",
                               make_pdf(pdf_pages, size), f"ProScan-{stamp}.pdf", "application/pdf", type="primary")
    if ss().pages:
        st.markdown(f"**Pages added: {len(ss().pages)}**")
        thumbs = st.columns(8)
        for i, (jpeg, _, _) in enumerate(ss().pages[:8]):
            thumbs[i].image(jpeg, caption=f"Page {i + 1}")
        st.button("Clear all pages", on_click=cb_clear_pages)


def help_view():
    st.markdown(
        """
### ഉപയോഗിക്കുന്ന വിധം

1. **PC / Laptop Studio** തുറക്കുക. വലതുവശത്ത് QR കോഡും 6 അക്ഷര കോഡും കാണാം.
2. **ഫോണിൽ** QR സ്കാൻ ചെയ്യുക (അല്ലെങ്കിൽ ഈ സൈറ്റ് തുറന്ന് **Phone Camera** ടാബിൽ കോഡ് നൽകുക).
3. ഫോണിൽ **ഫോട്ടോ എടുക്കുക** അമർത്തി ഫോട്ടോ എടുക്കുക. ഫോട്ടോ PC-യിൽ തനിയെ വരും, കോണുകൾ തനിയെ കണ്ടെത്തും.
4. കോണുകൾ ശരിയല്ലെങ്കിൽ **Adjust corners** സ്ലൈഡറുകൾ ഉപയോഗിക്കുക. ചരിഞ്ഞാണ് വന്നതെങ്കിൽ **Rotate 90°**.
5. **Smart Crisp Scan / Colour Map Scan / High Contrast B&W** അമർത്തുക. **Add page** കൊണ്ട് പല പേജ് ചേർത്ത് **Save PDF**.

**ഓർക്കുക:** PC പേജ് തുറന്നിരിക്കണം (കോഡ് അതിനു മാത്രമേ ബാധകമാകൂ). ഫോട്ടോ സെർവറിൽ കുറച്ച് നേരം മാത്രം (memory-യിൽ) ഇരിക്കും, സേവ് ചെയ്യില്ല.
വീതിയുള്ള മാപ്പുകൾക്ക് ഫോൺ Landscape-ൽ പിടിക്കുക. iPhone-ൽ Camera → Formats → Most Compatible.
"""
    )


def main():
    init_state()
    st.title("📄 ProScan Studio")
    code_in_link = st.query_params.get("k", "")
    if code_in_link:  # opened from the QR code: phone-only page
        phone_view(str(code_in_link).upper())
        return
    studio_tab, phone_tab, help_tab = st.tabs(["💻 PC / Laptop Studio", "📱 Phone Camera", "❓ Help / സഹായം"])
    with studio_tab:
        studio()
    with phone_tab:
        phone_view()
    with help_tab:
        help_view()


main()
