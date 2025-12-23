# pro_gun_alert.py
# Updated stable production-ready gun alert script with tracking + smoothing + telegram + logging

import os, time, json, uuid, platform, requests
from datetime import datetime
from pathlib import Path
from collections import deque

import cv2
import numpy as np
from ultralytics import YOLO

# ---------------- load config ----------------
CFG_PATH = Path("config.json")
if not CFG_PATH.exists():
    raise SystemExit("config.json not found. Add your bot token and chat id there.")

with open(CFG_PATH, "r", encoding="utf-8") as f:
    cfg = json.load(f)

BOT_TOKEN = cfg.get("bot_token")
CHAT_ID = cfg.get("chat_id")
CONF_THRESHOLD = float(cfg.get("confidence", 0.60))
CONFIRM_FRAMES = int(cfg.get("confirm_frames", 4))
SHARPNESS_THRESHOLD = float(cfg.get("sharpness_threshold", 120))
ALERT_COOLDOWN = float(cfg.get("alert_cooldown", 6))
RESIZE_W = int(cfg.get("resize_width", 640))
RESIZE_H = int(cfg.get("resize_height", 480))

if not BOT_TOKEN or not CHAT_ID:
    raise SystemExit("bot_token or chat_id missing in config.json")

# ---------------- constants ----------------
MODEL_PATH = "best_yolov8n.pt"
LOCATION_FILE = Path("location.txt")
ALERTS_DIR = Path("alerts")
LOG_FILE = Path("alerts_log.txt")
ALERTS_DIR.mkdir(exist_ok=True)

# ---------------- utilities ----------------
def timestamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def generate_alert_id():
    return "GS-" + uuid.uuid4().hex[:8].upper()

def get_location_text():
    if LOCATION_FILE.exists():
        return LOCATION_FILE.read_text(encoding="utf-8").splitlines()[0].strip()
    return "Unknown Location"

def get_device_name():
    return platform.node()

def sharpness_value(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def buzzer():
    try:
        if platform.system().lower() == "windows":
            import winsound
            winsound.Beep(900, 550)
        else:
            print("\a", end="", flush=True)
    except Exception:
        print("\a", end="", flush=True)

def log_alert(alert_id, t, loc, device, label, conf, path):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"[{t}] {alert_id}\nLocation: {loc}\nDevice: {device}\n"
                f"Detection: {label} ({conf:.2f})\nImage: {path}\n\n")

def send_telegram_photo(image_path, caption):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    try:
        with open(image_path, "rb") as img:
            r = requests.post(url, data={"chat_id": CHAT_ID, "caption": caption},
                              files={"photo": img}, timeout=10)
        return r.status_code == 200
    except Exception as e:
        print("Telegram send error:", e)
        return False

# ---------------- image enhancement helper ----------------
def enhance_frame(frame, w=RESIZE_W, h=RESIZE_H):
    # resize
    frame = cv2.resize(frame, (w, h))
    # convert to YUV and equalize Y for contrast improvement
    yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
    yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)

# ---------------- load model ----------------
print("🔄 Loading YOLO model...")
model = YOLO(MODEL_PATH)
print("✅ Model loaded. Names:", model.names)

# try to use track API if available — fallback to predict
use_tracking = True
try:
    # quick check if track works
    _ = model.track(np.zeros((RESIZE_H, RESIZE_W, 3), dtype=np.uint8), conf=CONF_THRESHOLD, persist=True)
except Exception:
    use_tracking = False
    print("⚠️ Tracking not available, using predict() fallback.")

# ---------------- main loop state ----------------
device_name = get_device_name()
location_text = get_location_text()

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("❌ Cannot open webcam. Check camera index or permissions.")

cv2.namedWindow("AI Gun Safety System", cv2.WINDOW_NORMAL)

# confirmation buffer: keep last N boolean (True if gun detected) and confidences
confirm_buf = deque(maxlen=CONFIRM_FRAMES)
conf_buf = deque(maxlen=CONFIRM_FRAMES)
last_alert_time = 0.0

print("🎥 Camera running. Show the object. Press 'q' in the window to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Frame grab failed, exiting.")
        break

    proc = enhance_frame(frame)  # improve contrast and resize

    # run model: prefer tracking if available
    try:
        if use_tracking:
            results = model.track(proc, conf=CONF_THRESHOLD, persist=True)  # track stabilizes boxes
        else:
            results = model.predict(proc, conf=CONF_THRESHOLD)
    except Exception as e:
        print("Model inference error:", e)
        results = model.predict(proc, conf=CONF_THRESHOLD)

    res0 = results[0]
    annotated = res0.plot()

    # analyze results: look for 'gun' label (case-insensitive)
    gun_found = False
    max_conf = 0.0
    for box in res0.boxes:
        try:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            name = model.names[cls_id].lower()
        except Exception:
            continue
        if name in ("gun", "weapon"):
            gun_found = True
            if conf > max_conf:
                max_conf = conf

    # get sharpness and only accept if above threshold
    sharp = sharpness_value(proc)
    if not gun_found or sharp < SHARPNESS_THRESHOLD:
        # treat as negative detection if sharpness too low
        confirm_buf.append(False)
        conf_buf.append(0.0)
    else:
        confirm_buf.append(True)
        conf_buf.append(max_conf)

    # decide if confirmed: require majority True in buffer (>= CONFIRM_FRAMES)
    confirmed = sum(confirm_buf) >= CONFIRM_FRAMES

    # if confirmed and cooldown passed -> send alert
    now = time.time()
    if confirmed and (now - last_alert_time) >= ALERT_COOLDOWN:
        # prepare alert
        alert_id = generate_alert_id()
        t = timestamp()
        save_path = ALERTS_DIR / f"{alert_id}.jpg"
        cv2.imwrite(str(save_path), annotated)

        # prepare caption (Markdown-like plain text)
        caption = (
            f"⚠️ POSSIBLE THREAT DETECTED\n\n"
            f"Location: {location_text}\n"
            f"Device: {device_name}\n"
            f"Time: {t}\n"
            f"Alert ID: {alert_id}\n"
            f"Object: Gun\n"
            f"Confidence: {max(conf_buf) if conf_buf else 0.0:.2f}\n"
            f"Note: Confirmed over {CONFIRM_FRAMES} frames"
        )

        buzzer()
        ok = send_telegram_photo(str(save_path), caption)
        log_alert(alert_id, t, location_text, device_name, "gun", max(conf_buf) if conf_buf else 0.0, save_path)
        print(f"[{t}] ALERT {alert_id} sent -> {ok}")

        last_alert_time = now
        confirm_buf.clear()
        conf_buf.clear()

    # show annotated frame
    cv2.imshow("AI Gun Safety System", annotated)

    # process keys from the window; ensure window has focus
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q") or key == 27:
        print("Exiting by user request.")
        break

# cleanup
cap.release()
cv2.destroyAllWindows()
