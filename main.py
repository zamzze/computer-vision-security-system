import cv2
from ultralytics import YOLO
import time
import numpy as np
import json
import os

# ======================
# CONFIG
# ======================
MODEL_PATH = "yolov8s.pt"
TARGET_CLASSES = ["person"]
CONF_THRESHOLD = 0.4
IOU_THRESHOLD = 0.5

MAX_FPS = 15
FRAME_DELAY = 1 / MAX_FPS

ROI_FILE = "roi.json"
ALERT_TIME = 10  # segundos dentro del ROI para alerta

# ======================
# ROI DATA
# ======================
roi_points = []
ROI = None
editing_roi = True

# ======================
# TRACK STATES
# ======================
track_states = {}

# ======================
# ROI HELPERS
# ======================
def save_roi(points):
    with open(ROI_FILE, "w") as f:
        json.dump(points, f)
    print(" ROI guardado")

def load_roi():
    global roi_points, ROI, editing_roi
    if os.path.exists(ROI_FILE):
        with open(ROI_FILE, "r") as f:
            roi_points = json.load(f)
        ROI = np.array(roi_points, dtype=np.int32)
        editing_roi = False
        print("📂 ROI cargado")

def point_in_roi(point, roi):
    return cv2.pointPolygonTest(roi, point, False) >= 0

# ======================
# MOUSE CALLBACK
# ======================
def mouse_callback(event, x, y, flags, param):
    global roi_points
    if event == cv2.EVENT_LBUTTONDOWN and editing_roi:
        roi_points.append((x, y))
        print(f"Punto agregado: {(x, y)}")

# ======================
# LOAD ROI
# ======================
load_roi()

# ======================
# MODEL
# ======================
model = YOLO(MODEL_PATH)

TARGET_CLASS_IDS = [
    cls_id for cls_id, name in model.names.items()
    if name in TARGET_CLASSES
]

# ======================
# CAMERA
# ======================
cap = cv2.VideoCapture(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

cv2.namedWindow("Smart Cam")
cv2.setMouseCallback("Smart Cam", mouse_callback)

prev_time = 0
last_frame_time = 0

print("Sistema inteligente activo")
print("S: guardar ROI | R: reset ROI | Q: salir")

# ======================
# MAIN LOOP
# ======================
while True:
    now = time.time()
    if now - last_frame_time < FRAME_DELAY:
        continue
    last_frame_time = now

    ret, frame = cap.read()
    if not ret:
        break

    clean_frame = frame.copy()

    # ======================
    # ROI VISUAL
    # ======================
    if len(roi_points) > 0:
        pts = np.array(roi_points, dtype=np.int32)
        cv2.polylines(clean_frame, [pts], False, (0, 255, 255), 2)

        for p in roi_points:
            cv2.circle(clean_frame, p, 4, (0, 255, 255), -1)

    if ROI is not None:
        cv2.polylines(clean_frame, [ROI], True, (0, 255, 0), 2)

    # ======================
    # YOLO + TRACKING
    # ======================
    if ROI is not None:
        results = model.track(
            frame,
            imgsz=480,
            conf=CONF_THRESHOLD,
            iou=IOU_THRESHOLD,
            persist=True,
            verbose=False
        )[0]

        if results.boxes.id is not None:
            for box in results.boxes:
                cls_id = int(box.cls[0])
                if cls_id not in TARGET_CLASS_IDS:
                    continue

                class_name = model.names[cls_id]
                track_id = int(box.id[0])

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # centro-centro
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)

                inside_roi = point_in_roi((cx, cy), ROI)

                # ======================
                # TRACK STATE INIT
                # ======================
                if track_id not in track_states:
                    track_states[track_id] = {
                        "inside": False,
                        "enter_time": None,
                        "alerted": False
                    }

                state = track_states[track_id]

                # ======================
                # EVENTO: ENTRADA
                # ======================
                if inside_roi and not state["inside"]:
                    state["inside"] = True
                    state["enter_time"] = time.time()
                    state["alerted"] = False

                    print(f"ENTRADA ROI → {class_name} ID {track_id}")

                # ======================
                # EVENTO: ALERTA 10s
                # ======================
                if inside_roi and state["inside"]:
                    elapsed = time.time() - state["enter_time"]

                    if elapsed >= ALERT_TIME and not state["alerted"]:
                        state["alerted"] = True
                        print(f"ALERTA → {class_name} ID {track_id} {ALERT_TIME}s en ROI")

                # ======================
                # RESET AL SALIR
                # ======================
                if not inside_roi and state["inside"]:
                    state["inside"] = False
                    state["enter_time"] = None
                    state["alerted"] = False

                # ======================
                # VISUAL
                # ======================
                if state["alerted"]:
                    color = (0, 0, 255)     # rojo alerta
                elif inside_roi:
                    color = (0, 255, 255)  # amarillo dentro
                else:
                    color = (200, 200, 200)

                cv2.rectangle(clean_frame, (x1, y1), (x2, y2), color, 2)
                cv2.circle(clean_frame, (cx, cy), 4, color, -1)

                cv2.putText(
                    clean_frame,
                    f"{class_name} ID:{track_id}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

    # ======================
    # FPS
    # ======================
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time else 0
    prev_time = curr_time

    cv2.putText(
        clean_frame,
        f"FPS: {fps:.1f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Smart Cam", clean_frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s") and len(roi_points) >= 3:
        ROI = np.array(roi_points, dtype=np.int32)
        save_roi(roi_points)
        editing_roi = False

    if key == ord("r"):
        roi_points = []
        ROI = None
        editing_roi = True
        track_states.clear()
        print("ROI reseteado")

    if key == ord("q"):
        break

# ======================
# CLEANUP
# ======================
cap.release()
cv2.destroyAllWindows()