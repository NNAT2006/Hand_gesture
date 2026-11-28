"""
app.py
--------
Giao diện WEB (chạy local bằng Flask) để demo nhận diện ký hiệu tay thời
gian thực, có đầy đủ nút chức năng: Bắt đầu / Tạm dừng / Tiếp tục / Dừng
hẳn, cùng các nút phụ (Thêm ký tự, Xoá ký tự cuối, Xoá hết văn bản).

Chạy:
    python app.py
Sau đó mở trình duyệt vào: http://127.0.0.1:5000

Yêu cầu: đã có gesture_model.pkl (chạy train_model.py trước).

=== KIẾN TRÚC NGẮN GỌN ===
- Flask phục vụ 1 trang HTML (templates/index.html) làm giao diện.
- Luồng video webcam được xử lý ở phía server (OpenCV + MediaPipe + model),
  rồi stream sang trình duyệt dạng MJPEG qua endpoint /video_feed (giống
  cách camera IP hay dùng) - trình duyệt chỉ cần hiển thị bằng thẻ <img>,
  không cần code phức tạp ở phía client.
- Các nút bấm trên giao diện gọi API (fetch) tới các endpoint /control/...
  để đổi TRẠNG THÁI dùng chung (biến `state`), vòng lặp đọc webcam sẽ đọc
  trạng thái này ở mỗi khung hình để quyết định: đang chạy nhận diện, đang
  tạm dừng (đứng hình), hay đã dừng hẳn (tắt camera).
- Trang web tự động "poll" (hỏi lại) endpoint /status mỗi 400ms để cập
  nhật panel kết quả (ký hiệu vừa nhận diện, mô tả theo Thông tư, % độ tin
  cậy, đoạn văn bản đã ghép) mà không cần tải lại trang.
"""

import os
import sys
import threading
import time
from collections import Counter, deque

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import cv2
import joblib
import numpy as np
from flask import Flask, Response, jsonify, render_template, request

from hand_tracking_module import HandDetector
from thong_tu_labels import LETTERS, get_label_info
from utils.feature_utils import landmarks_from_mediapipe_hand, normalize_landmarks

MODEL_PATH = os.path.join(os.path.dirname(__file__), "gesture_model.pkl")

VOTE_WINDOW = 10       # so khung hinh gan nhat dung de "chot" ket qua on dinh
MIN_VOTE_RATIO = 0.6   # can >=60% dong y thi moi chot

app = Flask(__name__)

# --- Trang thai dung chung, dung Lock vi Flask co the xu ly nhieu request
#     cung luc (vd 1 request dang doc video stream, 1 request khac bam nut) ---
lock = threading.Lock()
state = {
    "mode": "stopped",          # "stopped" | "running" | "paused"
    "stable_label": None,       # nhan da "chot" on dinh (vd "a", "5")
    "raw_label": None,          # nhan du doan o khung hinh gan nhat (chua chot)
    "confidence": 0.0,
    "text_output": "",
    "last_frame": None,         # khung hinh JPEG gan nhat (dung khi paused/stopped)
}
recent_predictions = deque(maxlen=VOTE_WINDOW)

model = None
if os.path.isfile(MODEL_PATH):
    model = joblib.load(MODEL_PATH)

detector = HandDetector(mode=False, max_hands=1, detection_confidence=0.75)
camera = None  # cv2.VideoCapture, chi mo khi bam "Bat dau"


def stable_label_from_history():
    if len(recent_predictions) < VOTE_WINDOW:
        return None
    most_common, count = Counter(recent_predictions).most_common(1)[0]
    if count / VOTE_WINDOW >= MIN_VOTE_RATIO:
        return most_common
    return None


def placeholder_frame(text):
    """Tao 1 khung hinh den co chu, dung khi camera chua bat / da dung."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(frame, text, (40, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (200, 200, 200), 2, cv2.LINE_AA)
    return frame


def gen_frames():
    """Generator cho MJPEG stream - vong lap chinh doc webcam."""
    global camera
    while True:
        with lock:
            mode = state["mode"]

        if mode == "running":
            if camera is None:
                # Thử mở camera với DSHOW trên Windows để mở tức thì và tránh lỗi MSMF
                camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                if not camera.isOpened():
                    camera = cv2.VideoCapture(0)
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            success, frame = camera.read() if camera is not None else (False, None)
            if not success:
                frame = placeholder_frame("Khong doc duoc webcam")
                if camera is not None:
                    camera.release()
                    camera = None
            else:
                frame = cv2.flip(frame, 1)
                frame = detector.find_hands(frame, draw=True)

                raw_label, confidence = None, 0.0
                if model is not None and detector.results and detector.results.multi_hand_landmarks:
                    hand = detector.results.multi_hand_landmarks[0]
                    raw = landmarks_from_mediapipe_hand(hand)
                    features = normalize_landmarks(raw).reshape(1, -1)
                    raw_label = model.predict(features)[0]
                    confidence = float(model.predict_proba(features).max())
                    recent_predictions.append(raw_label)
                else:
                    recent_predictions.clear()

                stable = stable_label_from_history()
                with lock:
                    state["raw_label"] = raw_label
                    state["confidence"] = confidence
                    state["stable_label"] = stable

            ok, buffer = cv2.imencode(".jpg", frame)
            if ok:
                with lock:
                    state["last_frame"] = buffer.tobytes()

        elif mode == "paused":
            # Dung hinh: khong doc khung hinh moi, chi phat lai khung hinh cuoi.
            if camera is not None:
                pass  # giu camera mo de "Tiep tuc" duoc ngay, khong doc frame moi
            time.sleep(0.05)

        else:  # "stopped"
            if camera is not None:
                camera.release()
                camera = None
            frame = placeholder_frame("Da dung - bam 'Bat dau' de mo camera")
            ok, buffer = cv2.imencode(".jpg", frame)
            if ok:
                with lock:
                    state["last_frame"] = buffer.tobytes()
            time.sleep(0.1)

        with lock:
            jpg_bytes = state["last_frame"]
        if jpg_bytes is not None:
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + jpg_bytes + b"\r\n")
        time.sleep(0.03)  # ~30 fps toi da


@app.route("/")
def index():
    gesture_list = []
    for ch in LETTERS:
        file_name = "dd.jpg" if ch == "đ" else f"{ch}.jpg"
        gesture_list.append({
            "id": ch,
            "display": ch.upper() if ch != "đ" else "Đ",
            "image": file_name,
            "category": "Chữ cái ngón tay"
        })
    return render_template(
        "index.html",
        model_ready=model is not None,
        gestures=gesture_list
    )


@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/status")
def status():
    with lock:
        label = state["stable_label"]
        info = get_label_info(label) if label else None
        return jsonify({
            "mode": state["mode"],
            "label": label,
            "confidence": round(state["confidence"] * 100, 1),
            "display": info["display"] if info else None,
            "category": info["category"] if info else None,
            "description": info["description"] if info else None,
            "text_output": state["text_output"],
            "model_ready": model is not None,
        })


@app.route("/control/<action>", methods=["POST"])
def control(action):
    global recent_predictions
    with lock:
        if action == "start":
            state["mode"] = "running"
        elif action == "pause":
            if state["mode"] == "running":
                state["mode"] = "paused"
        elif action == "resume":
            if state["mode"] == "paused":
                state["mode"] = "running"
        elif action == "stop":
            state["mode"] = "stopped"
            state["stable_label"] = None
            state["raw_label"] = None
            recent_predictions.clear()
        elif action == "add_char":
            if state["stable_label"]:
                state["text_output"] += state["stable_label"]
        elif action == "backspace":
            state["text_output"] = state["text_output"][:-1]
        elif action == "clear_text":
            state["text_output"] = ""
        else:
            return jsonify({"error": "unknown action"}), 400
        return jsonify({"mode": state["mode"], "text_output": state["text_output"]})


if __name__ == "__main__":
    if model is None:
        print(f"[CẢNH BÁO] Chưa tìm thấy {MODEL_PATH} — hãy chạy 'python train_model.py' "
              f"trước. Giao diện vẫn mở được nhưng sẽ không nhận diện được ký hiệu nào.")
    app.run(debug=False, threaded=True, host="127.0.0.1", port=5000)
