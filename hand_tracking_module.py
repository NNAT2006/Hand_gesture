"""
hand_tracking_module.py
------------------------
Module dùng chung, bọc MediaPipe Hands lại thành 1 class dễ sử dụng.
Nhiệm vụ: nhận 1 khung hình (frame) từ webcam, trả về:
  - Khung hình đã vẽ landmark (21 điểm mốc trên bàn tay)
  - Danh sách toạ độ (x, y) của 21 điểm mốc đó
  - Thông tin tay là tay trái hay tay phải

Việc tách module riêng giúp code main.py gọn hơn và có thể tái sử dụng
cho nhiều bài toán khác (không chỉ nhận diện cử chỉ).
"""

import cv2
import mediapipe as mp


class HandDetector:
    def __init__(self, mode=False, max_hands=1, detection_confidence=0.7,
                 tracking_confidence=0.5):
        """
        mode: False = tối ưu cho video (tracking giữa các khung hình),
              True  = coi mỗi khung hình là ảnh tĩnh độc lập (chậm hơn nhưng chính xác hơn khi ảnh tĩnh)
        max_hands: số bàn tay tối đa muốn phát hiện cùng lúc
        detection_confidence: ngưỡng tin cậy để coi là "đã phát hiện thấy tay"
        tracking_confidence: ngưỡng tin cậy để tiếp tục theo dõi tay giữa các khung hình
        """
        self.mode = mode
        self.max_hands = max_hands
        self.detection_confidence = detection_confidence
        self.tracking_confidence = tracking_confidence

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.max_hands,
            min_detection_confidence=self.detection_confidence,
            min_tracking_confidence=self.tracking_confidence,
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.results = None

        # Chỉ số (id) của 4 đầu ngón tay theo chuẩn MediaPipe:
        # 0 = cổ tay, 4 = đầu ngón cái, 8 = đầu ngón trỏ,
        # 12 = đầu ngón giữa, 16 = đầu ngón áp út, 20 = đầu ngón út
        self.tip_ids = [4, 8, 12, 16, 20]

    def find_hands(self, frame, draw=True):
        """Phát hiện tay trong frame (ảnh BGR từ OpenCV) và vẽ landmark nếu draw=True."""
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # MediaPipe cần ảnh RGB
        self.results = self.hands.process(img_rgb)

        if self.results.multi_hand_landmarks:
            for hand_landmarks in self.results.multi_hand_landmarks:
                if draw:
                    self.mp_draw.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                    )
        return frame

    def find_position(self, frame, hand_index=0):
        """
        Trả về danh sách [(id, x, y), ...] toạ độ pixel thực của 21 điểm mốc
        của bàn tay thứ hand_index (mặc định là tay đầu tiên phát hiện được).
        Trả về danh sách rỗng nếu không có tay nào.
        """
        landmark_list = []
        if self.results and self.results.multi_hand_landmarks:
            if hand_index >= len(self.results.multi_hand_landmarks):
                return landmark_list
            hand = self.results.multi_hand_landmarks[hand_index]
            h, w, _ = frame.shape
            for idx, lm in enumerate(hand.landmark):
                # lm.x, lm.y là toạ độ chuẩn hoá (0..1) -> đổi ra pixel thực
                cx, cy = int(lm.x * w), int(lm.y * h)
                landmark_list.append((idx, cx, cy))
        return landmark_list

    def get_handedness(self, hand_index=0):
        """Trả về 'Left' hoặc 'Right' (lưu ý: MediaPipe nhận diện dựa trên ảnh gương webcam)."""
        if self.results and self.results.multi_handedness:
            if hand_index < len(self.results.multi_handedness):
                return self.results.multi_handedness[hand_index].classification[0].label
        return None
