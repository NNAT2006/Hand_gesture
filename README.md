# Nhận diện Ngôn ngữ Ký hiệu Việt Nam (Nhóm 06)

Chương trình nhận diện ký hiệu tay theo Thông tư 17/2020/TT-BGDĐT (bảng chữ
cái ngón tay + bảng chữ số), huấn luyện từ **ảnh chụp** và có **giao diện
web** để demo trực tiếp.

## Link dataset
https://drive.google.com/drive/folders/1wnoyjP0geYeuWIBF6IoldUTtdTBGmvQu?usp=sharing
## Cấu trúc project

```
├── app.py                  # Chạy file này để mở giao diện web demo
├── train_model.py          # Chạy file này để huấn luyện model từ ảnh
├── hand_tracking_module.py # Module dùng chung: bọc MediaPipe Hands
├── thong_tu_labels.py      # Bảng ánh xạ nhãn -> mô tả theo Thông tư
├── utils/
│   └── feature_utils.py    # Chuẩn hoá toạ độ landmark (dùng chung train + app)
├── dataset/                # Ảnh dùng để train, xem cấu trúc bên dưới
├── templates/
│   └── index.html          # Giao diện web
├── static/
│   ├── style.css
│   └── script.js
├── requirements.txt
└── HUONG_DAN_CHUP_ANH.md   # Hướng dẫn chụp ảnh chi tiết
```

## Cài đặt

```
pip install -r requirements.txt
```

## Bước 1 — Chuẩn bị ảnh huấn luyện

Chụp ảnh từng ký hiệu (điện thoại hoặc webcam), bỏ vào đúng thư mục theo
nhãn:

```
dataset/
    a/anh1.jpg, anh2.jpg, ...
    b/anh1.jpg, ...
    dd/anh1.jpg          <- đại diện "đ" (dùng "dd" nếu không gõ được "đ")
    0/anh1.jpg
    1/anh1.jpg
    ...
    9/anh1.jpg
```

23 chữ cái (a, b, c, d, đ, e, g, h, i, k, l, m, n, o, p, q, r, s, t, u, v,
x, y) + 10 chữ số (0-9) = 33 thư mục nhãn. Mỗi nhãn tối thiểu 30-50 ảnh,
càng nhiều và càng đa dạng góc chụp/người chụp thì model càng chính xác.
Xem hướng dẫn chụp chi tiết trong `HUONG_DAN_CHUP_ANH.md`.

## Bước 2 — Huấn luyện

```
python train_model.py
```

Chương trình đọc toàn bộ ảnh trong `dataset/`, dùng MediaPipe Hands trích
21 điểm mốc (landmark) trên bàn tay ở mỗi ảnh, chuẩn hoá toạ độ (dời gốc về
cổ tay + co giãn theo kích thước bàn tay để không phụ thuộc vị trí/khoảng
cách chụp), huấn luyện RandomForestClassifier, in ra bảng đánh giá độ
chính xác từng nhãn, rồi lưu model vào `gesture_model.pkl`.

## Bước 3 — Mở giao diện web demo

```
python app.py
```

Mở trình duyệt vào **http://127.0.0.1:5000**. Giao diện gồm:

- **▶ Bắt đầu** — mở camera, bắt đầu nhận diện thời gian thực.
- **⏸ Tạm dừng** — đứng hình (giữ nguyên khung hình cuối cùng).
- **⏵ Tiếp tục** — chạy tiếp sau khi tạm dừng.
- **⏹ Dừng hẳn** — tắt camera hoàn toàn.
- **➕ Thêm ký tự** — ghép ký hiệu đang nhận diện ổn định vào ô văn bản.
- **⌫ Xoá ký tự cuối** / **🗑 Xoá hết** — chỉnh sửa văn bản đã ghép.

Khi đưa tay vào khung hình và giữ đúng ký hiệu vài giây, hệ thống sẽ
"chốt" kết quả ổn định, hiển thị ký hiệu nhận diện được kèm mô tả rõ ràng,
ví dụ: *"Đây là chữ cái 'A' trong Bảng chữ cái ngón tay theo Thông tư
17/2020/TT-BGDĐT (Mục II)"*.

## Cách hoạt động (tóm tắt)

1. `train_model.py` đọc ảnh → MediaPipe trích landmark → chuẩn hoá toạ độ
   → huấn luyện RandomForest → lưu `gesture_model.pkl`.
2. `app.py` mở webcam qua trình duyệt (Flask stream MJPEG), mỗi khung hình
   được trích landmark và đưa qua model để dự đoán, "vote" ổn định qua 10
   khung hình gần nhất trước khi hiển thị kết quả chính thức, tra cứu mô
   tả trong `thong_tu_labels.py` rồi hiển thị lên giao diện.

## Lưu ý khi huấn luyện

- Ảnh cần chụp rõ bàn tay, nền đơn giản, đủ sáng — ảnh quá tối/mờ sẽ bị bỏ
  qua tự động (không nhận diện được landmark) và in cảnh báo khi train.
- Nếu một nhãn nào đó có độ chính xác thấp trong bảng đánh giá, hãy chụp
  thêm ảnh cho nhãn đó (nhiều góc độ, nhiều người chụp khác nhau) rồi train
  lại.
- Luôn giữ nguyên hàm chuẩn hoá toạ độ trong `utils/feature_utils.py` đồng
  bộ giữa `train_model.py` và `app.py` — đây là 2 nơi duy nhất dùng đến nó.
 
  
  
