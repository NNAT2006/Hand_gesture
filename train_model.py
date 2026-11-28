"""
train_model.py
------------------
Huấn luyện model nhận diện ký hiệu tay từ hình ảnh tĩnh trong dataset/.
Sử dụng MediaPipe Hands để trích xuất 21 điểm mốc (landmarks) 3D,
chuẩn hoá toạ độ không gian (dời gốc về cổ tay + co giãn tỉ lệ),
sau đó huấn luyện mô hình học máy (mặc định: RandomForestClassifier).

TÍNH NĂNG MỚI:
  - Tự động lưu cache đặc trưng (dataset/landmarks_cache.npz) giúp các lần chạy
    sau chỉ mất ~1 giây thay vì phải quét lại hàng nghìn ảnh.
  - Tự động vẽ và lưu ma trận nhầm lẫn (confusion_matrix.png) phục vụ báo cáo.
  - Hỗ trợ cờ lệnh:
      python train_model.py            # Huấn luyện nhanh (dùng cache nếu có)
      python train_model.py --rebuild  # Quét lại toàn bộ ảnh từ đầu và cập nhật cache
      python train_model.py --model svm # Huấn luyện bằng SVM thay vì Random Forest
"""

import argparse
import functools
import glob
import os
import sys

# Đảm bảo in tiếng Việt trên console Windows không bị lỗi UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

print = functools.partial(print, flush=True)

import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from hand_tracking_module import HandDetector
from utils.feature_utils import landmarks_from_mediapipe_hand, normalize_landmarks

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_PATH = os.path.join(BASE_DIR, "gesture_model.pkl")
CACHE_PATH = os.path.join(DATASET_DIR, "landmarks_cache.npz")
REPORT_PATH = os.path.join(BASE_DIR, "evaluation_report.txt")
CONFUSION_MATRIX_PATH = os.path.join(BASE_DIR, "confusion_matrix.png")

IMAGE_EXTENSIONS = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
FOLDER_NAME_TO_LABEL = {"dd": "đ"}  # Ánh xạ thư mục "dd" sang nhãn "đ"
MIN_IMAGES_WARN = 30


def resolve_label(folder_name):
    return FOLDER_NAME_TO_LABEL.get(folder_name, folder_name)


def list_label_folders():
    if not os.path.isdir(DATASET_DIR):
        return []
    return sorted(
        d for d in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, d))
    )


def extract_landmarks_from_images(detector):
    """Quét toàn bộ ảnh trong dataset/, trích xuất và chuẩn hoá toạ độ landmark."""
    X, y = [], []
    folders = list_label_folders()
    if not folders:
        print(f"[LỖI] Không tìm thấy thư mục con nào trong {DATASET_DIR}.")
        return np.array(X), np.array(y)

    empty_folders = []
    print(f"Đang quét thư mục dữ liệu: {DATASET_DIR}")
    for folder in folders:
        label = resolve_label(folder)
        files = []
        for pattern in IMAGE_EXTENSIONS:
            files += glob.glob(os.path.join(DATASET_DIR, folder, pattern))
        # Loại bỏ trùng lặp đường dẫn (tránh lỗi Windows glob case-insensitive gây x2 ảnh và data leakage)
        files = sorted(list(set(os.path.normpath(f) for f in files)))
        if not files:
            empty_folders.append(folder)
            continue

        found = 0
        for path in sorted(files):
            img = cv2.imread(path)
            if img is None:
                continue
            detector.find_hands(img, draw=False)
            if detector.results and detector.results.multi_hand_landmarks:
                hand = detector.results.multi_hand_landmarks[0]
                raw = landmarks_from_mediapipe_hand(hand)
                X.append(normalize_landmarks(raw))
                y.append(label)
                found += 1

        flag = f"  [CẢNH BÁO: chỉ nhận diện {found} ảnh, nên chụp thêm]" \
            if found < MIN_IMAGES_WARN else ""
        print(f"  Thư mục '{folder}' (nhãn '{label}'): {found}/{len(files)} ảnh phát hiện được tay{flag}")

    if empty_folders:
        print(f"\n[LƯU Ý BÁO CÁO TIẾN ĐỘ] Các thư mục sau chưa có ảnh (Phase 2): {empty_folders}")

    X = np.array(X, dtype=np.float32)
    y = np.array(y)
    return X, y


def load_or_extract_dataset(detector, force_rebuild=False):
    """Tải từ cache nếu có; nếu chưa có hoặc yêu cầu rebuild thì trích xuất mới và lưu cache."""
    if not force_rebuild and os.path.isfile(CACHE_PATH):
        try:
            print(f"Đang tải đặc trưng từ file cache: {CACHE_PATH}")
            data = np.load(CACHE_PATH, allow_pickle=True)
            X = data["X"]
            y = data["y"]
            labels = sorted(list(set(y)))
            print(f"-> Đã tải thành công: {len(X)} mẫu đặc trưng thuộc {len(labels)} nhãn: {labels}")
            print("(Mẹo: dùng 'python train_model.py --rebuild' nếu bạn vừa thêm ảnh mới vào dataset)\n")
            return X, y
        except Exception as e:
            print(f"[CẢNH BÁO] Không đọc được cache ({e}), tiến hành trích xuất lại từ ảnh...")

    print("Đang đọc ảnh và trích xuất đặc trưng MediaPipe (có thể mất 1-2 phút lần đầu)...")
    X, y = extract_landmarks_from_images(detector)
    if len(X) > 0:
        np.savez_compressed(CACHE_PATH, X=X, y=y)
        print(f"-> Đã lưu cache đặc trưng vào: {CACHE_PATH} để tăng tốc cho các lần sau!\n")
    return X, y


def save_confusion_matrix_plot(y_test, y_pred, labels, output_path):
    """Vẽ và lưu đồ thị ma trận nhầm lẫn chuẩn hoá theo xác suất (%) kèm chi tiết các mẫu nhận diện sai."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        cm = confusion_matrix(y_test, y_pred, labels=labels)
        with np.errstate(divide='ignore', invalid='ignore'):
            cm_norm = np.nan_to_num(cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100.0)

        fig = plt.figure(figsize=(18, 9), dpi=200)
        gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 0.7])

        # Subplot 1: Ma trận nhầm lẫn chuẩn hoá theo xác suất %
        ax1 = fig.add_subplot(gs[0, 0])
        im = ax1.imshow(cm_norm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label='Xác suất nhận diện (%)')

        ax1.set_xticks(np.arange(len(labels)))
        ax1.set_yticks(np.arange(len(labels)))
        ax1.set_xticklabels(labels, fontsize=9, fontweight='bold')
        ax1.set_yticklabels(labels, fontsize=9, fontweight='bold')
        ax1.set_xlabel('Nhãn dự đoán (Predicted Label)', fontsize=11, fontweight='bold', labelpad=8)
        ax1.set_ylabel('Nhãn thực tế (True Label)', fontsize=11, fontweight='bold', labelpad=8)
        ax1.set_title(f'A. Ma trận nhầm lẫn theo Xác suất (%) trên Tập kiểm thử ({len(y_test)} mẫu)', fontsize=12, pad=12, fontweight='bold')

        thresh = cm_norm.max() / 2.
        for i in range(len(labels)):
            for j in range(len(labels)):
                val = cm_norm[i, j]
                cnt = cm[i, j]
                if i == j:
                    color = 'white' if val > thresh else 'black'
                    ax1.text(j, i, f'{val:.0f}%', ha='center', va='center', color=color, fontsize=7.5, fontweight='bold')
                elif cnt > 0:
                    ax1.text(j, i, f'{val:.1f}%\n({cnt})', ha='center', va='center', color='#b91c1c', fontsize=6.5, fontweight='bold',
                             bbox=dict(boxstyle='square,pad=0.1', facecolor='#fee2e2', edgecolor='#ef4444', lw=0.8))

        # Subplot 2: Biểu đồ cột chi tiết các trường hợp có xác suất nhận diện sai
        ax2 = fig.add_subplot(gs[0, 1])
        errors = []
        for i, l_true in enumerate(labels):
            for j, l_pred in enumerate(labels):
                if i != j and cm[i, j] > 0:
                    errors.append((f'{l_true} -> {l_pred}', cm_norm[i, j], cm[i, j]))

        if errors:
            errors.sort(key=lambda x: x[1], reverse=True)
            pairs = [e[0] for e in errors]
            err_pcts = [e[1] for e in errors]
            err_counts = [e[2] for e in errors]

            bars = ax2.barh(np.arange(len(pairs)), err_pcts, color='#ef4444', alpha=0.85, edgecolor='#991b1b')
            ax2.set_yticks(np.arange(len(pairs)))
            ax2.set_yticklabels(pairs, fontsize=10, fontweight='bold')
            ax2.invert_yaxis()
            ax2.set_xlabel('Xác suất dự đoán sai (%)', fontsize=11, fontweight='bold')
            ax2.set_title('B. Chi tiết các trường hợp có xác suất nhận diện sai', fontsize=12, pad=12, fontweight='bold')
            ax2.grid(axis='x', linestyle='--', alpha=0.6)

            for bar, cnt in zip(bars, err_counts):
                w = bar.get_width()
                ax2.annotate(f'{w:.1f}% ({cnt} mẫu)', xy=(w, bar.get_y() + bar.get_height()/2),
                             xytext=(5, 0), textcoords='offset points', ha='left', va='center', fontsize=9, fontweight='bold', color='#991b1b')
            ax2.set_xlim(0, max(err_pcts) * 1.35)
        else:
            ax2.text(0.5, 0.5, '100% dự đoán đúng', ha='center', va='center')

        plt.tight_layout()
        plt.savefig(output_path, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f"-> Đã lưu biểu đồ Confusion Matrix chuẩn hoá vào: {output_path}")
    except Exception as err:
        print(f"[Cảnh báo] Không thể vẽ biểu đồ Confusion Matrix: {err}")


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình nhận diện cử chỉ tay")
    parser.add_argument("--rebuild", action="store_true", help="Bỏ qua cache và trích xuất lại toàn bộ ảnh")
    parser.add_argument("--model", choices=["rf", "svm"], default="rf", help="Mô hình học máy: rf (Random Forest) hoặc svm (Support Vector Machine)")
    args = parser.parse_args()

    detector = HandDetector(mode=True, max_hands=1, detection_confidence=0.5)

    X, y = load_or_extract_dataset(detector, force_rebuild=args.rebuild)

    if len(X) == 0:
        print("[LỖI] Không có dữ liệu để huấn luyện. Vui lòng kiểm tra lại thư mục dataset/.")
        return

    n_labels = len(set(y))
    labels_sorted = sorted(list(set(y)))
    if n_labels < 2:
        print(f"[LỖI] Chỉ có {n_labels} nhãn có dữ liệu hợp lệ. Cần ít nhất 2 nhãn để train.")
        return

    from collections import Counter
    counts = Counter(y)
    can_stratify = min(counts.values()) >= 2
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,
        stratify=y if can_stratify else None,
    )

    if args.model == "svm":
        print(f"Đang huấn luyện Support Vector Machine (SVM RBF) trên {len(X_train)} mẫu ({n_labels} nhãn)...")
        model = SVC(C=10.0, kernel="rbf", probability=True, random_state=42, class_weight="balanced")
    else:
        print(f"Đang huấn luyện RandomForestClassifier (200 trees, class_weight='balanced') trên {len(X_train)} mẫu ({n_labels} nhãn)...")
        model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1, class_weight="balanced")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)

    report_text = classification_report(y_test, y_pred, zero_division=0)
    print("\n" + "=" * 60)
    print(f"KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH ({model.__class__.__name__}):")
    print(f" - Độ chính xác trên tập Train : {train_acc * 100:.2f}%")
    print(f" - Độ chính xác trên tập Test  : {test_acc * 100:.2f}%")
    print("=" * 60)
    print(report_text)

    # Lưu báo cáo chi tiết vào file text
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(f"BÁO CÁO ĐÁNH GIÁ MÔ HÌNH ({model.__class__.__name__})\n")
        f.write(f"Số lượng mẫu huấn luyện: {len(X_train)}\n")
        f.write(f"Số lượng mẫu kiểm thử : {len(X_test)}\n")
        f.write(f"Số lượng nhãn          : {n_labels}\n")
        f.write(f"Độ chính xác Train     : {train_acc * 100:.2f}%\n")
        f.write(f"Độ chính xác Test      : {test_acc * 100:.2f}%\n\n")
        f.write("Chi tiết từng nhãn:\n")
        f.write(report_text)
    print(f"-> Đã lưu báo cáo đánh giá vào: {REPORT_PATH}")

    # Vẽ và lưu Confusion Matrix
    save_confusion_matrix_plot(y_test, y_pred, labels_sorted, CONFUSION_MATRIX_PATH)

    # Lưu model hoàn chỉnh
    joblib.dump(model, MODEL_PATH)
    print(f"\n-> Đã lưu mô hình vào: {MODEL_PATH}")
    print("Chạy 'python app.py' để mở giao diện Web nhận diện cử chỉ thời gian thực.")


if __name__ == "__main__":
    main()
