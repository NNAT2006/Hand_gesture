"""
feature_utils.py
------------------
Ham dung chung de CHUAN HOA toa do landmark ban tay truoc khi dua vao model ML.
Day la cai tien quan trong nhat de TOI UU do chinh xac khi train.

TAI SAO CAN CHUAN HOA?
Toa do goc tu MediaPipe (lm.x, lm.y, lm.z) la toa do TUYET DOI trong khung hinh
(0..1 theo chieu rong/cao anh). Nghia la neu ban thu du lieu voi tay o giua
khung hinh, nhung luc predict tay lai o gan mep trai, toa do se rat khac nhau
=> model de "hoc nham" VI TRI tay thay vi HINH DANG cu chi => do chinh xac
giam manh khi test o vi tri/khoang cach khac voi luc thu du lieu.

Chuan hoa gom 2 buoc:
1. DICH CHUYEN (translate): tru toa do co tay (landmark 0) khoi ca 21 diem
   -> co tay tro thanh goc toa do (0,0,0). Giup model KHONG QUAN TAM tay
   dang o dau trong khung hinh.
2. CO GIAN (scale): chia tat ca toa do cho khoang cach lon nhat tu co tay
   den 1 trong 21 diem con lai -> dua ve cung 1 "kich thuoc" chuan. Giup
   model KHONG QUAN TAM tay o gan hay xa camera.

QUAN TRONG: phai goi ham nay GIONG HET NHAU o CA 3 NOI — luc train doc file
CSV, va luc predict tung khung hinh webcam — neu khong dong bo ket qua se
sai lech nghiem trong. File du lieu gesture_data.csv van luu toa do THO
(chua chuan hoa) de khong mat thong tin; viec chuan hoa duoc lam "on-the-fly"
ngay truoc khi train/predict, nen khong can thu lai du lieu cu.
"""

import numpy as np

N_LANDMARKS = 21


def normalize_landmarks(coords_flat):
    """
    coords_flat: list/array 63 phan tu [x0,y0,z0, x1,y1,z1, ..., x20,y20,z20]
                 (dung thu tu MediaPipe tra ve, lm.x/lm.y/lm.z da chuan hoa 0..1)
    Tra ve: numpy array 63 phan tu da CHUAN HOA (dich chuyen ve co tay + co gian).
    """
    pts = np.array(coords_flat, dtype=np.float64).reshape(N_LANDMARKS, 3)

    wrist = pts[0].copy()
    pts -= wrist  # buoc 1: dich chuyen ve goc toa do la co tay

    max_dist = np.linalg.norm(pts, axis=1).max()
    if max_dist > 1e-6:
        pts /= max_dist  # buoc 2: co gian ve pham vi chuan (khoang -1..1)

    return pts.flatten()


def landmarks_from_mediapipe_hand(hand_landmarks):
    """Tien ich: doi truc tiep 1 hand_landmarks cua MediaPipe -> list 63 so tho."""
    row = []
    for lm in hand_landmarks.landmark:
        row += [lm.x, lm.y, lm.z]
    return row


def normalize_dataframe(df, label_col="label"):
    """
    Chuan hoa toan bo 1 pandas DataFrame co 1 cot 'label' + 63 cot toa do
    (x0,y0,z0,...,x20,y20,z20). Tra ve DataFrame moi cung cau truc, da chuan hoa.
    Dung ham nay trong train_model.py thay vi dung truc tiep du lieu tho.
    """
    import pandas as pd

    feature_cols = [c for c in df.columns if c != label_col]
    normalized_vals = np.stack(
        [normalize_landmarks(row) for row in df[feature_cols].values]
    )
    normalized_df = pd.DataFrame(normalized_vals, columns=feature_cols)
    normalized_df[label_col] = df[label_col].values
    return normalized_df
