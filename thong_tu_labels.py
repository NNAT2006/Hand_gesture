"""
thong_tu_labels.py
---------------------
Anh xa moi nhan ma model du doan duoc (vd "a", "đ", "5") sang thong tin
hien thi cho nguoi dung: ky hieu do la gi, thuoc muc nao trong Thong tu
17/2020/TT-BGDDT. Dung trong app.py de hien thi thong bao ket qua nhan
dien ro rang, dung ngu canh, thay vi chi hien 1 ky tu tran.
"""

LETTERS = ["a", "b", "c", "d", "đ", "e", "g", "h", "i", "k", "l", "m", "n",
           "o", "p", "q", "r", "s", "t", "u", "v", "x", "y"]
DIGITS = [str(i) for i in range(10)]

LABEL_INFO = {}

for ch in LETTERS:
    LABEL_INFO[ch] = {
        "display": ch.upper(),
        "category": "Chữ cái ngón tay",
        "description": (
            f'Đây là chữ cái "{ch.upper()}" trong Bảng chữ cái ngón tay theo '
            f'Thông tư 17/2020/TT-BGDĐT (Mục II).'
        ),
    }

for d in DIGITS:
    LABEL_INFO[d] = {
        "display": d,
        "category": "Chữ số",
        "description": (
            f'Đây là chữ số "{d}" trong Bảng chữ số theo Thông tư '
            f'17/2020/TT-BGDĐT (Mục III).'
        ),
    }


def get_label_info(label):
    """Tra ve dict {display, category, description} cho 1 nhan; neu nhan
    la khong ro (model tra ve gia tri la, hoac chua co trong bang), tra ve
    thong tin mac dinh an toan thay vi lam crash chuong trinh."""
    return LABEL_INFO.get(label, {
        "display": label,
        "category": "Không xác định",
        "description": f'Ký hiệu "{label}" (chưa có trong bảng mô tả).',
    })
