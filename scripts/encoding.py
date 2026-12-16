"""Mã hóa bàn cờ sang tensor cho model CNN.

Tách khỏi ``manager.py``/``train.ipynb`` để chỉ còn MỘT nguồn sự thật cho phép
mã hóa. ``encode_board`` phải giữ nguyên byte-for-byte vì ``models/best_model.h5``
đã được huấn luyện theo đúng layout này. Model mới dùng ``encode_position``:
thêm kênh thứ hai cho biết phe tới lượt đi, vì cùng một bàn cờ có giá trị rất
khác nhau tùy ai được đi tiếp.
"""
import numpy as np

# Giá trị kênh "phe tới lượt" trong encode_position; cùng quy ước dấu với quân
# (phe tối dương, phe sáng âm) và cột side/winner trong CSV.
SIDE_TO_MOVE_VALUE = {"dark": 1.0, "light": -1.0}

# Bảng chữ ký hiệu quân (không phân biệt phe): tên lớp quân -> ký tự thường.
# Là nguồn sự thật duy nhất cho ký hiệu quân, dùng chung bởi log.map_piece_name.
PIECE_SYMBOLS = {
    "rat": "r", "cat": "c", "dog": "d", "wolf": "w",
    "leopard": "p", "tiger": "t", "lion": "l", "elephant": "e",
}

# Quân phe tối là số dương 1..8, phe sáng là số âm -1..-8, ô trống là 0.
PIECE_ENCODING = {
    "-": 0, "r": 1, "c": 2, "d": 3, "w": 4, "p": 5, "t": 6, "l": 7, "e": 8,
    "R": -1, "C": -2, "D": -3, "W": -4, "P": -5, "T": -6, "L": -7, "E": -8,
}


def encode_piece(piece_char: str) -> int:
    """Trả mã số của một ký tự quân; ký tự lạ coi như ô trống (0)."""
    return PIECE_ENCODING.get(piece_char, 0)


def encode_board(board_str: str) -> np.ndarray:
    """Chuỗi 63 ô -> tensor (9,7) đúng hướng tập dữ liệu/model cũ."""
    if len(board_str) != 63:
        raise ValueError(f"Bàn cờ phải có 63 ký tự, nhận {len(board_str)}.")
    # reversed -> reshape(7,9) -> transpose -> flip cả hai trục: phép xoay/lật
    # cố định để khớp hướng bàn của tập dữ liệu gốc. KHÔNG đổi.
    values = np.fromiter(
        (encode_piece(char) for char in reversed(board_str)),
        dtype=np.float32, count=63,
    )
    return np.flip(values.reshape(7, 9).T, axis=(0, 1)).copy()


def side_to_move_value(side_to_move) -> float:
    """+1 nếu phe tối tới lượt, -1 nếu phe sáng; nhận tên phe hoặc mã số 1/-1."""
    if isinstance(side_to_move, str):
        key = side_to_move.lower()
        if key not in SIDE_TO_MOVE_VALUE:
            raise ValueError(f"Phe không hợp lệ: {side_to_move!r}")
        return SIDE_TO_MOVE_VALUE[key]
    value = float(side_to_move)
    if value not in (1.0, -1.0):
        raise ValueError(f"Mã phe phải là 1 hoặc -1, nhận {side_to_move!r}")
    return value


def encode_position(board_str: str, side_to_move) -> np.ndarray:
    """Chuỗi 63 ô + phe tới lượt -> tensor (9,7,2).

    Kênh 0 giống hệt ``encode_board``; kênh 1 là hằng số +1 (phe tối đi) hoặc
    -1 (phe sáng đi) trên toàn bàn."""
    board = encode_board(board_str)
    side = np.full_like(board, side_to_move_value(side_to_move))
    return np.stack([board, side], axis=-1)
