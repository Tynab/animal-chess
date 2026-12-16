# tools/test_rules.py
"""Kiểm thử luật biên và các bản sửa sau review.

Dựng thế cờ tay trên bàn trống (``Board(with_pieces=False, is_copy=True)``) để
kiểm từng luật riêng lẻ: Chuột/Chó không ăn qua bờ sông, Voi - Chuột, bẫy,
nhảy sông bị chặn, hang, thắng do hết nước (chỉ khi tới lượt), luật hòa, chống
lặp, điểm thắng tuyệt đối của engine, mã hóa phe tới lượt, log, model lỗi và
nước đi máy chạy nền. Chạy headless, không cần ảnh hay TensorFlow."""
import os
import sys
import tempfile
import warnings
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ["ANIMAL_CHESS_LOG"] = "0"          # test không ghi file log nào

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from scripts.board import Board
from scripts.common import GameMode, GameState, PlayerSide
from scripts.encoding import encode_board, encode_position
from scripts.log import Log
from scripts.manager import GameManager, ModelEvaluator
from scripts.pieces.cat import Cat
from scripts.pieces.dog import Dog
from scripts.pieces.elephant import Elephant
from scripts.pieces.lion import Lion
from scripts.pieces.rat import Rat
from scripts.pieces.tiger import Tiger
from scripts.search import WIN_SCORE, SearchEngine, terminal_value

DARK, LIGHT = PlayerSide.DARK, PlayerSide.LIGHT
FAILURES = []


def check(condition: bool, message: str) -> None:
    if not condition:
        FAILURES.append(message)
        print(f"[SAI] {message}")


def make_board(placements, starting_side=LIGHT) -> Board:
    """placements: [(LớpQuân, phe, (x, y)), ...] trên bàn trống."""
    board = Board(with_pieces=False, is_copy=True)
    for piece_type, side, position in placements:
        board.get_cell(position).add_piece(piece_type(side, is_copy=True))
    board.starting_side = starting_side
    board.update_pieces()
    return board


def targets(board, position):
    piece = board.get_cell(position).piece
    return {cell.position for cell in piece.available_cells(board)}


def test_shore_captures() -> None:
    # Chuột dưới sông (1,4) không ăn được Voi trên bờ (0,4).
    b = make_board([(Rat, DARK, (1, 4)), (Elephant, LIGHT, (0, 4))])
    check((0, 4) not in targets(b, (1, 4)), "Chuột dưới sông ăn được Voi trên bờ")
    # Chuột trên bờ ăn được Voi trên bờ.
    b = make_board([(Rat, DARK, (0, 3)), (Elephant, LIGHT, (0, 4))])
    check((0, 4) in targets(b, (0, 3)), "Chuột trên bờ không ăn được Voi trên bờ")
    # Chuột dưới sông và Chuột trên bờ không ăn được nhau theo cả hai chiều.
    b = make_board([(Rat, DARK, (1, 4)), (Rat, LIGHT, (0, 4))])
    check((0, 4) not in targets(b, (1, 4)), "Chuột dưới sông ăn được Chuột trên bờ")
    check((1, 4) not in targets(b, (0, 4)), "Chuột trên bờ ăn được Chuột dưới sông")
    # Hai Chuột cùng dưới sông ăn được nhau.
    b = make_board([(Rat, DARK, (1, 4)), (Rat, LIGHT, (1, 5))])
    check((1, 5) in targets(b, (1, 4)), "Chuột dưới sông không ăn được Chuột dưới sông")
    # Chó dưới sông không ăn Mèo trên bờ; Chó trên bờ thì ăn được.
    b = make_board([(Dog, DARK, (4, 4)), (Cat, LIGHT, (3, 4))])
    check((3, 4) not in targets(b, (4, 4)), "Chó dưới sông ăn được Mèo trên bờ")
    b = make_board([(Dog, DARK, (3, 3)), (Cat, LIGHT, (3, 4))])
    check((3, 4) in targets(b, (3, 3)), "Chó trên bờ không ăn được Mèo trên bờ")
    # Đi vào ô sông trống vẫn được.
    b = make_board([(Rat, DARK, (0, 4)), (Cat, LIGHT, (6, 8))])
    check((1, 4) in targets(b, (0, 4)), "Chuột không xuống được ô sông trống")


def test_elephant_rat_and_traps() -> None:
    # Voi không ăn được Chuột trên đất thường.
    b = make_board([(Elephant, LIGHT, (0, 6)), (Rat, DARK, (0, 7))])
    check((0, 7) not in targets(b, (0, 6)), "Voi ăn được Chuột trên đất thường")
    # Chuột phe tối đứng trên bẫy phe sáng (3,7) mất sức: Voi sáng ăn được.
    b = make_board([(Elephant, LIGHT, (2, 7)), (Rat, DARK, (3, 7))])
    check(b.get_cell((3, 7)).piece.atk == 0, "Chuột trên bẫy địch không mất sức")
    check((3, 7) in targets(b, (2, 7)), "Voi không ăn được Chuột đang ở bẫy")
    # Chuột mất sức trên bẫy thì không ăn được Voi.
    b = make_board([(Rat, DARK, (3, 7)), (Elephant, LIGHT, (3, 6))])
    check((3, 6) not in targets(b, (3, 7)), "Chuột đang ở bẫy vẫn ăn được Voi")


def test_river_jump() -> None:
    b = make_board([(Tiger, DARK, (0, 3)), (Cat, LIGHT, (6, 8))])
    check((3, 3) in targets(b, (0, 3)), "Hổ không nhảy qua sông được")
    b = make_board([(Tiger, DARK, (0, 3)), (Rat, LIGHT, (2, 3))])
    check((3, 3) not in targets(b, (0, 3)), "Chuột dưới sông không chặn được cú nhảy")
    b = make_board([(Lion, DARK, (1, 2)), (Dog, LIGHT, (1, 4))])
    check((1, 6) not in targets(b, (1, 2)), "Chó dưới sông không chặn được cú nhảy dọc")


def test_dens() -> None:
    b = make_board([(Cat, DARK, (3, 1)), (Cat, LIGHT, (6, 8))])
    check((3, 0) not in targets(b, (3, 1)), "Quân vào được hang nhà")
    b = make_board([(Dog, LIGHT, (2, 0)), (Cat, DARK, (0, 0))])
    b.make_move(((2, 0), (3, 0)))
    check(b.winner == LIGHT, "Vào hang địch không thắng")


def test_no_moves_counts_only_on_own_turn() -> None:
    # Mèo tối ở góc bị hai Chó sáng chặn: phe tối không có nước nào.
    placements = [(Cat, DARK, (0, 0)), (Dog, LIGHT, (1, 0)), (Dog, LIGHT, (0, 1)),
                  (Lion, LIGHT, (6, 8))]
    b = make_board(placements, starting_side=LIGHT)
    check(not b.has_any_move(DARK), "Thế dựng sai: phe tối vẫn có nước")
    check(b.winner is None, "Phe tối bị xử thua khi chưa tới lượt")
    check(not b.is_game_over, "Ván bị coi là kết thúc khi phe tối chưa tới lượt")
    b.make_move(((6, 8), (6, 7)))
    check(b.side_to_move == DARK, "side_to_move sai sau nước của phe sáng")
    check(b.winner == LIGHT, "Phe tối hết nước ở lượt mình nhưng không thua")
    b = make_board(placements, starting_side=DARK)
    check(b.winner == LIGHT, "Phe tối tới lượt và hết nước nhưng không thua")


def _cycle_board() -> Board:
    return make_board([(Cat, DARK, (0, 0)), (Cat, LIGHT, (6, 8))])


DARK_CYCLE = [((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 1), (0, 1)), ((0, 1), (0, 0))]
LIGHT_CYCLE = [((6, 8), (6, 7)), ((6, 7), (5, 7)), ((5, 7), (5, 8)), ((5, 8), (6, 8))]


def test_draw_rule() -> None:
    b = _cycle_board()
    limit = Board.DRAW_PLIES_WITHOUT_CAPTURE
    for ply in range(limit):
        check(not b.is_game_over, f"Ván kết thúc sớm ở ply {ply}")
        cycle = LIGHT_CYCLE if ply % 2 == 0 else DARK_CYCLE
        b.make_move(cycle[(ply // 2) % 4])
    check(b.plies_without_capture == limit, "Đồng hồ hòa đếm sai")
    check(b.is_draw and b.is_game_over and b.winner is None, "Không hòa sau ngưỡng ply")
    check(terminal_value(b, DARK, 0) == 0, "Engine không chấm hòa = 0")
    copied = b.copy()
    check(copied.is_draw, "Bản sao mất đồng hồ hòa")
    b.undo_move(b.move_history[-1])
    check(not b.is_game_over, "undo_move không lùi đồng hồ hòa")
    # Một nước ăn quân đưa đồng hồ về 0.
    c = make_board([(Cat, DARK, (0, 0)), (Rat, LIGHT, (1, 0)), (Cat, LIGHT, (6, 8))],
                   starting_side=DARK)
    c.make_move(((0, 0), (1, 0)))
    check(c.plies_without_capture == 0, "Ăn quân không đặt lại đồng hồ hòa")


def test_repetition_rule() -> None:
    b = _cycle_board()
    shuttle_light = [((6, 8), (6, 7)), ((6, 7), (6, 8))]
    shuttle_dark = [((0, 0), (1, 0)), ((1, 0), (0, 0))]
    for ply in range(12):
        shuttle = shuttle_light if ply % 2 == 0 else shuttle_dark
        b.make_move(shuttle[(ply // 2) % 2])
    check(b.forbidden_move == shuttle_light[0], f"Không cấm nước lặp: {b.forbidden_move}")
    check(shuttle_light[0] not in b.get_valid_moves(LIGHT), "Nước lặp vẫn hợp lệ")


def test_search_scores_wins() -> None:
    # Chó sáng ở (2,0) đi một bước là vào hang tối (3,0).
    b = make_board([(Dog, LIGHT, (2, 0)), (Cat, DARK, (6, 2)), (Elephant, DARK, (6, 3))])
    move, info = SearchEngine(time_budget_s=None, max_depth=3).best_move(b, LIGHT)
    check(move == ((2, 0), (3, 0)), f"Engine không chọn nước thắng ngay: {move}")
    check(info["score"] == WIN_SCORE - 1, f"Điểm thắng sai: {info['score']}")
    check(not b.move_history, "best_move không khôi phục bàn")


def test_encode_position() -> None:
    board_str = Log.board_to_enum(Board(is_copy=True))
    for side, value in ((DARK, 1.0), (LIGHT, -1.0), (1, 1.0), (-1, -1.0)):
        tensor = encode_position(board_str, side)
        check(tensor.shape == (9, 7, 2), f"Shape sai: {tensor.shape}")
        check(np.array_equal(tensor[..., 0], encode_board(board_str)), "Kênh bàn cờ lệch encode_board")
        check(bool(np.all(tensor[..., 1] == value)), f"Kênh phe tới lượt sai cho {side!r}")


def test_log_location_and_switch() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "games"
        disabled = Log(output_dir=out, enabled=False)
        board = Board(is_copy=True)
        move = board.get_valid_moves(LIGHT)[0]
        board.make_move(move)
        disabled.insert_chess_record(board, move)
        check(disabled.save() is None and not out.exists(), "Log tắt vẫn ghi file")
        enabled = Log(output_dir=out, enabled=True)
        check(not out.exists(), "Log tạo thư mục ngay khi khởi tạo")
        check(enabled.output_file.name.startswith("games_"), "Tên file log sai tiền tố")
        enabled.insert_chess_record(board, move)
        written = enabled.save()
        check(written is not None and written.exists(), "Log bật không ghi file")


def test_model_load_failure() -> None:
    missing = Path(tempfile.gettempdir()) / "khong_ton_tai_model.h5"
    try:
        ModelEvaluator(missing, strict=True).require()
        check(False, "Model hỏng không gây lỗi ở chế độ strict")
    except RuntimeError:
        pass
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lenient = ModelEvaluator(missing)
        check(lenient.best_move(Board(is_copy=True), LIGHT) is None, "Chế độ thường phải trả None")


def _wait(gm: GameManager) -> None:
    if gm._ai_thread is not None:
        gm._ai_thread.join(timeout=10)


def test_background_autoplay() -> None:
    gm = GameManager(GameMode.CvC)
    gm.engine = SearchEngine(time_budget_s=0.05)
    gm.reset_game()
    gm.board = Board(is_copy=True)
    check(gm.update_autoplay() is False, "Frame đầu phải trả về ngay")
    check(not gm.board.move_history, "Bàn thật bị đổi khi máy đang nghĩ")
    _wait(gm)
    check(gm.update_autoplay() is True, "Không áp dụng nước sau khi máy nghĩ xong")
    check(len(gm.board.move_history) == 1 and gm.current_side == DARK, "Nước máy không được áp dụng")
    # Kết quả của ván cũ bị bỏ khi ván được reset giữa chừng.
    gm.update_autoplay()
    gm.reset_game()
    gm.board = Board(is_copy=True)
    _wait(gm)
    gm.update_autoplay()
    check(not gm.board.move_history, "Áp dụng nhầm nước của ván cũ")
    _wait(gm)
    # switch_player không còn xoá ngăn xếp quân bị bắt (đi cặp với lịch sử).
    gm.update_autoplay()
    check(len(gm.board.captured_pieces) == len(gm.board.move_history), "captured_pieces lệch lịch sử")


def test_draw_result_reachable() -> None:
    gm = GameManager(GameMode.PvP)
    gm.reset_game()
    gm.board = _cycle_board()
    gm.board._quiet_plies[-1] = Board.DRAW_PLIES_WITHOUT_CAPTURE
    check(gm.check_game_end(), "check_game_end không nhận ván hòa")
    check(gm.game_result == "DRAW" and GameState.is_over(gm.game_state), "Kết quả hòa không được ghi")


def main() -> int:
    for test in (
        test_shore_captures, test_elephant_rat_and_traps, test_river_jump, test_dens,
        test_no_moves_counts_only_on_own_turn, test_draw_rule, test_repetition_rule,
        test_search_scores_wins, test_encode_position, test_log_location_and_switch,
        test_model_load_failure, test_background_autoplay, test_draw_result_reachable,
    ):
        test()
    print("RULES_OK" if not FAILURES else f"RULES_FAIL ({len(FAILURES)})")
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    raise SystemExit(main())
