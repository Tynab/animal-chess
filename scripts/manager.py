"""Điều phối ván chơi, thao tác chuột và lựa chọn nước đi của máy.

Model Keras được nạp lười đúng một lần và dự đoán toàn bộ nước hợp lệ theo
batch. Khi model thiếu hoặc không tương thích, game tự hạ cấp sang minimax thay
vì dừng đột ngột.
"""

from pathlib import Path
import os
import random
import threading
import warnings

import numpy as np

from scripts.board import Board
from scripts.bot import Bot
from scripts.common import BEST_MODEL_PATH, GameMode, GameState, PlayerSide, Size, SPAN
from scripts.encoding import PIECE_ENCODING, encode_board, encode_piece, encode_position
from scripts.log import Log
from scripts.search import SearchEngine


class ModelEvaluator:
    """Tách riêng toàn bộ phần "ML" ra khỏi GameManager: nạp model Keras một
    lần duy nhất (lazy), dự đoán theo batch cho mọi nước hợp lệ, và tự hạ cấp
    êm (trả None) khi model thiếu file hoặc không tương thích.

    GameManager chỉ giữ đúng MỘT instance của lớp này (self.evaluator) và ủy
    quyền toàn bộ việc chọn nước bằng model sang đây; bản thân GameManager
    không còn đụng tới TensorFlow/Keras nữa.
    """

    def __init__(self, model_path, strict: bool = False) -> None:
        # Ép kiểu Path ngay từ đầu để log lỗi/so sánh đường dẫn nhất quán.
        self.model_path = Path(model_path)
        # strict=True (dùng cho arena/đo sức mạnh): model không nạp được là
        # lỗi cấu hình cần dừng ngay, thay vì âm thầm trả None khiến mọi ván
        # bị tính hòa và kết luận so sánh sai.
        self.strict = strict
        # Cache model đã nạp thành công; None = "chưa nạp" hoặc "nạp hỏng".
        self._model = None
        # Cờ nhớ lỗi nạp: một khi đã hỏng thì coi như hỏng vĩnh viễn, không
        # thử nạp lại ở mỗi frame/mỗi lượt đi (tránh spam I/O + traceback).
        self._model_unavailable = False

    def _load_model(self):
        """Nạp model một lần; ghi nhớ lỗi để không thử lại ở mỗi frame."""

        # Đã có sẵn trong cache -> trả về luôn, không nạp lại từ đĩa.
        if self._model is not None:
            return self._model
        # Đã từng nạp lỗi ở lượt trước -> không thử lại nữa, trả None ngay.
        if self._model_unavailable:
            return None
        try:
            # Import trễ (bên trong try) để không bắt buộc cài TensorFlow
            # khi người chơi chỉ dùng chế độ PvP/minimax, không cần AI.
            from tensorflow.keras.models import load_model

            self._model = load_model(self.model_path, compile=False)
        except (OSError, ValueError, ImportError) as error:
            # OSError: thiếu file/không đọc được; ValueError: định dạng .h5
            # hỏng/không khớp kiến trúc; ImportError: chưa cài TensorFlow.
            self._model_unavailable = True
            if self.strict:
                raise RuntimeError(
                    f"Không thể nạp model {self.model_path}: {error}"
                ) from error
            # Cảnh báo đúng một lần duy nhất (không lặp lại mỗi lần gọi) rồi
            # để nguyên self._model = None cho các lời gọi sau tự hạ cấp.
            warnings.warn(
                f"Không thể nạp model {self.model_path}: {error}", stacklevel=2
            )
        return self._model

    def require(self) -> None:
        """Nạp model ngay; raise RuntimeError nếu không được (kể cả khi strict=False)."""

        if self._load_model() is None:
            raise RuntimeError(f"Không thể nạp model {self.model_path}")

    def _input_channels(self, model) -> int:
        """Số kênh đầu vào của model: 1 = model cũ (chỉ bàn cờ), 2 = có kênh phe đi."""

        shape = getattr(model, "input_shape", None)
        try:
            return int(shape[-1]) if shape and shape[-1] else 1
        except (TypeError, ValueError):
            return 1

    def best_move(self, board, side):
        """Dự đoán batch và chọn max cho phe tối, min cho phe sáng."""

        # Nạp lười: chỉ chạm tới TensorFlow đúng lúc cần dự đoán nước đi.
        model = self._load_model()
        moves = board.get_valid_moves(side)
        # Không có model (thiếu/hỏng) hoặc hết nước đi hợp lệ -> trả None để
        # tầng gọi (GameManager.autoplay) tự hạ cấp sang minimax/alpha-beta.
        if model is None or not moves:
            return None

        # Model mới (2 kênh) biết phe tới lượt; model cũ (1 kênh) chỉ thấy bàn.
        with_side = self._input_channels(model) >= 2
        encoded_boards = []
        for move in moves:
            # Thử từng nước ứng viên trên chính bàn rồi hoàn tác ngay, rẻ hơn
            # board.copy() cho mỗi nước và không làm đổi bàn của người gọi.
            board.make_move(move)
            try:
                board_str = Log.board_to_enum(board)
                encoded_boards.append(
                    encode_position(board_str, board.side_to_move)
                    if with_side
                    else encode_board(board_str)[..., np.newaxis]
                )
            finally:
                board.undo_move(move)
        # Gộp toàn bộ ứng viên thành một batch duy nhất -> một lần predict,
        # nhanh hơn hẳn so với gọi predict() riêng lẻ cho từng nước.
        batch = np.stack(encoded_boards, axis=0)
        scores = np.asarray(model.predict(batch, verbose=0)).reshape(-1)
        # Quy ước điểm số: phe tối (dark) muốn điểm cao nhất (argmax), phe
        # sáng (light) muốn điểm thấp nhất (argmin) — cùng một model, hai
        # hướng tối ưu đối nghịch theo phe đang đi.
        index = int(
            np.argmax(scores) if PlayerSide.is_dark(side) else np.argmin(scores)
        )
        return moves[index]


class GameManager:
    """Giữ state ván chơi và nối UI với bàn cờ, bot, log, model AI."""

    # Giữ alias để code/test cũ dùng GameManager.PIECE_ENCODING vẫn chạy được.
    PIECE_ENCODING = PIECE_ENCODING

    def __init__(
        self, game_mode: int = GameMode.PvC, model_path=BEST_MODEL_PATH
    ) -> None:
        self.game_mode = game_mode
        self.model_path = Path(model_path)
        # Toàn bộ việc nạp model + dự đoán batch nay do ModelEvaluator lo;
        # GameManager không còn tự giữ self._model/_model_unavailable nữa.
        self.evaluator = ModelEvaluator(model_path)
        self.engine = SearchEngine(time_budget_s=float(os.getenv("SEARCH_TIME_S", "1.0")))
        self.log = Log()
        self.board = Board()
        self.game_state = GameState.NEW
        self.game_result = None
        self.current_side = PlayerSide.LIGHT
        self.opponent_side = PlayerSide.DARK
        self.selected_piece = None
        self.focused_piece = None
        # Trạng thái nước đi máy chạy nền (xem update_autoplay): luồng đang
        # tính, kết quả (thế hệ, nước) và bộ đếm thế hệ để bỏ kết quả cũ khi
        # ván bị reset giữa lúc máy đang nghĩ.
        self._ai_thread = None
        self._ai_result = None
        self._ai_generation = 0

    def reset_game(self) -> None:
        """Khởi tạo ván mới và luôn trả lượt đầu cho phe sáng."""

        self.board = Board()
        self.game_state = GameState.RUNNING
        self.game_result = None
        self.current_side = PlayerSide.LIGHT
        self.opponent_side = PlayerSide.DARK
        self.selected_piece = None
        self.focused_piece = None
        # Nước máy đang tính dở (nếu có) thuộc ván cũ: tăng thế hệ để bỏ qua.
        self._ai_generation += 1

    def switch_player(self) -> None:
        # Không xoá board.captured_pieces: ngăn xếp này phải luôn đi cặp với
        # move_history (undo_move và luật hòa dựa vào cả hai).
        self.current_side, self.opponent_side = self.opponent_side, self.current_side

    def _cell_at_mouse(self, mouse_position: tuple[int, int]):
        """Đổi pixel sang ô và chặn click ngoài vùng bàn cờ."""

        x, y = mouse_position
        if not (0 <= x < Size.BOARD[0] and 0 <= y < Size.BOARD[1]):
            return None
        return self.board.get_cell((x // SPAN, y // SPAN))

    def handle_piece_focus(self, mouse_position: tuple[int, int]) -> None:
        cell = self._cell_at_mouse(mouse_position)
        self.focused_piece = cell.piece if cell else None

    def handle_piece_selection(self, mouse_position: tuple[int, int]) -> None:
        cell = self._cell_at_mouse(mouse_position)
        if cell and cell.piece and cell.piece.side == self.current_side:
            self.selected_piece = cell.piece

    def handle_piece_move(self, mouse_position: tuple[int, int]) -> bool:
        """Thử di chuyển quân đang chọn; trả về True khi đã đi thành công."""

        target_cell = self._cell_at_mouse(mouse_position)
        if self.selected_piece is None or target_cell is None:
            return False
        if target_cell not in self.selected_piece.available_cells(self.board):
            return False

        move = (self.selected_piece.position, target_cell.position)
        self.selected_piece = None
        self._apply_move(move)
        return True

    def _apply_move(self, move) -> None:
        """Đi một nước (của người hoặc máy), ghi log, kết thúc ván hoặc đổi lượt."""

        if move is None:
            # Không còn nước đi: luật thắng/thua của Board đã tính trường hợp này.
            self.check_game_end()
            return
        self.board.make_move(move)
        self.log.insert_chess_record(self.board, move)
        if self.check_game_end():
            self.log.save()
            return
        self.switch_player()

    def autoplay(self) -> None:
        """Cho máy đi ĐỒNG BỘ bằng engine alpha-beta (dùng cho công cụ headless).

        Giao diện dùng ``update_autoplay`` để cửa sổ không bị đứng khi máy nghĩ.
        """

        move, _ = self.engine.best_move(self.board, self.current_side)
        self._apply_move(move)

    def _ai_worker(self, board, side: str, generation: int) -> None:
        """Chạy trong luồng nền: tìm nước trên BẢN SAO bàn cờ, không đụng bàn thật."""

        try:
            move, _ = self.engine.best_move(board, side)
        except Exception as error:  # noqa: BLE001 - giữ cửa sổ sống, báo lỗi rồi đi nước khác
            warnings.warn(f"Engine lỗi, chọn nước hợp lệ đầu tiên: {error}", stacklevel=2)
            moves = board.get_valid_moves(side)
            move = moves[0] if moves else None
        self._ai_result = (generation, move)

    @property
    def is_ai_thinking(self) -> bool:
        """True khi máy đang tính nước ở luồng nền."""

        return self._ai_thread is not None and self._ai_thread.is_alive()

    def update_autoplay(self) -> bool:
        """Gọi mỗi frame ở lượt máy; không chặn vòng lặp giao diện.

        Frame đầu: khởi chạy luồng nền tính nước trên bản sao bàn cờ rồi trả về
        ngay, nên nước vừa đi của người được vẽ trước khi máy nghĩ. Các frame
        sau: khi luồng xong thì áp dụng nước lên bàn thật. Kết quả của ván cũ
        (đã reset) bị bỏ qua. Trả về True nếu frame này đã đi một nước.
        """

        if self._ai_thread is not None:
            if self._ai_thread.is_alive():
                return False
            self._ai_thread = None
            generation, move = self._ai_result
            self._ai_result = None
            if generation == self._ai_generation and GameState.is_running(self.game_state):
                self._apply_move(move)
                return True
        if not GameState.is_running(self.game_state):
            return False
        self._ai_thread = threading.Thread(
            target=self._ai_worker,
            args=(self.board.copy(), self.current_side, self._ai_generation),
            daemon=True,
        )
        self._ai_thread.start()
        return False

    def computer_move(self):
        """Chọn nước bằng minimax/alpha-beta rồi ưu tiên lộ trình ngắn."""

        search_board = self.board.copy()
        if random.choice((False, True)):
            _, best_moves = Bot.minimax(search_board, self.current_side, 2, True)
        else:
            _, best_moves = Bot.minimax_alpha_beta_pruning(
                search_board,
                self.current_side,
                2,
                float("-inf"),
                float("inf"),
                True,
            )
        best_moves = best_moves or self.board.get_valid_moves(self.current_side)
        if not best_moves:
            return None

        use_bfs = (
            self.algorithm_random(len(self.board.pieces_of[self.opponent_side])) == 1
        )
        routed = (
            self.breadth_first_search_moves(best_moves)
            if use_bfs
            else self.a_star_search_moves(best_moves)
        )
        return random.choice(routed or best_moves)

    def _route_moves(self, best_moves: list[tuple], search) -> list[tuple]:
        """Lọc các nước tốt đồng thời là bước đầu của lộ trình ngắn nhất."""

        shortest = float("inf")
        routed = []
        for piece in self.board.pieces_of[self.current_side]:
            paths, _ = search(
                self.board,
                piece,
                piece.position,
                piece.weaker_pieces_positions(self.board),
            )
            if not paths:
                continue
            for distance, path in paths:
                if len(path) < 2:
                    continue
                move = (path[0], path[1])
                if move not in best_moves:
                    continue
                if distance < shortest:
                    shortest, routed = distance, [move]
                elif distance == shortest:
                    routed.append(move)
        # Khử trùng lặp nhưng giữ nguyên thứ tự để kết quả dễ kiểm tra.
        return list(dict.fromkeys(routed))

    def breadth_first_search_moves(self, best_moves: list[tuple]) -> list[tuple]:
        return self._route_moves(best_moves, Bot.breadth_first_search)

    def a_star_search_moves(self, best_moves: list[tuple]) -> list[tuple]:
        return self._route_moves(best_moves, Bot.a_star_search)

    def ai_move(self):
        """Ủy quyền chọn nước cho model AI (CNN) qua self.evaluator.

        Chỉ còn là lớp vỏ mỏng (thin delegator): mọi logic nạp model, dự
        đoán batch, argmax/argmin đều nằm trong ModelEvaluator.best_move.
        Không còn là lựa chọn mặc định của autoplay() (nay dùng
        self.engine.best_move) — giữ lại làm nước đi tham chiếu (baseline)
        và phục vụ các đấu trường (Rung 3) so sánh với engine tìm kiếm sâu.
        """

        return self.evaluator.best_move(self.board, self.current_side)

    def check_game_end(self) -> bool:
        """Kiểm tra ván đã kết thúc; nếu có, chuyển sang OVER và ghi kết quả.

        Là method (không phải property) vì có tác dụng phụ lên game_state.
        """

        if not self.board.is_game_over:
            return False
        winner = self.board.winner
        self.game_state = GameState.OVER
        self.game_result = f"{winner.upper()}\nWIN!!!" if winner else "DRAW"
        return True

    # Giữ API cũ: GameManager.encode_board/encode_piece vẫn gọi được như trước,
    # nhưng triển khai thật nay chỉ còn ở scripts.encoding (một nguồn sự thật).
    encode_piece = staticmethod(encode_piece)
    encode_board = staticmethod(encode_board)

    @staticmethod
    def algorithm_random(opponent_pieces: int) -> int:
        """Nghiêng về BFS khi đối phương còn nhiều quân; nghiêng về A* ở tàn cuộc."""

        bounded = max(0, min(8, opponent_pieces))
        return random.choice([1] * (8 + bounded * 2) + [2] * (24 - bounded * 2))
