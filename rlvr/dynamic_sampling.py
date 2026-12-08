"""Online Dynamic Sampling of DAPO as a pure-Python batch planner.

`gpu/dynamic_sampling.py` gọi đúng lớp này bên trong GRPOTrainer: mỗi vòng sinh, trainer đưa
reward từng nhóm vào `offer`, hỏi `done` để biết có cần sinh thêm prompt mới không, rồi lấy
`take` để ghép batch huấn luyện. Lớp không biết gì về tensor hay model, nên chấm được trên CPU.
"""

import math


def _validate_tolerance(tol):
    if (isinstance(tol, bool) or not isinstance(tol, (int, float))
            or not math.isfinite(tol) or tol < 0):
        raise ValueError("Tolerance must be finite and nonnegative.")


def is_signal_group(rewards: list[float], tol: float = 1e-6) -> bool:
    """Trả True nếu nhóm có tín hiệu học (signal group), xem slide 57 và 62.

    rewards là list số hữu hạn, dài ít nhất 2; tol hữu hạn và không âm.
    Không nhận bool. Ngoài miền gây ValueError. Nhóm có tín hiệu khi
    max(rewards) - min(rewards) > tol, tức advantage theo nhóm không
    đồng loạt bằng 0. Ví dụ [1, 0, 0, 1] cho True, [1, 1, 1, 1] cho False.
    """
    # Pseudo-code
    # 1. Kiểm tra rewards (list số thực hữu hạn, >= 2 phần tử, không bool) và tol -> ValueError.
    # 2. return max(rewards) - min(rewards) > tol
    _validate_tolerance(tol)
    if (not isinstance(rewards, list) or len(rewards) < 2
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) for value in rewards)):
        raise ValueError("A reward group needs at least two finite numbers, excluding bool.")
    return max(rewards) - min(rewards) > tol


class DynamicSampler:
    """Gom nhóm có tín hiệu cho đến khi đủ `need` nhóm hoặc hết `max_rounds` vòng sinh.

    need và max_rounds là int dương (không nhận bool); tol hữu hạn, không âm như ở
    is_signal_group. Ngoài miền gây ValueError.
    Thuộc tính công khai:
      need              số nhóm cần cho một batch huấn luyện
      rounds            số lần `offer` đã được gọi
      groups_generated  tổng số nhóm đã nhận qua mọi vòng
    Một vòng là một lần trainer sinh completion cho một loạt prompt.
    """

    def __init__(self, need: int, max_rounds: int = 3, tol: float = 1e-6):
        # Pseudo-code
        # 1. Kiểm tra need, max_rounds, tol -> ValueError.
        # 2. Lưu need, max_rounds, tol; rounds = 0; groups_generated = 0
        # 3. kept = [] (nhóm có tín hiệu), spare = [] (nhóm zero-std để bù)
        if type(need) is not int or need < 1 or type(max_rounds) is not int or max_rounds < 1:
            raise ValueError("need and max_rounds must be positive integers.")
        _validate_tolerance(tol)
        self.need = need
        self.max_rounds = max_rounds
        self.tol = tol
        self.rounds = 0
        self.groups_generated = 0
        self.kept = []
        self.spare = []

    def offer(self, group_rewards: list[list[float]]) -> list[int]:
        """Nhận reward của các nhóm trong một vòng, trả chỉ số toàn cục của nhóm được giữ.

        Chỉ số toàn cục đánh liên tiếp qua các vòng: vòng đầu 0..k-1, vòng sau tiếp
        từ k. Nhóm có tín hiệu được giữ theo thứ tự đến cho tới khi đủ need; nhóm
        zero-std được nhớ làm dự phòng. Gọi sau khi `done()` đã True gây
        RuntimeError. Danh sách rỗng là một vòng hợp lệ không có nhóm nào.
        """
        # Pseudo-code
        # 1. Đã done() -> RuntimeError.
        # 2. Với mỗi nhóm trong group_rewards, chỉ số toàn cục = groups_generated + vị trí:
        #        is_signal_group(nhóm) và len(kept) < need -> thêm vào kept và vào kết quả
        #        không có tín hiệu -> thêm vào spare
        # 3. rounds += 1; groups_generated += len(group_rewards)
        # 4. return các chỉ số được giữ trong vòng này
        if self.done():
            raise RuntimeError("Cannot offer groups after sampling is done.")
        if not isinstance(group_rewards, list):
            raise ValueError("A sampling round must be a list of reward groups.")
        # Validate the entire round before updating sampler state.
        signals = [is_signal_group(group, self.tol) for group in group_rewards]
        accepted = []
        for offset, signal in enumerate(signals):
            index = self.groups_generated + offset
            if signal and len(self.kept) < self.need:
                self.kept.append(index)
                accepted.append(index)
            elif not signal:
                self.spare.append(index)
        self.rounds += 1
        self.groups_generated += len(group_rewards)
        return accepted

    def done(self) -> bool:
        """True khi đã giữ đủ need nhóm có tín hiệu hoặc đã dùng hết max_rounds vòng."""
        # return đủ need nhóm trong kept hoặc rounds >= max_rounds
        return len(self.kept) >= self.need or self.rounds >= self.max_rounds

    def missing(self) -> int:
        """Số nhóm có tín hiệu còn thiếu để đủ need (không âm)."""
        # return need - len(kept)
        return max(0, self.need - len(self.kept))

    def take(self) -> dict:
        """Trả kế hoạch ghép batch, chỉ gọi được khi done() là True (nếu không: RuntimeError).

        Kết quả là dict mới:
          kept     chỉ số toàn cục của tối đa need nhóm có tín hiệu, theo thứ tự đến
          filled   chỉ số nhóm zero-std bù vào cho đủ need, theo thứ tự đến;
                   rỗng khi kept đã đủ. Nếu tổng nhóm đã thấy vẫn chưa đủ need,
                   trả ít hơn need và để trainer báo lỗi.
          rounds, groups_generated, need   như thuộc tính
          signal_rate  len(kept) / need
        Ví dụ need=2, vòng 1 [[1,1],[0,1]], vòng 2 [[0,0],[1,0]] cho kept [1, 3],
        filled [], rounds 2, groups_generated 4.
        """
        # Pseudo-code
        # 1. Chưa done() -> RuntimeError.
        # 2. filled = spare[: need - len(kept)]
        # 3. return dict mới: kept, filled, rounds, groups_generated, need,
        #    signal_rate = len(kept) / need
        if not self.done():
            raise RuntimeError("Cannot take a batch before sampling is done.")
        return {
            "kept": list(self.kept),
            "filled": self.spare[:self.missing()],
            "rounds": self.rounds,
            "groups_generated": self.groups_generated,
            "need": self.need,
            "signal_rate": len(self.kept) / self.need,
        }
