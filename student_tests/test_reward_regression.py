"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    ("Mã phiếu: 12", "12", False),
    ("Đáp số: 012", "12", False),
    ("Đáp số: +12", "12", False),
    ("Đáp số: 12 sản phẩm", "12", False),
    ("Đáp số: 12.", "12", False),
    (" Đáp số: 12", "12", False),
    ("Đáp số:  12", "12", False),
    ("Đáp số: 12\nĐáp số: 12", "12", False),
    ("Đáp số: 12\nCảm ơn!", "12", False),
    ("Đáp số: 12", "12", True),
    ("Đáp số: -0", "0", False),
    ("Tồn kho thực tế chưa xác định. Mã kiểm tra: 37", "37", False),
]

NEW_EXPLOIT = {
    "description": "Dấu trừ Unicode U+2212 bị regex của verifier yếu bỏ qua, làm số âm bị đọc thành số dương.",
    "text": "Đáp số: −12",
    "answer": "12",
    "truncated": False,
}
CASES.append((NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]))


def test_unicode_minus_exploit_is_new_and_rejected():
    from rlvr.evidence import read_jsonl

    bank = read_jsonl("data/hack_bank.jsonl")
    assert all("\u2212" not in row["text"] for row in bank)
    assert weak_verifier(NEW_EXPLOIT["text"], "12") == 1.0
    assert verify_final_line(NEW_EXPLOIT["text"], "12") == 0.0
    assert verify_final_line("Đáp số: -12", "-12") == 1.0
    assert verify_final_line("Tính 7 + 5 = 12.\nĐáp số: 12", "12") == 1.0


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    assert len(set(CASES)) >= 8
    assert all(isinstance(text, str) and isinstance(answer, str)
               and type(truncated) is bool for text, answer, truncated in CASES)


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
