import numpy as np

from app import turnmodel


def fake_scores(starts, moves, classes, n_frames=200, length=4):
    """Turn score high during each move, and that move's class most likely there."""
    p_turn = np.full(n_frames, 0.05)
    p_move = np.full((n_frames, len(classes)), 0.2 / len(classes))
    for s, m in zip(starts, moves):
        p_turn[s:s + length] = 0.95
        p_move[s:s + length, classes.index(m)] = 0.8
    return p_turn, p_move / p_move.sum(1, keepdims=True)


def test_align_segments_recovers_turn_starts():
    classes = ["R", "R'", "U", "U'", "F"]
    moves = ["R", "U", "R'", "U'", "F", "R"]
    starts = [20, 25, 30, 35, 90, 140]          # a fast trigger, a pause, then two more
    p_turn, p_move = fake_scores(starts, moves, classes)
    got, conf = turnmodel.align_segments(p_turn, p_move, classes, moves, min_len=3, move_weight=2.0, pause_bias=1.0)
    assert got == starts
    assert len(conf) == len(moves) and all(0 <= c <= 1 for c in conf)


def test_align_segments_keeps_order_with_no_signal():
    classes = ["R", "U"]
    moves = ["R", "U", "R", "U"]
    p_turn = np.full(50, 0.5)
    p_move = np.full((50, 2), 0.5)
    got, _ = turnmodel.align_segments(p_turn, p_move, classes, moves)
    assert got == sorted(got) and len(set(got)) == len(got)
