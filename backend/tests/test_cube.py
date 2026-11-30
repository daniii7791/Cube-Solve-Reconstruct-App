import pytest

from app.cube import alg_to_string, apply_moves, is_solved, parse_alg, solved_state


def run(alg, s=None):
    return apply_moves(s or solved_state(), parse_alg(alg))


def test_every_move_has_order_four():
    for b in "URFDLBMESrludfbxyz":
        assert run(f"{b} {b} {b} {b}") == solved_state()
        assert run(b) != solved_state()


def test_sexy_move_order_six():
    assert run("R U R' U' " * 6) == solved_state()


def test_sticker_directions_match_wca():
    r = run("R")
    assert [r[2], r[5], r[8]] == ["F", "F", "F"]
    assert run("U")[18:21] == ["R", "R", "R"]
    assert run("F")[6:9] == ["L", "L", "L"]


def test_equivalences():
    assert run("x") == run("R M' L'")
    assert run("y") == run("U E' D'")
    assert run("z") == run("F S B'")
    assert run("Rw") == run("r")


def test_parse_and_inverse():
    alg = "R U2 F' Rw x y2 M'"
    assert alg_to_string(parse_alg(alg)) == "R U2 F' r x y2 M'"
    moves = parse_alg("D2 F2 U' B2 R2 U' L2 D' F2 R2 U2 B' L' D' R B2 U L' F' U R'")
    s = apply_moves(solved_state(), moves)
    assert not is_solved(s)
    assert is_solved(apply_moves(s, [m.inverse() for m in reversed(moves)]))
    assert is_solved(run("x y2 z"))  # any orientation counts


def test_bad_moves_rejected():
    for bad in ["Q", "R3", "xw", "R''"]:
        with pytest.raises(ValueError):
            parse_alg(bad)
