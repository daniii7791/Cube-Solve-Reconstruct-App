import cv2

from app import cube
from test_api import upload


def test_turn_labels_round_trip_and_solved_check(client, video_file):
    sid = upload(client, video_file, scramble="R U F").json()["id"]
    empty = client.get(f"/api/solves/{sid}/turns").json()
    assert empty["moves"] == [] and empty["ends_solved"] is False and empty["turn_count"] == 0
    assert empty["orientation"] == {"up": "white", "front": "green"} and empty["rotation"] == ""

    # Out of order on purpose; a rotation doesn't count as a turn.
    body = {"moves": [{"frame": 30, "move": "U'"}, {"frame": 10, "move": "x"}, {"frame": 20, "move": "x'"},
                      {"frame": 40, "move": "R'"}, {"frame": 25, "move": "F'"}]}
    r = client.put(f"/api/solves/{sid}/turns", json=body)
    assert r.status_code == 200, r.text
    data = r.json()
    assert [m["frame"] for m in data["moves"]] == [10, 20, 25, 30, 40]
    assert data["ends_solved"] is True and data["turn_count"] == 3
    assert client.get(f"/api/solves/{sid}/turns").json()["ends_solved"] is True
    assert client.get("/api/solves").json()[0]["turns_labelled"] == 5

    assert client.put(f"/api/solves/{sid}/turns", json={"moves": [{"frame": 5, "move": "Q"}]}).status_code == 400
    assert client.put(f"/api/solves/{sid}/turns", json={"moves": [{"frame": 9999, "move": "R"}]}).status_code == 400


def test_starting_orientation(client, video_file):
    sid = upload(client, video_file, scramble="R U F").json()["id"]
    # Held with yellow up, green front (a z2 from the scramble orientation): the
    # inverse scramble must be turned as seen from that grip: R->L, U->D, F->F.
    body = {"orientation": {"up": "yellow", "front": "green"},
            "moves": [{"frame": 10, "move": "F'"}, {"frame": 20, "move": "D'"}, {"frame": 30, "move": "L'"}]}
    data = client.put(f"/api/solves/{sid}/turns", json=body).json()
    assert data["orientation"] == {"up": "yellow", "front": "green"}
    assert data["ends_solved"] is True
    assert client.get(f"/api/solves/{sid}/turns").json()["orientation"]["up"] == "yellow"
    # Impossible combination: up and front on opposite faces.
    r = client.put(f"/api/solves/{sid}/turns", json={"moves": [], "orientation": {"up": "white", "front": "yellow"}})
    assert r.status_code == 400


def test_orientation_rotation_covers_all_24():
    names = list(cube.COLOR_NAME.values())
    seen = set()
    for up in names:
        for front in names:
            if front == up or cube.COLOR_FACE[front] == cube.OPPOSITE[cube.COLOR_FACE[up]]:
                continue
            s = cube.apply_moves(cube.solved_state(), cube.orientation_rotation(up, front))
            assert (cube.COLOR_NAME[s[cube.center_index("U")]], cube.COLOR_NAME[s[cube.center_index("F")]]) == (up, front)
            seen.add((up, front))
    assert len(seen) == 24
    assert cube.orientation_rotation("white", "green") == []


def test_upload_spec_limits(client, tmp_path):
    slow = tmp_path / "slow.mp4"
    w = cv2.VideoWriter(str(slow), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    from conftest import draw_cube_frame

    for i in range(10):
        w.write(draw_cube_frame(i)[0])
    w.release()
    with open(slow, "rb") as f:
        r = client.post("/api/solves", data={"scramble": "R"}, files={"video_file": ("slow.mp4", f)})
    assert r.status_code == 400 and "50 fps" in r.json()["detail"]
    assert client.get("/api/solves").json() == []


def test_spec_warnings():
    from app import video

    errors, warnings = video.spec_problems({"fps": 59.97, "width": 3840, "height": 2160, "codec": "hevc"}, 250 * 2**20)
    assert len(errors) == 1 and "200 MB" in errors[0]
    assert any("1080p" in w for w in warnings) and any("Most Compatible" in w for w in warnings)
    assert video.spec_problems({"fps": 50.0, "width": 1920, "height": 1080, "codec": "avc1"}, 90 * 2**20) == ([], [])
    assert str(cube.parse_move("Rw'")) == "r'"
