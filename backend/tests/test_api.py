from conftest import draw_cube_frame


def upload(client, video_file, scramble="R U2 F' L"):
    with open(video_file, "rb") as f:
        return client.post("/api/solves", data={"scramble": scramble}, files={"video_file": ("solve.mp4", f, "video/mp4")})


def box_for(i, w=320, h=240):
    """Normalised box around the synthetic cube in frame i."""
    _, top, front = draw_cube_frame(i)
    xs = [p[0] for p in list(top) + list(front)]
    ys = [p[1] for p in list(top) + list(front)]
    return [min(xs) / w, min(ys) / h, max(xs) / w, max(ys) / h]


def test_upload_probe_and_frames(client, video_file):
    r = upload(client, video_file)
    assert r.status_code == 200, r.text
    meta = r.json()
    assert meta["frame_count"] == 45
    assert meta["width"] == 320 and abs(meta["fps"] - 60) < 0.5
    assert client.get("/api/solves").json()[0]["id"] == meta["id"]

    img = client.get(f"/api/solves/{meta['id']}/frames/10.jpg")
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    assert client.get(f"/api/solves/{meta['id']}/frames/999.jpg").status_code == 404


def test_bad_scramble_and_bad_video(client, video_file, tmp_path):
    assert upload(client, video_file, "R U Q").status_code == 400
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video")
    with open(junk, "rb") as f:
        r = client.post("/api/solves", data={"scramble": "R"}, files={"video_file": ("junk.mp4", f)})
    assert r.status_code == 400
    assert client.get("/api/solves").json() == []  # cleaned up


def test_box_labels_and_dataset_export(client, video_file):
    sid = upload(client, video_file).json()["id"]
    for i in range(0, 45, 3):
        r = client.put(f"/api/solves/{sid}/labels/{i}", json={"box": box_for(i)})
        assert r.status_code == 200, r.text
    # A negative (no cube in frame), and a box drawn right-to-left gets normalised.
    assert client.put(f"/api/solves/{sid}/labels/1", json={"box": None}).status_code == 200
    r = client.put(f"/api/solves/{sid}/labels/2", json={"box": [0.6, 0.7, 0.2, 0.1]})
    assert r.json()["box"] == [0.2, 0.1, 0.6, 0.7]
    # Degenerate and malformed boxes are rejected.
    assert client.put(f"/api/solves/{sid}/labels/4", json={"box": [0.5, 0.5, 0.501, 0.9]}).status_code == 400
    assert client.put(f"/api/solves/{sid}/labels/5", json={"box": [0.1, 0.2, 0.3]}).status_code == 400

    labels = client.get(f"/api/solves/{sid}/labels").json()
    assert len(labels) == 17 and labels["1"]["box"] is None
    assert client.get("/api/solves").json()[0]["labeled"] == 17

    from app import dataset

    counts = dataset.export()
    assert counts["train"] + counts["val"] == 17 and counts["val"] >= 1 and counts["negatives"] == 1
    yaml = (dataset.YOLO_DIR / "data.yaml").read_text()
    assert "names:" in yaml and "kpt_shape" not in yaml
    line = next(p for p in (dataset.YOLO_DIR / "labels").rglob("*.txt") if p.read_text().strip()).read_text().split()
    assert len(line) == 5 and line[0] == "0" and all(0 < float(v) < 1 for v in line[1:])

    assert client.delete(f"/api/solves/{sid}/labels/1").status_code == 200
    assert "1" not in client.get(f"/api/solves/{sid}/labels").json()


def test_model_status_without_model(client):
    m = client.get("/api/model").json()
    assert m["available"] is False and m["training"] is False
    assert client.post("/api/model/train", json={"epochs": 1}).status_code == 400  # nothing labelled


def test_frontend_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "CubeApp" in r.text
