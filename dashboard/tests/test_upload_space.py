"""QA round 4, LOW-SPACE: adding files to Analyze with too little free space says what is true and what to do."""
import errno
from types import SimpleNamespace

import pytest

import main
from test_contract_shapes import fake_analyze  # noqa: F401  (fixture)

LIMIT = 20 * 2 ** 30
WAY_AROUND = " Paste the file's path instead: that makes no copy. Or free some space and try again."


def say(uploads, free):
    return (f"Not enough free space on drive {uploads.drive[0].upper()}. Files added here are copied there first, which needs "
            f"20 GB free, and there are {free} GB." + WAY_AROUND)


def stopped(uploads, free):
    return (f"Not enough free space on drive {uploads.drive[0].upper()}. Files added here are copied there first, 20 GB must "
            f"stay free, and this copy left only {free} GB." + WAY_AROUND)


@pytest.fixture
def space(monkeypatch):
    """``space(a, b, ...)``: what the drive has free at each look; the last amount stays."""
    monkeypatch.setattr(main, "MIN_FREE_BYTES", LIMIT)

    def install(*amounts):
        left = list(amounts)
        monkeypatch.setattr(main.shutil, "disk_usage",
                            lambda path: SimpleNamespace(free=left.pop(0) if len(left) > 1 else left[0]))
    return install


def send(client, route):
    field = "file" if route == "/analysis/" else "files"
    return client.post(route, files=[(field, ("a.mkv", b"x" * 100))])


@pytest.mark.parametrize("route", ["/analysis/", "/analyze-multiple/"])
@pytest.mark.parametrize("free,said", [(15_600_000_000, "14.5"), (LIMIT - 1, "19.9")])
def test_an_upload_refused_for_low_space(client, isolated_uploads, space, route, free, said):
    space(free)
    r = send(client, route)
    assert (r.status_code, r.json()) == (507, {"detail": say(isolated_uploads, said)})
    assert list(isolated_uploads.iterdir()) == []


@pytest.mark.parametrize("route", ["/analysis/", "/analyze-multiple/"])
def test_the_upload_limit_itself_is_unchanged(client, fake_analyze, space, route):
    space(LIMIT)
    assert send(client, route).status_code == 200


def test_a_copy_that_uses_up_the_space_is_stopped_and_removed(isolated_uploads, space):
    space(LIMIT - 1)
    chunks = [b"x" * (50 * 1024 * 1024), b""]
    file = SimpleNamespace(filename="a.mkv", size=None, file=SimpleNamespace(read=lambda n: chunks.pop(0), close=lambda: None))
    with pytest.raises(main.HTTPException) as error:
        main.save_upload(file)
    assert (error.value.status_code, error.value.detail) == (507, stopped(isolated_uploads, "19.9"))
    assert list(isolated_uploads.iterdir()) == []


def test_a_full_drive_says_the_same(isolated_uploads, space):
    space(LIMIT)

    def full(n):
        raise OSError(errno.ENOSPC, "No space left on device")
    file = SimpleNamespace(filename="a.mkv", size=None, file=SimpleNamespace(read=full, close=lambda: None))
    with pytest.raises(main.HTTPException) as error:
        main.save_upload(file)
    assert (error.value.status_code, error.value.detail) == (507, stopped(isolated_uploads, "0"))


def test_a_pasted_path_really_works_with_the_same_little_space(client, fake_analyze, isolated_uploads, space, tmp_path):
    space(1)
    film = tmp_path / "film.mkv"
    film.write_bytes(b"x")
    r = client.get("/analyze-path/", params={"path": str(film)})
    assert r.status_code == 200
    assert client.get(f"/job/{r.json()['job_id']}").json()["status"] == "done"
    assert list(isolated_uploads.iterdir()) == []
