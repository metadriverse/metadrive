"""Tests of pull_asset with a stand-in download in a temporary folder."""
import threading
import time
import zipfile

import filelock
import pytest

from metadrive import pull_asset as pull_asset_module


class _FakeDownload:
    """
    Stands in for urllib.request.urlretrieve. It writes a small assets.zip and counts how often it is called.
    """
    def __init__(self):
        """
        Start with zero calls.
        """
        self.calls = 0

    def __call__(self, url, path, *args):
        """
        Write a zip file that holds assets/version.txt to path.
        """
        self.calls += 1
        with zipfile.ZipFile(path, "w") as f:
            f.writestr("assets/version.txt", "test")


def _hold_lock(root, seconds, before_release=None):
    """
    Play another process: a thread takes the asset lock, keeps it for some seconds, calls before_release, and
    releases the lock. Returns the thread after the lock is taken.
    """
    taken = threading.Event()

    def work():
        """
        Take the lock, wait, then release it.
        """
        with filelock.FileLock(root / "assets.lock"):
            taken.set()
            time.sleep(seconds)
            if before_release is not None:
                before_release()

    thread = threading.Thread(target=work)
    thread.start()
    assert taken.wait(10)
    return thread


@pytest.fixture
def asset_dir(tmp_path, monkeypatch):
    """
    Point pull_asset to an empty folder, replace the download, and make the 10 second wait short.
    The wait gives up after 100 rounds, so a process that waits forever fails the test.
    """
    download = _FakeDownload()
    real_sleep = time.sleep
    long_sleeps = []

    def fake_sleep(seconds):
        """
        Shorten the wait between two tries to take the lock. Leave shorter sleeps as they are.
        """
        if seconds < 5:
            return real_sleep(seconds)
        long_sleeps.append(seconds)
        if len(long_sleeps) > 100:
            raise RuntimeError("pull_asset is still waiting for the other process")
        real_sleep(0.05)

    monkeypatch.setattr(pull_asset_module, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(pull_asset_module.urllib.request, "urlretrieve", download)
    monkeypatch.setattr(pull_asset_module.time, "sleep", fake_sleep)
    return tmp_path, download


def test_pull_asset_downloads(asset_dir):
    """
    With no other process around, pull_asset downloads and unpacks the assets and removes the zip file.
    """
    root, download = asset_dir
    pull_asset_module.pull_asset(update=False)
    assert (root / "assets" / "version.txt").exists()
    assert download.calls == 1
    assert not (root / "assets.zip").exists() and not (root / "temp_assets").exists()


def test_pull_asset_retries_when_other_process_fails(asset_dir):
    """
    Another process holds the lock and then gives up without pulling the assets.
    The waiting process must take the lock and download the assets itself.
    """
    root, download = asset_dir
    other = _hold_lock(root, 1.5)
    try:
        pull_asset_module.pull_asset(update=False)
    finally:
        other.join()
    assert (root / "assets" / "version.txt").exists()
    assert download.calls == 1


def test_pull_asset_waits_for_other_process(asset_dir):
    """
    Another process holds the lock and is in the middle of an update: old assets exist and its zip file is on disk.
    The waiting process must not remove the zip file of the other process, and must not download again.
    """
    root, download = asset_dir
    (root / "assets").mkdir()
    (root / "assets" / "version.txt").write_text("old")
    (root / "assets.zip").write_text("download of the other process")
    zip_exists_at_release = []

    def finish():
        """
        The other process finishes: record if its zip file is still there, then write the new version.
        """
        zip_exists_at_release.append((root / "assets.zip").exists())
        (root / "assets" / "version.txt").write_text("new")

    other = _hold_lock(root, 1.5, finish)
    try:
        pull_asset_module.pull_asset(update=True)
    finally:
        other.join()
    assert zip_exists_at_release == [True]
    assert (root / "assets" / "version.txt").read_text() == "new"
    assert download.calls == 0
