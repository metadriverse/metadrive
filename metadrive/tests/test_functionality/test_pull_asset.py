"""Tests of the asset download in metadrive/pull_asset.py with a fake download and a temporary package folder."""
import shutil
import threading
import time

import filelock

import metadrive.pull_asset as pull_asset_module


def _make_fake_download(source_dir):
    """Return a replacement of urlretrieve that zips source_dir instead of downloading."""
    def fake_urlretrieve(url, filename, *args):
        """Write the zip file of source_dir to filename."""
        shutil.make_archive(str(filename)[:-len(".zip")], "zip", root_dir=source_dir)
        return filename, None

    return fake_urlretrieve


def _make_assets_source(tmp_path, version):
    """Create a folder with assets/version.txt that the fake download packs."""
    source = tmp_path / "source"
    (source / "assets").mkdir(parents=True)
    (source / "assets" / "version.txt").write_text(version)
    return source


def test_pull_asset_holder_downloads_and_cleans_up(tmp_path, monkeypatch):
    """The process that gets the lock unpacks the assets and removes assets.zip and temp_assets."""
    root = tmp_path / "package"
    root.mkdir()
    monkeypatch.setattr(pull_asset_module, "ROOT_DIR", root)
    source = _make_assets_source(tmp_path, "new")
    monkeypatch.setattr(pull_asset_module.urllib.request, "urlretrieve", _make_fake_download(source))

    pull_asset_module.pull_asset(update=True)

    assert (root / "assets" / "version.txt").read_text() == "new"
    assert not (root / "assets.zip").exists()
    assert not (root / "temp_assets").exists()


def test_pull_asset_waiting_update_keeps_the_files_of_the_lock_holder(tmp_path, monkeypatch):
    """A process that cannot get the lock waits for it and does not remove the files of the lock holder."""
    root = tmp_path / "package"
    (root / "assets").mkdir(parents=True)
    (root / "assets" / "version.txt").write_text("old")
    monkeypatch.setattr(pull_asset_module, "ROOT_DIR", root)

    def fail_download(*args, **kwargs):
        """Fail the test if the waiting process starts a download."""
        raise AssertionError("a process that waits must not download")

    monkeypatch.setattr(pull_asset_module.urllib.request, "urlretrieve", fail_download)

    # Another process holds the lock and is in the middle of an update.
    holder = filelock.FileLock(root / "assets.lock")
    holder.acquire()
    (root / "assets.zip").write_bytes(b"download in progress")
    (root / "temp_assets").mkdir()

    errors = []

    def waiter():
        """Run pull_asset in a thread and record any error."""
        try:
            pull_asset_module.pull_asset(update=True)
        except Exception as error:  # pragma: no cover - reported below
            errors.append(error)

    thread = threading.Thread(target=waiter)
    thread.start()
    try:
        time.sleep(3)
        assert thread.is_alive(), "the waiting process returned while the other process still held the lock"
        assert (root / "assets.zip").exists()
        assert (root / "temp_assets").exists()
    finally:
        holder.release()
        thread.join(timeout=30)

    assert not thread.is_alive()
    assert not errors, errors
    assert (root / "assets.zip").exists()
    assert (root / "temp_assets").exists()


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])
