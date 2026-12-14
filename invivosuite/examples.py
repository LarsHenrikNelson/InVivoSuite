"""Example datasets for the documentation and worked examples.

The example recording (homebrew HDF5) and its Kilosort output are attached
to a GitHub release of this repository and fetched on demand with `pooch`
(download once, verify, cache). `pooch` is imported lazily so the base
package install stays lean.

Updating the dataset: run `tools/trim_recording.py` on the source recording,
attach the outputs to a new GitHub release, then bump `RELEASE_TAG` and fill
in the sha256 entries below. Until a data release is published the fetch
functions fail with a clear download error (checksums are then skipped, as
pooch logs a warning).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

RELEASE_TAG = "data-2026.12"
_BASE_URL = (
    "https://github.com/LarsHenrikNelson/InVivoSuite/releases/download/"
    f"{RELEASE_TAG}"
)

# (asset name, sha256 | None). None = not yet published/checksummed; pooch
# then skips verification and a missing asset surfaces as a download error.
_FILES: dict[str, tuple[str, str | None]] = {
    "recording": ("example_recording.hdf5", None),
    "kilosort": ("example_kilosort.zip", None),
}


def _import_pooch() -> Any:
    try:
        import pooch
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise ModuleNotFoundError(
            "invivosuite.examples needs 'pooch': pip install pooch, or "
            "pip install invivosuite[examples]."
        ) from exc
    return pooch


def data_dir() -> Path:
    """Local cache directory for example data.

    Honors the ``INVIVOSUITE_DATA_DIR`` environment variable; defaults to
    the operating system's cache location (e.g. ``~/.cache/invivosuite``).
    """
    override = os.environ.get("INVIVOSUITE_DATA_DIR")
    if override:
        return Path(override)
    pooch = _import_pooch()
    return Path(pooch.os_cache("invivosuite"))


def fetch_recording() -> Path:
    """Download the example recording (homebrew HDF5) into the cache.

    Returns
    -------
    Path to the local HDF5 file, ready for ``AcqManager(path)``.
    """
    pooch = _import_pooch()
    name, sha = _FILES["recording"]
    downloaded = pooch.retrieve(
        url=f"{_BASE_URL}/{name}",
        known_hash=sha,
        path=data_dir(),
        fname=name,
    )
    return Path(downloaded)


def fetch_kilosort() -> Path:
    """Download the example Kilosort output (zipped release asset).

    Returns
    -------
    Path to the extracted directory (``spike_times.npy``, ...), ready for
    ``SpkManager.load_kilosort(path)``.
    """
    pooch = _import_pooch()
    name, sha = _FILES["kilosort"]
    unpacked = pooch.retrieve(
        url=f"{_BASE_URL}/{name}",
        known_hash=sha,
        path=data_dir(),
        fname=name,
        processor=pooch.Unzip(),
    )
    # pooch.Unzip extracts the archive members into a sibling folder of the
    # downloaded file; all members live at the zip root, so the parent of the
    # first extracted file is the Kilosort directory.
    return Path(unpacked[0]).parent