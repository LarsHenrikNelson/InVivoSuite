"""Create the example-data release assets from a source recording.

Trims a homebrew HDF5 recording and its Kilosort output directory to a
sample-aligned window, writes the trimmed HDF5 through the streaming store
API (peak memory: one channel), recomputes the virtual references, and
records provenance. The outputs are the files attached to the example-data
GitHub release fetched by `invivosuite.examples`.

Usage::

    uv run python tools/trim_recording.py RECORDING KS_DIR \\
        --start-sec 100 --duration-sec 30 --out-dir data_release \\
        [--matlab-indexing | --no-matlab-indexing] [--zip]

After attaching ``example_recording.hdf5`` (and ``example_kilosort.zip``
when ``--zip`` is given) to a release, bump ``RELEASE_TAG`` and fill in the
sha256 entries in ``invivosuite/examples.py`` — the script prints both
checksums to make that mechanical.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import cast

import h5py
import numpy as np

from invivosuite.acq import AcqManager
from invivosuite.acq.store import HDF5Store


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _per_channel(dataset: h5py.Dataset, n_chans: int) -> np.ndarray:
    values = np.asarray(dataset[()]).reshape(-1)
    if values.size == 1:
        values = np.full(n_chans, values[0])
    return values


def trim_recording(src: Path, out: Path, start: int, end: int) -> dict[str, object]:
    """Stream-copy ``[start, end)`` of ``src`` into a fresh recording ``out``.

    Structural metadata (coeffs, units, enabled, wb_channels, timestamps,
    sample_rate, probes, channel_maps) is carried over; the analysis window
    is reset to the full trimmed file and the virtual references are
    recomputed. AI channels are not carried over (documented limitation).
    """
    with h5py.File(src, "r") as src_file:
        n_samples = src_file["acqs"].shape[1]
        n_chans = src_file["acqs"].shape[0]
        if not (0 <= start < end <= n_samples):
            raise SystemExit(
                f"trim window [{start}, {end}) invalid for {n_samples} samples"
            )
        wb_channels = np.asarray(src_file["wb_channels"][()])
        coeffs = np.asarray(src_file["coeffs"][()])
        units = np.asarray(src_file["units"][()])
        enabled = np.asarray(src_file["enabled"][()])
        timestamps = np.asarray(src_file["timestamps"][()])
        sample_rates = _per_channel(src_file["sample_rate"], n_chans)

    manager = AcqManager(out)
    # Streaming-creation API lives on the HDF5 backend specifically.
    store = cast(HDF5Store, manager.store)
    store.create(
        acqs=None,
        wb_channels=wb_channels,
        n_samples=end - start,
        identifier="invivosuite-example",
    )
    for channel in range(n_chans):
        with h5py.File(src, "r") as src_file:
            store.write_channel(channel, src_file["acqs"][channel, start:end])
    store.set_recording_metadata(
        wb_channels=wb_channels,
        sample_rates=sample_rates,
        coeffs=coeffs,
        timestamps=timestamps,
        units=units,
        enabled=enabled,
    )
    store.compute_means()
    with h5py.File(src, "r") as src_file, h5py.File(out, "r+") as out_file:
        for key in ("probes", "channel_maps"):
            if key in src_file:
                if key in out_file:
                    del out_file[key]
                src_file.copy(key, out_file)
        out_file.attrs["start"] = 0
        out_file.attrs["end"] = end - start
    # Virtual references are cheap to recompute over the trimmed window and
    # keep the example file self-contained (no stale time-indexed traces).
    manager = AcqManager(out)
    manager.compute_virtual_ref("cmr", probe="all")
    manager.compute_virtual_ref("car", probe="all")
    return {
        "n_chans": int(n_chans),
        "n_samples": int(end - start),
        "sample_rate_hz": float(sample_rates[0]),
        "window_start_sample": int(start),
        "window_end_sample": int(end),
    }


def trim_kilosort(
    src_dir: Path,
    out_dir: Path,
    start: int,
    end: int,
    matlab_indexing: bool,
) -> dict[str, int]:
    """Subset the Kilosort arrays to the trim window (time only; the
    ``templates`` geometry is kept whole so waveforms stay renderable)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    times = np.load(src_dir / "spike_times.npy")
    base = 1 if matlab_indexing else 0
    zero_based = times.astype(np.int64) - base
    keep = (zero_based >= start) & (zero_based < end)
    np.save(
        out_dir / "spike_times.npy",
        (zero_based[keep] - start + base).astype(times.dtype),
    )
    for name in ("spike_clusters.npy", "spike_templates.npy", "amplitudes.npy"):
        source = src_dir / name
        if source.exists():
            np.save(out_dir / name, np.load(source)[keep])
    np.save(out_dir / "templates.npy", np.load(src_dir / "templates.npy"))
    for name in ("accepted_units.npy", "celltype.csv"):
        source = src_dir / name
        if source.exists():
            shutil.copyfile(source, out_dir / name)
    return {"spikes_total": int(times.size), "spikes_kept": int(keep.sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recording", type=Path, help="source HDF5 recording")
    parser.add_argument("kilosort", type=Path, help="source Kilosort directory")
    parser.add_argument("--start-sec", type=float, required=True)
    parser.add_argument("--duration-sec", type=float, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data_release"))
    parser.add_argument(
        "--matlab-indexing",
        dest="matlab_indexing",
        action="store_true",
        default=True,
        help="source spike_times are Matlab-style 1-indexed (default)",
    )
    parser.add_argument(
        "--no-matlab-indexing",
        dest="matlab_indexing",
        action="store_false",
        help="source spike_times are Kilosort-4 style 0-indexed",
    )
    parser.add_argument(
        "--zip",
        action="store_true",
        help="also write example_kilosort.zip next to the trimmed directory",
    )
    args = parser.parse_args()

    with h5py.File(args.recording, "r") as source:
        fs = float(source["sample_rate"][()])
    start = int(args.start_sec * fs)
    end = start + int(args.duration_sec * fs)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    recording_out = args.out_dir / "example_recording.hdf5"
    kilosort_out = args.out_dir / "example_kilosort"
    info = trim_recording(args.recording, recording_out, start, end)
    ks_info = trim_kilosort(
        args.kilosort, kilosort_out, start, end, args.matlab_indexing
    )
    if args.zip:
        shutil.make_archive(
            base_name=str(args.out_dir / "example_kilosort"),
            format="zip",
            root_dir=str(args.out_dir),
            base_dir="example_kilosort",
        )

    provenance = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_recording": args.recording.name,
        "source_sha256": sha256_file(args.recording),
        "trim_start_sec": args.start_sec,
        "trim_duration_sec": args.duration_sec,
        "matlab_indexing": args.matlab_indexing,
        "notes": (
            "Trim of a longer session; virtual references recomputed; AI "
            "channels not carried over. Regenerate with "
            "tools/trim_recording.py."
        ),
        **info,
        "kilosort": ks_info,
    }
    provenance_path = args.out_dir / "provenance.json"
    provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    print(f"recording: {recording_out}")
    print(f"  sha256 {sha256_file(recording_out)}")
    if args.zip:
        zip_path = args.out_dir / "example_kilosort.zip"
        print(f"kilosort zip: {zip_path}")
        print(f"  sha256 {sha256_file(zip_path)}")
    print(f"provenance: {provenance_path}")
    print(
        "Next: attach the asset(s) to a GitHub release, then bump RELEASE_TAG "
        "and the sha256 entries in invivosuite/examples.py."
    )


if __name__ == "__main__":
    main()