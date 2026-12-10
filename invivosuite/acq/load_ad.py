from collections import namedtuple
from pathlib import Path

import numpy as np

from .acq_manager import AcqManager

PL2Ad = namedtuple("PL2Ad", "adfrequency n timestamps fragmentcounts ad")

__all__ = [
    "load_hdf5_acqs",
    "load_pl2_acqs",
]


def _import_pypl2():
    """Lazily import the Plexon PL2 wrappers (requires the Plexon DLL, Windows only).

    Importing at module load time would make the whole package unimportable on
    machines without the DLL (e.g. CI runners); keep these imports inside the
    functions that actually read PL2 files.
    """
    from .pypl2 import PL2AnalogChannelInfo, PL2FileInfo, PyPL2FileReader, pl2_ad

    return PL2AnalogChannelInfo, PL2FileInfo, PyPL2FileReader, pl2_ad


def load_pl2_acqs(
    pl2_path: str | Path,
    save_path: str | Path = "",
    start: int = 0,
    end: int | None = None,
):
    """Convert a Plexon PL2 file into a homebrew HDF5 recording.

    Enabled ``WB*`` analog channels become the wideband recording; enabled
    ``AI*`` analog channels (e.g. the signals that drive lasers for
    optogenetic stimulation) are stored in the ``ai`` group with their
    per-channel sample rate, scaling, units, first-sample timestamp and
    source name. Channels are read from the PL2 and written to the HDF5 one
    at a time, so peak memory is a single channel rather than the whole
    recording.

    Args:
        pl2_path: Path to the PL2 file (Windows + Plexon DLL required).
        save_path: HDF5 output path; defaults to the PL2 path with an
            ``.hdf5`` suffix. A directory writes ``<pl2 stem>.hdf5`` into it.
        start: First sample of the conversion window.
        end: Last sample (exclusive); None = end of the recording.

    Returns:
        An `AcqManager` bound to the new HDF5 file, or None when the PL2
        file could not be read.

    Raises:
        ValueError: When the PL2 file contains no enabled ``WB*`` channels.
    """
    name = Path(pl2_path).stem
    PL2AnalogChannelInfo, PL2FileInfo, PyPL2FileReader, pl2_ad = _import_pypl2()
    if save_path == "":
        save_path = Path(pl2_path).with_suffix(".hdf5")
    else:
        save_path = Path(save_path)
        if save_path.suffix != ".hdf5":
            save_path = save_path.with_suffix(".hdf5")
    reader = PyPL2FileReader()
    handle = reader.pl2_open_file(pl2_path)
    file_info = PL2FileInfo()
    res = reader.pl2_get_file_info(handle, file_info)
    if res == 0:
        return None

    # Analog channels carry both the wideband (WB*) and the auxiliary analog
    # inputs (AI*); the channel info structs are kept for the per-channel
    # units and names written with the data below.
    nchannels = file_info.m_TotalNumberOfAnalogChannels
    wb_channels = []
    ai_channels = []
    wb_info = {}
    ai_info = {}
    for i in range(nchannels):
        ad_info = PL2AnalogChannelInfo()
        ad_res = reader.pl2_get_analog_channel_info(handle, i, ad_info)
        if ad_info.m_ChannelEnabled and ad_res != 0:
            channel_name = ad_info.m_Name.decode("ascii")
            if channel_name[:2] == "WB":
                wb_channels.append(i)
                wb_info[i] = ad_info
            if channel_name[:2] == "AI":
                ai_channels.append(i)
                ai_info[i] = ad_info
    if not wb_channels:
        reader.pl2_close_file(handle)
        raise ValueError(f"No enabled WB channels found in {pl2_path}.")

    acq_man = AcqManager(save_path)
    store = acq_man.store

    # The first wideband channel fixes the recording length; it is written
    # straight into the preallocated dataset instead of being held for a
    # full in-memory matrix.
    data = pl2_ad(pl2_path, wb_channels[0])
    if end is None or end > data.ad.size:
        end = data.ad.size
    n_samples = end - start
    store.create(
        acqs=None,
        wb_channels=np.asarray(wb_channels),
        n_samples=n_samples,
        identifier=name,
    )

    fs = np.zeros(len(wb_channels))
    coeffs = np.zeros(len(wb_channels))
    timestamps = np.zeros(len(wb_channels))
    units = []
    for index, channel in enumerate(wb_channels):
        if index > 0:
            data = pl2_ad(pl2_path, channel)
        store.write_channel(index, data.ad[start:end])
        fs[index] = data.adfrequency
        coeffs[index] = data.coeff
        timestamps[index] = data.timestamps[0]
        units.append(wb_info[channel].m_Units)

    ai_fs = np.zeros(len(ai_channels))
    ai_coeffs = np.zeros(len(ai_channels))
    ai_timestamp = np.zeros(len(ai_channels))
    ai_units = []
    ai_names = []
    ai_n_samples = None
    for index, channel in enumerate(ai_channels):
        data = pl2_ad(pl2_path, channel)
        row = np.asarray(data.ad[start:end], dtype=np.int16)
        if ai_n_samples is None:
            # The first analog channel fixes the ai dataset length; analog
            # channels are often sampled slower than the wideband.
            ai_n_samples = row.size
        if row.size < ai_n_samples:
            padded = np.zeros(ai_n_samples, np.int16)
            padded[: row.size] = row
            acq_man.callback(
                f"AI channel {channel} has {row.size} samples, shorter than "
                f"the {ai_n_samples}-sample ai dataset; zero-padding the "
                "tail."
            )
            row = padded
        elif row.size > ai_n_samples:
            acq_man.callback(
                f"AI channel {channel} has {row.size} samples, longer than "
                f"the {ai_n_samples}-sample ai dataset; truncating."
            )
            row = row[:ai_n_samples]
        store.write_ai_channel(index, row, n_channels=len(ai_channels))
        ai_fs[index] = data.adfrequency
        ai_coeffs[index] = data.coeff
        ai_timestamp[index] = data.timestamps[0]
        ai_units.append(ai_info[channel].m_Units)
        ai_names.append(ai_info[channel].m_Name)

    store.set_recording_metadata(
        wb_channels=np.asarray(wb_channels),
        sample_rates=fs,
        coeffs=coeffs,
        timestamps=timestamps,
        units=np.asarray(units),
        enabled=np.ones(len(wb_channels), np.int16),
    )
    store.compute_means()
    if ai_channels:
        store.set_ai_metadata(
            fs=ai_fs,
            coeffs=ai_coeffs,
            units=np.asarray(ai_units),
            timestamps=ai_timestamp,
            names=np.asarray(ai_names),
        )
    acq_man.close()
    reader.pl2_close_file(handle)
    return acq_man


def load_hdf5_acqs(directory: str):
    """Load every HDF5 file under ``directory`` into a list of ``AcqManager``
    instances (lazy — the files stay on disk and data is only read on access).

    Returns base ``AcqManager`` instances (the data-access layer). Wrap them
    in ``SpkLFPManager`` (via ``invivosuite.acq.SpkLFPManager``) before
    running spike/LFP analyses.
    """
    path = Path(directory)
    acqs = []
    for i in path.rglob("*.hdf5"):
        acqs.append(AcqManager(i))
    return acqs
