"""Guard: analysis code must not depend on the storage format.

`invivosuite/acq/store/` is the only place allowed to import h5py (or pynwb,
once NWB support lands) or name homebrew-schema datasets. The generic
``get/set_*_dataset`` / ``get/set_*_attr`` escape hatches live on
`HDF5Store`; ``acq_manager.py`` only keeps deprecation shims that delegate to
the store, so it is exempt from the accessor-call check but not from the
schema-literal check. This test fails when an analysis module silently
recouples to a backend.
"""

from pathlib import Path

import invivosuite

ACQ_DIR = Path(invivosuite.__file__).parent / "acq"

BANNED_IMPORTS = ("h5py", "pynwb")
BANNED_CALLS = (
    ".get_file_dataset(",
    ".set_file_dataset(",
    ".get_grp_dataset(",
    ".set_grp_dataset(",
    ".get_grp_attr(",
    ".set_grp_attr(",
    ".get_grp_attrs(",
    ".get_file_attr(",
    ".set_file_attr(",
)
BANNED_LITERALS = (
    '"acqs"',
    '"coeffs"',
    '"means"',
    '"timestamps"',
    '"enabled"',
    '"wb_channels"',
)


def _analysis_sources():
    store_paths = {p.resolve() for p in (ACQ_DIR / "store").rglob("*.py")}
    # acq/pypl2/ is the Plexon PL2 DLL binding — ingestion-side format code
    # for a foreign format, not analysis code and not the homebrew schema.
    pypl2_paths = {p.resolve() for p in (ACQ_DIR / "pypl2").rglob("*.py")}
    for path in sorted(ACQ_DIR.rglob("*.py")):
        resolved = path.resolve()
        if resolved in store_paths or resolved in pypl2_paths:
            continue
        yield path


def test_no_format_imports_outside_store():
    for path in _analysis_sources():
        source = path.read_text(encoding="utf-8")
        for name in BANNED_IMPORTS:
            assert f"import {name}" not in source, (path.name, name)
            assert f"from {name}" not in source, (path.name, name)


def test_no_schema_accessors_in_analysis_modules():
    for path in _analysis_sources():
        if path.name == "acq_manager.py":
            continue  # hosts the documented deprecation shims
        source = path.read_text(encoding="utf-8")
        for call in BANNED_CALLS:
            assert call not in source, (path.name, call)


def test_no_schema_literals_outside_store():
    for path in _analysis_sources():
        source = path.read_text(encoding="utf-8")
        for literal in BANNED_LITERALS:
            assert literal not in source, (path.name, literal)
