"""Download, check, read and clean the UCI Horse Colic data.

The data are not part of the repository. They are downloaded once from the UCI Machine
Learning Repository, checked against SHA-256 checksums, and cached in ``data/``. A file
whose checksum does not match is never written, so a changed or corrupted download stops
the notebook instead of silently changing its numbers.
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/47/horse+colic.zip"

# SHA-256 of the two files inside the archive, unchanged since 1992. The archive itself is
# not checked: it can be repacked without its content changing.
CHECKSUMS = {
    "horse-colic.data": "270db486c78796143ffa84b4808118b3d4b96d1bd0f70bf22b3bb0bfca21e547",
    "horse-colic.test": "2c14b28c71da2a4778a6f161819804e032545a1c13f73fddf5d5b220c7ae3853",
}

# The 28 columns in the order of the files, named after horse-colic.names.
COLUMNS = [
    "surgery",
    "age",
    "hospital_number",
    "rectal_temperature",
    "pulse",
    "respiratory_rate",
    "extremities",
    "peripheral_pulse",
    "mucous_membranes",
    "capillary_refill",
    "pain",
    "peristalsis",
    "abdominal_distension",
    "nasogastric_tube",
    "nasogastric_reflux",
    "reflux_ph",
    "rectal_examination",
    "abdomen",
    "packed_cell_volume",
    "total_protein",
    "abdominal_fluid",
    "abdominal_fluid_protein",
    "outcome",
    "surgical_lesion",
    "lesion_1",
    "lesion_2",
    "lesion_3",
    "cp_data",
]

MEASUREMENTS = [
    "rectal_temperature",
    "pulse",
    "respiratory_rate",
    "reflux_ph",
    "packed_cell_volume",
    "total_protein",
    "abdominal_fluid_protein",
]

# What the codes of the clinical findings mean. The order of each entry is the clinical order
# where there is one, which is not always the order of the codes: reflux, for example, is
# coded 1 = none, 2 = more than a litre, 3 = less than a litre.
FINDINGS: dict[str, dict[int, str]] = {
    "extremities": {4: "cold", 3: "cool", 1: "normal", 2: "warm"},
    "peripheral_pulse": {4: "absent", 3: "reduced", 1: "normal", 2: "increased"},
    "mucous_membranes": {
        1: "normal pink",
        2: "bright pink",
        3: "pale pink",
        4: "pale cyanotic",
        5: "bright red",
        6: "dark cyanotic",
    },
    "capillary_refill": {1: "under 3 s", 2: "3 s or more"},
    "pain": {
        1: "none, alert",
        2: "depressed",
        3: "intermittent mild",
        4: "intermittent severe",
        5: "continuous severe",
    },
    "peristalsis": {4: "absent", 3: "hypomotile", 2: "normal", 1: "hypermotile"},
    "abdominal_distension": {1: "none", 2: "slight", 3: "moderate", 4: "severe"},
    "nasogastric_tube": {1: "none", 2: "slight", 3: "significant"},
    "nasogastric_reflux": {1: "none", 3: "under 1 l", 2: "over 1 l"},
    "rectal_examination": {4: "absent", 3: "decreased", 1: "normal", 2: "increased"},
    "abdomen": {
        1: "normal",
        2: "other",
        3: "firm feces in large intestine",
        4: "distended small intestine",
        5: "distended large intestine",
    },
    "abdominal_fluid": {1: "clear", 2: "cloudy", 3: "serosanguinous"},
}

CATEGORIES = {name: list(codes.values()) for name, codes in FINDINGS.items()}

# Everything recorded at the examination, in the order of the files. The rest of the columns
# are identifiers (hospital number), decisions (surgery) or known only in retrospect (the
# lesion columns, cp_data), and are no features.
EXAMINATION = [column for column in COLUMNS if column in MEASUREMENTS or column in FINDINGS]

OUTCOMES = {1: "lived", 2: "died", 3: "euthanised"}

# No horse has a total protein between 13 and 36: values above this are in g/l, not g/dl.
GRAMS_PER_LITRE_ABOVE = 20.0


def sha256(content: bytes) -> str:
    """Hex SHA-256 of some bytes."""
    return hashlib.sha256(content).hexdigest()


def _download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:
        content: bytes = response.read()
    return content


def ensure_files(
    directory: Path,
    url: str,
    checksums: Mapping[str, str],
    download: Callable[[str], bytes] = _download,
) -> dict[str, Path]:
    """Make sure every file in ``checksums`` is in ``directory`` with the right content.

    Files already there with the right checksum are used as they are. Otherwise the zip
    archive at ``url`` is downloaded and the files are extracted from it. A file whose
    checksum does not match raises ``ValueError`` and is not written.
    """
    directory.mkdir(parents=True, exist_ok=True)
    paths = {name: directory / name for name in checksums}
    stale = [
        name
        for name, path in paths.items()
        if not path.is_file() or sha256(path.read_bytes()) != checksums[name]
    ]
    if not stale:
        return paths

    with zipfile.ZipFile(io.BytesIO(download(url))) as archive:
        for name in stale:
            content = archive.read(name)
            actual = sha256(content)
            if actual != checksums[name]:
                raise ValueError(
                    f"{name} from {url} has SHA-256 {actual}, expected {checksums[name]}"
                )
            paths[name].write_bytes(content)
    return paths


def read_raw(source: Path | io.StringIO) -> pd.DataFrame:
    """Read one file as it is: values separated by spaces, codes as numbers, "?" as missing."""
    lesions = dict.fromkeys(("lesion_1", "lesion_2", "lesion_3"), "string")
    return pd.read_csv(source, sep=r"\s+", names=COLUMNS, na_values="?", dtype=lesions)


def load_raw(directory: Path = Path("data")) -> pd.DataFrame:
    """Both files (300 and 68 records) as one frame, downloaded if needed."""
    paths = ensure_files(directory, URL, CHECKSUMS)
    return pd.concat([read_raw(path) for path in paths.values()], ignore_index=True)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per horse: age, the 19 examination columns with readable values, the outcome.

    - A horse with two records (one per lesion, mostly with the same examination) keeps the
      first, so that no horse can help to fill in or predict itself.
    - Records without an outcome are left out.
    - Total protein is given in g/dl for some horses and in g/l for others: all become g/dl.
    - A code that the documentation does not explain becomes a missing value.
    """
    first = raw.drop_duplicates("hospital_number").dropna(subset="outcome")
    frame = first[["age", *EXAMINATION]].reset_index(drop=True)
    # The documentation says 2 = young; the files use 9.
    frame["age"] = frame["age"].map({1: "adult", 2: "young", 9: "young"})
    for column, codes in FINDINGS.items():
        frame[column] = pd.Categorical(frame[column].map(codes), categories=CATEGORIES[column])
    protein = frame["total_protein"]
    frame["total_protein"] = protein.where(~(protein > GRAMS_PER_LITRE_ABOVE), protein / 10)
    frame["outcome"] = first["outcome"].map(OUTCOMES).to_numpy()
    return frame
