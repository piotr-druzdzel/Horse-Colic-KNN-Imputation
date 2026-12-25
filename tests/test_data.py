from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from horse_colic import CATEGORIES, EXAMINATION, FINDINGS, MEASUREMENTS, clean, read_raw
from horse_colic.data import COLUMNS, ensure_files, sha256

# surgery age number temp pulse resp extr p.pulse mucous refill pain perist dist tube reflux
# ph rectal abdomen pcv protein fluid f.protein outcome lesion l1 l2 l3 cp
ROWS = """\
2 1 530101 38.50 66 28 3 3 ? 2 5 4 4 ? ? ? 3 5 45.00 8.40 ? ? 2 2 11300 00000 00000 2
1 9 5290409 39.10 164 84 4 1 6 2 2 4 4 1 2 5.00 3 ? 48.00 72 3 5.30 1 1 02208 00000 00000 1
1 1 530101 37.00 40 20 1 1 1 1 1 1 1 1 1 ? 1 1 40.00 6.50 1 2.00 1 1 02208 00000 00000 1
1 1 535000 ? 60 ? ? ? ? 3 ? ? ? ? 3 ? ? ? ? ? ? ? 3 1 03111 00000 00000 1
1 1 535001 38.0 60 ? ? ? ? 1 ? ? ? ? ? ? ? ? ? ? ? ? ? 1 03111 00000 00000 1
"""


def test_the_raw_file_is_read_as_it_is() -> None:
    raw = read_raw(io.StringIO(ROWS))

    assert list(raw.columns) == COLUMNS
    assert len(raw) == 5
    assert raw.loc[0, "lesion_2"] == "00000"  # a code, not the number 0
    assert raw["mucous_membranes"].isna().tolist() == [True, False, False, True, True]


def test_cleaning_keeps_one_row_per_horse_with_a_known_outcome() -> None:
    frame = clean(read_raw(io.StringIO(ROWS)))

    assert list(frame.columns) == ["age", *EXAMINATION, "outcome"]
    assert frame["outcome"].tolist() == ["died", "lived", "euthanised"]
    assert frame["pulse"].tolist() == [66, 164, 60]  # the first record of horse 530101
    assert frame["age"].tolist() == ["adult", "young", "adult"]


def test_total_protein_in_grams_per_litre_is_converted() -> None:
    frame = clean(read_raw(io.StringIO(ROWS)))

    assert frame["total_protein"].tolist()[:2] == pytest.approx([8.4, 7.2])
    assert frame["total_protein"].isna().tolist() == [False, False, True]


def test_codes_become_the_documented_categories_and_unexplained_codes_become_gaps() -> None:
    frame = clean(read_raw(io.StringIO(ROWS)))

    assert frame["extremities"].tolist()[:2] == ["cool", "cold"]
    assert frame["nasogastric_reflux"].tolist()[1:] == ["over 1 l", "under 1 l"]
    # Code 3 of the capillary refill time is not in the documentation.
    assert frame["capillary_refill"].isna().tolist() == [False, False, True]


def test_the_nineteen_examination_columns_exclude_everything_known_only_later() -> None:
    assert len(EXAMINATION) == 19
    assert set(EXAMINATION) == set(MEASUREMENTS) | set(FINDINGS)
    assert not set(EXAMINATION) & {"surgery", "outcome", "surgical_lesion", "lesion_1", "cp_data"}
    assert CATEGORIES["nasogastric_reflux"] == ["none", "under 1 l", "over 1 l"]


def archive(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zipped:
        for name, content in files.items():
            zipped.writestr(name, content)
    return buffer.getvalue()


class FakeServer:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.content = archive(files)
        self.calls = 0

    def __call__(self, url: str) -> bytes:
        self.calls += 1
        return self.content


def test_files_are_downloaded_once_checked_and_then_taken_from_the_cache(tmp_path: Path) -> None:
    files = {"a.data": b"first", "b.test": b"second"}
    checksums = {name: sha256(content) for name, content in files.items()}
    server = FakeServer({**files, "readme": b"not asked for"})

    paths = ensure_files(tmp_path, "https://example.org/x.zip", checksums, download=server)
    again = ensure_files(tmp_path, "https://example.org/x.zip", checksums, download=server)

    assert server.calls == 1
    assert paths == again
    assert {name: path.read_bytes() for name, path in paths.items()} == files
    assert not (tmp_path / "readme").exists()


def test_a_corrupted_cache_file_is_downloaded_again(tmp_path: Path) -> None:
    files = {"a.data": b"first"}
    server = FakeServer(files)
    (tmp_path / "a.data").write_bytes(b"tampered")

    ensure_files(tmp_path, "https://example.org/x.zip", {"a.data": sha256(b"first")}, server)

    assert server.calls == 1
    assert (tmp_path / "a.data").read_bytes() == b"first"


def test_a_download_with_the_wrong_checksum_is_refused_and_not_written(tmp_path: Path) -> None:
    server = FakeServer({"a.data": b"changed upstream"})

    with pytest.raises(ValueError, match="SHA-256"):
        ensure_files(tmp_path, "https://example.org/x.zip", {"a.data": sha256(b"first")}, server)

    assert not (tmp_path / "a.data").exists()
