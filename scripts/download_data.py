#!/usr/bin/env python3
"""Download the CRAX Zenodo bundle into data/zenodo/, and check the files shipped in the repository.

The repository carries the small processed data behind every figure and table (data/, designs/). The processed
videos and raw records of the printed tests, full-resolution photographs, raw field histories, optimization
histories and the complete inverse-identification runs are in one Zenodo record; data/zenodo_manifest.json lists
its archives, the files of each (with size and SHA-256), where each is extracted and which results need it. The
record's DOI is written in exactly one place, data/README.md (line "Zenodo DOI: ..."), and read from there.

Usage
    python scripts/download_data.py --list                 # the archives of the bundle (no network)
    python scripts/download_data.py                        # download and extract every archive (about 28 GB)
    python scripts/download_data.py --only optimization_histories inverse_identification_runs
    python scripts/download_data.py --only printed_tensile_tables printed_tensile_videos
    python scripts/download_data.py --verify               # check data/ and designs/ against data/MANIFEST.tsv
    python scripts/download_data.py --write-manifest       # regenerate data/MANIFEST.tsv (maintainers)

Archives are extracted to data/zenodo/<extract_to> (e.g. the printed-test videos to
data/zenodo/printed_tensile/videos_lossless/, which experiments/printed/04_track_gauge.py reads with
--zenodo data/zenodo/printed_tensile). Only the Python standard library is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
README = DATA / "README.md"
ZENODO_MANIFEST = DATA / "zenodo_manifest.json"
MANIFEST = DATA / "MANIFEST.tsv"
PENDING = "ZENODO_DOI_PENDING"
MANIFEST_TREES = ("data", "designs")


def read_doi() -> str:
    """The DOI from data/README.md (line 'Zenodo DOI: <doi>')."""
    m = re.search(r"^Zenodo DOI:\s*(\S+)", README.read_text(), flags=re.M)
    if not m:
        sys.exit(f"error: no 'Zenodo DOI:' line in {README.relative_to(ROOT)}")
    doi = m.group(1).strip("`<>")
    if doi == PENDING:
        sys.exit("error: the Zenodo record of this repository has not been published yet "
                 f"({README.relative_to(ROOT)} still says {PENDING}).\n"
                 "Every figure and table can be regenerated from the data already in the repository; the bundle is "
                 "needed only for the raw histories, videos and photographs listed by --list.")
    return doi


def record_id(doi: str) -> str:
    m = re.search(r"zenodo\.(\d+)$", doi)
    if not m:
        sys.exit(f"error: {doi!r} is not a Zenodo DOI (expected 10.5281/zenodo.<record id>)")
    return m.group(1)


def zenodo_files(rec: str) -> dict:
    """{file name: (download url, checksum 'md5:...', size)} of a published Zenodo record."""
    try:
        with urllib.request.urlopen(f"https://zenodo.org/api/records/{rec}", timeout=60) as r:
            meta = json.load(r)
    except urllib.error.HTTPError as err:
        if err.code in (403, 404, 410):
            sys.exit(f"error: Zenodo record {rec} is not public yet (HTTP {err.code}). The DOI is reserved and the "
                     "record will be published with the paper; every figure and table can already be regenerated "
                     "from the data in the repository.")
        raise
    out = {}
    for f in meta.get("files", []):
        name = f.get("key") or f.get("filename")
        url = (f.get("links") or {}).get("self") or (f.get("links") or {}).get("download")
        out[name] = (url, f.get("checksum", ""), int(f.get("size", 0)))
    return out


def download(url: str, dest: Path, checksum: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    algo, _, want = checksum.partition(":")
    h = hashlib.new(algo or "md5")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as fh:
        while chunk := r.read(1 << 20):
            fh.write(chunk)
            h.update(chunk)
    if want and h.hexdigest() != want:
        tmp.unlink()
        sys.exit(f"error: checksum mismatch for {dest.name}")
    tmp.replace(dest)


def safe_extract(archive: Path, target: Path) -> None:
    """Extract a .zip or .tar(.gz) archive, refusing members that would land outside the target folder."""
    target.mkdir(parents=True, exist_ok=True)
    root = target.resolve()
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if not (root / name).resolve().is_relative_to(root):
                    sys.exit(f"error: unsafe path {name!r} in {archive.name}")
            z.extractall(target)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            for m in t.getmembers():
                if not (root / m.name).resolve().is_relative_to(root) or m.issym() or m.islnk():
                    sys.exit(f"error: unsafe member {m.name!r} in {archive.name}")
            t.extractall(target)
    else:                                               # a plain file (e.g. one video): keep it as is
        shutil.copy2(archive, target / archive.name)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def manifest_files() -> list[Path]:
    files = []
    for tree in MANIFEST_TREES:
        for p in sorted((ROOT / tree).rglob("*")):
            if p.is_file() and p != MANIFEST and "zenodo" not in p.relative_to(ROOT).parts[1:2]:
                files.append(p)
    return files


def write_manifest() -> None:
    lines = ["path\tsize_bytes\tsha256"]
    for p in manifest_files():
        lines.append(f"{p.relative_to(ROOT).as_posix()}\t{p.stat().st_size}\t{sha256(p)}")
    MANIFEST.write_text("\n".join(lines) + "\n")
    print(f"wrote {MANIFEST.relative_to(ROOT)} ({len(lines) - 1} files)")


def verify_manifest() -> int:
    rows = [l.split("\t") for l in MANIFEST.read_text().splitlines()[1:] if l.strip()]
    bad = 0
    for path, size, digest in rows:
        p = ROOT / path
        if not p.exists():
            print(f"missing   {path}")
            bad += 1
        elif p.stat().st_size != int(size) or sha256(p) != digest:
            print(f"changed   {path}")
            bad += 1
    listed = {r[0] for r in rows}
    for p in manifest_files():
        if p.relative_to(ROOT).as_posix() not in listed:
            print(f"unlisted  {p.relative_to(ROOT).as_posix()}")
    print(f"{len(rows) - bad} of {len(rows)} files match {MANIFEST.relative_to(ROOT)}")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list the archives of the bundle and exit")
    ap.add_argument("--only", nargs="+", metavar="NAME", help="download only these archives (names from --list)")
    ap.add_argument("--keep-archives", action="store_true", help="keep the downloaded archives after extraction")
    ap.add_argument("--verify", action="store_true", help="check data/ and designs/ against data/MANIFEST.tsv")
    ap.add_argument("--write-manifest", action="store_true", help="regenerate data/MANIFEST.tsv")
    args = ap.parse_args()

    if args.write_manifest:
        write_manifest()
        return 0
    if args.verify:
        return verify_manifest()

    bundle = json.loads(ZENODO_MANIFEST.read_text())
    archives = bundle["archives"]
    if args.list:
        for a in archives:
            print(f"{a['name']:30s} {a['size_human']:>8s}  {len(a['files']):2d} file(s)  {a['what']}")
        print(f"total {bundle['total_size_human']} in {bundle['n_files']} files; DOI: see data/README.md")
        return 0
    wanted = [a for a in archives if not args.only or a["name"] in args.only]
    unknown = set(args.only or []) - {a["name"] for a in archives}
    if unknown:
        sys.exit(f"error: unknown archive(s) {sorted(unknown)}; see --list")

    files = zenodo_files(record_id(read_doi()))
    for a in wanted:
        target = ROOT / a["extract_to"]
        for f in a["files"]:
            name = f["name"]
            if name not in files:
                print(f"warning: {name} is not in the Zenodo record; skipped")
                continue
            url, checksum, size = files[name]
            dest = DATA / "zenodo" / "downloads" / name
            print(f"downloading {name} ({size / 1e6:.1f} MB)")
            download(url, dest, checksum)
            if f.get("sha256") and sha256(dest) != f["sha256"]:
                dest.unlink()
                sys.exit(f"error: SHA-256 of {name} does not match data/zenodo_manifest.json")
            safe_extract(dest, target)
            if not args.keep_archives:
                dest.unlink()
        print(f"{a['name']}: extracted to {target.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
