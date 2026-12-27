"""CPU-only packing and round-trip verification for compact reference prefixes.

The archive stores the float32 values produced by ``numpy.loadtxt``.  ``mode``
can be ``float32`` for an exact numerical round trip, or ``int16`` for one
affine scale/offset per input column.  Decoding emits ordinary CSV files with
their original basenames for MotionLib.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Iterable

import numpy as np


VERSION = 1


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _array_sha(array: np.ndarray) -> str:
    # A fixed little-endian representation makes integrity hashes portable.
    canonical = np.ascontiguousarray(array, dtype="<f4")
    return _sha_bytes(canonical.tobytes(order="C"))


def _load_csv(path: Path) -> np.ndarray:
    x = np.loadtxt(path, delimiter=",", dtype=np.float32, ndmin=2)
    if x.ndim != 2 or not x.shape[0] or not x.shape[1]:
        raise ValueError(f"CSV must be a non-empty 2D numeric matrix: {path}")
    if not np.isfinite(x).all():
        raise ValueError(f"CSV contains non-finite values: {path}")
    return np.ascontiguousarray(x, dtype=np.float32)


def pack_csvs(paths: Iterable[str | os.PathLike], archive: str | os.PathLike,
              mode: str = "float32") -> dict:
    """Pack ordered CSV paths into one verified NPZ archive.

    ``float32`` preserves every value as loaded by NumPy. ``int16`` uses a
    global per-column affine quantizer across all input files. The archive
    includes basenames, row counts, source-file hashes, and hashes of the
    loaded float32 matrices. File names must be unique.
    """
    if mode not in {"float32", "int16"}:
        raise ValueError("mode must be 'float32' or 'int16'")
    files = [Path(p) for p in paths]
    if not files:
        raise ValueError("At least one CSV path is required")
    names = [p.name for p in files]
    if len(set(names)) != len(names):
        raise ValueError("CSV basenames must be unique in an archive")
    arrays = [_load_csv(p) for p in files]
    ncols = arrays[0].shape[1]
    if any(a.shape[1] != ncols for a in arrays):
        raise ValueError("All CSV files in one archive must have the same column count")
    lengths = np.asarray([a.shape[0] for a in arrays], dtype=np.int64)
    joined = np.concatenate(arrays, axis=0)
    source_sha = np.asarray([_sha_bytes(p.read_bytes()) for p in files], dtype="U64")
    value_sha = np.asarray([_array_sha(a) for a in arrays], dtype="U64")
    raw_bytes = np.asarray([p.stat().st_size for p in files], dtype=np.int64)

    fields = dict(
        version=np.asarray(VERSION, dtype=np.int32),
        mode=np.asarray(mode),
        names=np.asarray(names, dtype=f"U{max(map(len, names))}"),
        lengths=lengths,
        ncols=np.asarray(ncols, dtype=np.int32),
        source_sha256=source_sha,
        float32_sha256=value_sha,
        source_bytes=raw_bytes,
    )
    if mode == "float32":
        fields["payload"] = np.ascontiguousarray(joined, dtype=np.float32)
    else:
        # Reserve -32768 and use a symmetric, precisely bounded integer range.
        lo = joined.min(axis=0).astype(np.float64)
        hi = joined.max(axis=0).astype(np.float64)
        offset = (lo + hi) * 0.5
        scale = np.maximum(np.abs(hi - offset), np.abs(lo - offset)) / 32767.0
        constant = scale == 0
        scale[constant] = 1.0
        q = np.rint((joined.astype(np.float64) - offset) / scale)
        q = np.clip(q, -32767, 32767).astype(np.int16)
        q[:, constant] = 0
        fields.update(payload=q, scale=scale, offset=offset)

    target = Path(archive)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    np.savez_compressed(target, **fields)
    return dict(archive=str(target), mode=mode, files=len(files), rows=int(lengths.sum()),
                columns=int(ncols), source_csv_bytes=int(raw_bytes.sum()),
                archive_bytes=target.stat().st_size)


def decode_npz(archive: str | os.PathLike, out_dir: str | os.PathLike,
               verify: bool = True) -> dict:
    """Decode an archive to ordinary CSVs under ``out_dir`` and verify values.

    Existing output directories are allowed only when empty, to avoid replacing
    user data. Returned file paths preserve the source CSV basenames.
    """
    archive = Path(archive)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Decode directory is not empty: {out}")
    with np.load(archive, allow_pickle=False) as z:
        version = int(z["version"])
        if version != VERSION:
            raise ValueError(f"Unsupported archive version {version}")
        mode = str(z["mode"].item())
        names = [str(x) for x in z["names"].tolist()]
        if any(Path(n).name != n or n in {"", ".", ".."} for n in names):
            raise ValueError("Archive contains an unsafe file name")
        lengths = z["lengths"].astype(np.int64)
        ncols = int(z["ncols"])
        payload = z["payload"]
        source_sha = [str(x) for x in z["source_sha256"].tolist()]
        value_sha = [str(x) for x in z["float32_sha256"].tolist()]
        source_bytes = z["source_bytes"].astype(np.int64)
        if mode == "float32":
            joined = np.asarray(payload, dtype=np.float32)
        elif mode == "int16":
            joined = payload.astype(np.float64) * z["scale"] + z["offset"]
            joined = joined.astype(np.float32)
        else:
            raise ValueError(f"Unknown stored mode {mode!r}")

    if len(names) != len(lengths) or len(names) != len(source_sha) or len(names) != len(value_sha):
        raise ValueError("Archive metadata length mismatch")
    if joined.shape != (int(lengths.sum()), ncols):
        raise ValueError(f"Payload shape mismatch: {joined.shape}")
    results = []
    start = 0
    for name, rows, expected_hash, raw_sha, raw_size in zip(
            names, lengths.tolist(), value_sha, source_sha, source_bytes.tolist()):
        matrix = np.ascontiguousarray(joined[start:start + rows], dtype=np.float32)
        start += rows
        if mode == "float32" and verify and _array_sha(matrix) != expected_hash:
            raise ValueError(f"Float32 payload hash mismatch for {name}")
        dest = out / name
        # Nine significant decimal digits round-trip all IEEE float32 values.
        np.savetxt(dest, matrix, delimiter=",", fmt="%.9g")
        reloaded = _load_csv(dest)
        if reloaded.shape != matrix.shape:
            raise ValueError(f"Decoded CSV shape mismatch for {name}")
        if mode == "float32" and verify and _array_sha(reloaded) != expected_hash:
            raise ValueError(f"CSV text round-trip was not lossless for {name}")
        results.append(dict(name=name, rows=int(rows), columns=ncols,
                            source_sha256=raw_sha, source_bytes=int(raw_size),
                            decoded_bytes=dest.stat().st_size,
                            loaded_float32_sha256=_array_sha(reloaded),
                            values_exact=(bool(np.array_equal(reloaded, matrix)))))
    return dict(archive=str(archive), mode=mode, decoded_dir=str(out), files=results)


def _compare_source(paths: list[Path], decoded_dir: Path) -> dict:
    abs_sum = 0.0
    count = 0
    max_abs = 0.0
    exact = True
    for src in paths:
        a = _load_csv(src)
        b = _load_csv(decoded_dir / src.name)
        if a.shape != b.shape:
            raise ValueError(f"Shape mismatch after decode: {src.name}")
        d = np.abs(a.astype(np.float64) - b.astype(np.float64))
        max_abs = max(max_abs, float(d.max(initial=0.0)))
        abs_sum += float(d.sum(dtype=np.float64))
        count += int(d.size)
        exact = exact and bool(np.array_equal(a, b))
    return dict(max_abs_error=max_abs, mean_abs_error=(abs_sum / count if count else 0.0),
                values_exact=exact, values_compared=count)


def run_smoke(prefix_root: str | os.PathLike, out_root: str | os.PathLike) -> dict:
    """Pack, decode, and measure each available ``T*/clips/*.csv`` group."""
    root, out = Path(prefix_root), Path(out_root)
    archive_dir = out / "archives"
    archive_dir.mkdir(parents=True, exist_ok=True)
    stages = {}
    for stage_dir in sorted(p for p in root.glob("T*") if p.is_dir()):
        paths = sorted((stage_dir / "clips").glob("*.csv"))
        if not paths:
            continue
        original_bytes = sum(p.stat().st_size for p in paths)
        modes = {}
        for mode in ("float32", "int16"):
            archive = archive_dir / f"{stage_dir.name}_{mode}.npz"
            record = pack_csvs(paths, archive, mode)
            with tempfile.TemporaryDirectory(prefix=f"cl47_{stage_dir.name}_{mode}_") as td:
                decoded = decode_npz(archive, td, verify=True)
                errors = _compare_source(paths, Path(td))
            modes[mode] = dict(**record, **errors,
                               size_ratio_vs_csv=(record["archive_bytes"] / original_bytes),
                               csv_to_archive_reduction=(original_bytes / record["archive_bytes"]
                                                         if record["archive_bytes"] else None),
                               decoded_files=len(decoded["files"]))
        stages[stage_dir.name] = dict(file_count=len(paths), csv_bytes=original_bytes,
                                      modes=modes)
    report = dict(version=VERSION, source=str(root), cpu_only=True,
                  semantics="float32 mode is bitwise exact relative to NumPy-loaded float32 matrices; int16 mode reports decoded CSV error",
                  stages=stages)
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "compact_smoke.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pack = sub.add_parser("pack")
    pack.add_argument("archive")
    pack.add_argument("paths", nargs="+")
    pack.add_argument("--mode", choices=("float32", "int16"), default="float32")
    dec = sub.add_parser("decode")
    dec.add_argument("archive")
    dec.add_argument("out_dir")
    smoke = sub.add_parser("smoke")
    smoke.add_argument("--prefix-root", default=str(Path(__file__).resolve().parent.parent / "CL46" / "prefix_v2"))
    smoke.add_argument("--out-root", default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()
    if args.command == "pack":
        result = pack_csvs(args.paths, args.archive, args.mode)
    elif args.command == "decode":
        result = decode_npz(args.archive, args.out_dir)
    else:
        result = run_smoke(args.prefix_root, args.out_root)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
