from __future__ import annotations

import gzip
import re
from pathlib import Path

import numpy as np


_DTYPES = {
    "signed char": np.int8,
    "int8": np.int8,
    "uchar": np.uint8,
    "unsigned char": np.uint8,
    "uint8": np.uint8,
    "short": np.int16,
    "signed short": np.int16,
    "int16": np.int16,
    "ushort": np.uint16,
    "unsigned short": np.uint16,
    "uint16": np.uint16,
    "int": np.int32,
    "signed int": np.int32,
    "int32": np.int32,
    "uint": np.uint32,
    "unsigned int": np.uint32,
    "uint32": np.uint32,
    "float": np.float32,
    "double": np.float64,
}


def read_nrrd(path: str | Path) -> tuple[np.ndarray, dict[str, str]]:
    path = Path(path)
    with path.open("rb") as handle:
        header_bytes = bytearray()
        while True:
            line = handle.readline()
            if not line:
                raise ValueError(f"NRRD header is incomplete: {path}")
            header_bytes.extend(line)
            if line in (b"\n", b"\r\n"):
                break
        payload = handle.read()

    header = _parse_header(bytes(header_bytes))
    sizes = tuple(int(value) for value in header["sizes"].split())
    dtype = np.dtype(_DTYPES[header["type"].strip().lower()])
    if header.get("endian", "little").lower() == "big":
        dtype = dtype.newbyteorder(">")
    if header.get("encoding", "raw").lower() == "gzip":
        payload = gzip.decompress(payload)
    elif header.get("encoding", "raw").lower() not in {"raw", "txt", "text", "ascii"}:
        raise ValueError(f"Unsupported NRRD encoding in {path}: {header.get('encoding')}")

    if header.get("encoding", "raw").lower() in {"txt", "text", "ascii"}:
        values = np.fromstring(payload.decode("utf-8"), sep=" ", dtype=dtype)
    else:
        values = np.frombuffer(payload, dtype=dtype)
    expected = int(np.prod(sizes))
    if values.size != expected:
        raise ValueError(f"NRRD payload size mismatch for {path}: {values.size} != {expected}")
    array = values.reshape(sizes, order="F").transpose(2, 1, 0).copy()
    return array, header


def _parse_header(raw: bytes) -> dict[str, str]:
    lines = raw.decode("utf-8", errors="replace").splitlines()
    if not lines or not lines[0].startswith("NRRD"):
        raise ValueError("File is not an NRRD file")
    header: dict[str, str] = {}
    for line in lines[1:]:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        header[key.strip().lower()] = value.strip()
    return header


def spacing_xyz(header: dict[str, str]) -> tuple[float, float, float]:
    directions = header.get("space directions", "")
    vectors = re.findall(r"\(([^)]+)\)", directions)
    if len(vectors) != 3:
        raise ValueError("NRRD space directions are unavailable")
    spacing = []
    for vector in vectors:
        values = [float(value) for value in vector.split(",")]
        spacing.append(float(np.linalg.norm(values)))
    return tuple(spacing)


def geometry_signature(header: dict[str, str]) -> tuple[tuple[int, ...], tuple[float, float, float], str, str]:
    sizes = tuple(int(value) for value in header["sizes"].split())
    return sizes, spacing_xyz(header), header.get("space", ""), header.get("space origin", "")


def require_same_grid(reference: dict[str, str], candidate: dict[str, str]) -> None:
    for key in ("space", "sizes"):
        if not reference.get(key) or reference[key].lower().split() != candidate.get(key, "").lower().split():
            raise ValueError(f"NRRD grid mismatch: {key}")
    for key, count in (("space origin", 1), ("space directions", 3)):
        def vectors(header):
            tuples = re.findall(r"\(([^)]+)\)", header.get(key, ""))
            matrix = np.array([[float(value) for value in entry.split(",")] for entry in tuples])
            if matrix.shape != (count, 3) or not np.isfinite(matrix).all():
                raise ValueError(f"Invalid NRRD {key}")
            return matrix
        if not np.allclose(vectors(reference), vectors(candidate), rtol=0, atol=1e-4):
            raise ValueError(f"NRRD grid mismatch: {key}")
