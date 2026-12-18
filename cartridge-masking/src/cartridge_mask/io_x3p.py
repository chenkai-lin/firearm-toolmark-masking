"""Reader for ISO 5436-2 / ISO 25178-72 X3P surface-topography files.

An X3P file is a zip archive that contains:

* ``main.xml``         - metadata (axes, pixel spacing, matrix size, instrument, ...)
* ``bindata/data.bin`` - the height matrix as little-endian binary values
* ``md5checksum.hex``  - MD5 checksum of ``main.xml``

The XML also stores the MD5 checksum of ``data.bin``. Both checksums are
verified, so a corrupted or truncated file is reported instead of silently
returning wrong heights.

Layout convention: the binary data is stored with the X index running fastest,
row by row from Y = 0 upwards (ISO 5436-2 axes: origin at the lower-left, Y up).
The matrix is returned in **image orientation**, shape ``(SizeY, SizeX)``:
row 0 is the top of the view (largest Y), so the rows are flipped relative to
the file. This orientation was verified against the NIST BF-S photographs of
the same cartridge cases (DEVLOG #13). Heights are converted to micrometres.
"""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# X3P data-type codes -> numpy little-endian dtypes.
_DTYPES = {
    "I": np.dtype("<i2"),  # 16-bit signed integer
    "L": np.dtype("<i4"),  # 32-bit signed integer
    "F": np.dtype("<f4"),  # 32-bit float
    "D": np.dtype("<f8"),  # 64-bit float
}

METRES_TO_MICROMETRES = 1e6


class X3PError(ValueError):
    """Raised when an X3P file is malformed or fails its checksum."""


@dataclass
class X3PSurface:
    """A height map read from an X3P file.

    Attributes:
        height_um: Height matrix in micrometres, shape (rows=Y, cols=X), in image
            orientation (row 0 = top of the view). Invalid (unmeasured) points are NaN.
        dx_um: Pixel spacing along X (columns), in micrometres.
        dy_um: Pixel spacing along Y (rows), in micrometres.
        metadata: Selected metadata fields from main.xml (instrument, date, ...).
        data_md5_ok: True if data.bin matches the MD5 stored in main.xml
            (None if the file stores no checksum).
        xml_md5_ok: True if main.xml matches md5checksum.hex
            (None if the file has no md5checksum.hex).
    """

    height_um: np.ndarray
    dx_um: float
    dy_um: float
    metadata: dict = field(default_factory=dict)
    data_md5_ok: bool | None = None
    xml_md5_ok: bool | None = None

    @property
    def valid_mask(self) -> np.ndarray:
        """Boolean mask of measured (non-NaN) points."""
        return np.isfinite(self.height_um)

    @property
    def shape(self) -> tuple[int, int]:
        return self.height_um.shape


def _strip_namespaces(root: ET.Element) -> None:
    """Remove XML namespaces in place so tags can be searched by plain names."""
    for elem in root.iter():
        if isinstance(elem.tag, str) and "}" in elem.tag:
            elem.tag = elem.tag.split("}", 1)[1]


def _text(root: ET.Element, path: str, default: str | None = None) -> str | None:
    node = root.find(path)
    if node is None or node.text is None:
        return default
    return node.text.strip()


def _axis(root: ET.Element, name: str) -> dict:
    """Read one axis description (CX, CY or CZ) from Record1."""
    base = f"Record1/Axes/{name}"
    if root.find(base) is None:
        raise X3PError(f"main.xml has no axis {name}")
    return {
        "axis_type": _text(root, f"{base}/AxisType", "I"),
        "data_type": _text(root, f"{base}/DataType", "D"),
        "increment": float(_text(root, f"{base}/Increment", "1")),
        "offset": float(_text(root, f"{base}/Offset", "0")),
    }


def read_x3p(path: str | Path, verify_checksums: bool = True) -> X3PSurface:
    """Read an X3P file and return its height map in micrometres.

    Args:
        path: Path to the .x3p file.
        verify_checksums: If True, raise X3PError when a stored MD5 checksum
            does not match. If False, only record the result on the returned object.

    Returns:
        X3PSurface with the height matrix (rows=Y, cols=X) in micrometres.
    """
    path = Path(path)
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        if "main.xml" not in names:
            raise X3PError(f"{path.name}: main.xml not found")
        xml_bytes = zf.read("main.xml")
        root = ET.fromstring(xml_bytes)
        _strip_namespaces(root)

        # Record 1: axes. X and Y must be incremental axes with a fixed pitch.
        cx, cy, cz = _axis(root, "CX"), _axis(root, "CY"), _axis(root, "CZ")
        for name, ax in (("CX", cx), ("CY", cy)):
            if ax["axis_type"] != "I":
                raise X3PError(f"{path.name}: axis {name} is not incremental; not supported")

        # Record 3: matrix size and the link to the binary data.
        size_x = int(_text(root, "Record3/MatrixDimension/SizeX"))
        size_y = int(_text(root, "Record3/MatrixDimension/SizeY"))
        size_z = int(_text(root, "Record3/MatrixDimension/SizeZ", "1"))
        if size_z != 1:
            raise X3PError(f"{path.name}: SizeZ={size_z}; only single-layer surfaces are supported")
        data_link = _text(root, "Record3/DataLink/PointDataLink")
        if data_link is None or data_link not in names:
            raise X3PError(f"{path.name}: point data '{data_link}' not found in archive")
        data_bytes = zf.read(data_link)

        # Checksum of the binary data (stored inside main.xml).
        data_md5_ok = None
        expected_data_md5 = _text(root, "Record3/DataLink/MD5ChecksumPointData")
        if expected_data_md5:
            data_md5_ok = hashlib.md5(data_bytes).hexdigest().lower() == expected_data_md5.lower()

        # Checksum of main.xml (stored in md5checksum.hex; first token is the hash).
        xml_md5_ok = None
        checksum_file = _text(root, "Record4/ChecksumFile", "md5checksum.hex")
        if checksum_file in names:
            stored = zf.read(checksum_file).decode("ascii", "replace").split()
            if stored:
                xml_md5_ok = hashlib.md5(xml_bytes).hexdigest().lower() == stored[0].lower()

        # Optional validity mask (used by integer data types): one bit per point.
        valid_bits = None
        valid_link = _text(root, "Record3/DataLink/ValidPointsLink")
        if valid_link and valid_link in names:
            valid_bits = zf.read(valid_link)

    if verify_checksums:
        if data_md5_ok is False:
            raise X3PError(f"{path.name}: MD5 checksum of {data_link} does not match main.xml")
        if xml_md5_ok is False:
            raise X3PError(f"{path.name}: MD5 checksum of main.xml does not match {checksum_file}")

    # Decode the height values.
    dtype = _DTYPES.get(cz["data_type"])
    if dtype is None:
        raise X3PError(f"{path.name}: unsupported Z data type {cz['data_type']!r}")
    expected_bytes = size_x * size_y * dtype.itemsize
    if len(data_bytes) != expected_bytes:
        raise X3PError(
            f"{path.name}: data.bin has {len(data_bytes)} bytes, expected {expected_bytes} "
            f"({size_y} x {size_x} x {dtype.itemsize})"
        )
    raw = np.frombuffer(data_bytes, dtype=dtype).reshape(size_y, size_x)
    height_m = raw.astype(np.float64)
    if cz["data_type"] in ("I", "L"):
        # Integer data are scaled by the Z increment and offset.
        height_m = height_m * cz["increment"] + cz["offset"]
    if valid_bits is not None:
        bits = np.unpackbits(np.frombuffer(valid_bits, dtype=np.uint8), bitorder="little")
        valid = bits[: size_x * size_y].astype(bool).reshape(size_y, size_x)
        height_m[~valid] = np.nan
    # File rows run from Y = 0 (bottom) upwards; flip to image orientation (row 0 = top).
    height_m = np.ascontiguousarray(height_m[::-1])

    metadata = {
        "file": path.name,
        "size_x": size_x,
        "size_y": size_y,
        "z_data_type": cz["data_type"],
        "date": _text(root, "Record2/Date"),
        "creator": _text(root, "Record2/Creator"),
        "manufacturer": _text(root, "Record2/Instrument/Manufacturer"),
        "model": _text(root, "Record2/Instrument/Model"),
        "objective": _text(root, "Record2/ProbingSystem/Identification"),
        "comment": _text(root, "Record2/Comment"),
    }

    return X3PSurface(
        height_um=(height_m * METRES_TO_MICROMETRES).astype(np.float32),
        dx_um=cx["increment"] * METRES_TO_MICROMETRES,
        dy_um=cy["increment"] * METRES_TO_MICROMETRES,
        metadata=metadata,
        data_md5_ok=data_md5_ok,
        xml_md5_ok=xml_md5_ok,
    )
