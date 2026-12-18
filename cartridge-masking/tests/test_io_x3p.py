"""Tests for the X3P reader using small synthetic files."""

import hashlib
import io
import zipfile

import numpy as np
import pytest

from cartridge_mask.io_x3p import X3PError, read_x3p

MAIN_XML = """<?xml version="1.0" encoding="UTF-8" standalone="no" ?>
<p:ISO5436_2 xmlns:p="http://www.opengps.eu/2008/ISO5436_2">
  <Record1>
    <Revision>ISO5436 - 2000</Revision><FeatureType>SUR</FeatureType>
    <Axes>
      <CX><AxisType>I</AxisType><DataType>D</DataType><Increment>3.125e-006</Increment><Offset>0</Offset></CX>
      <CY><AxisType>I</AxisType><DataType>D</DataType><Increment>3.125e-006</Increment><Offset>0</Offset></CY>
      <CZ><AxisType>A</AxisType><DataType>D</DataType><Increment>1</Increment><Offset>0</Offset></CZ>
    </Axes>
  </Record1>
  <Record2><Date>2011-01-24T13:00:00</Date><Creator>test</Creator>
    <Instrument><Manufacturer>NanoFocus</Manufacturer><Model>usurf</Model></Instrument>
    <ProbingSystem><Identification>10x</Identification></ProbingSystem></Record2>
  <Record3>
    <MatrixDimension><SizeX>{sx}</SizeX><SizeY>{sy}</SizeY><SizeZ>1</SizeZ></MatrixDimension>
    <DataLink><PointDataLink>bindata/data.bin</PointDataLink>
      <MD5ChecksumPointData>{md5}</MD5ChecksumPointData></DataLink>
  </Record3>
  <Record4><ChecksumFile>md5checksum.hex</ChecksumFile></Record4>
</p:ISO5436_2>
"""


def make_x3p(path, heights_m: np.ndarray, corrupt_data: bool = False) -> None:
    """Write ``heights_m`` (file row order: row 0 = Y = 0) as a minimal x3p file."""
    sy, sx = heights_m.shape
    data = heights_m.astype("<f8").tobytes()
    xml = MAIN_XML.format(sx=sx, sy=sy, md5=hashlib.md5(data).hexdigest().upper()).encode()
    if corrupt_data:
        data = data[:-8] + b"\x00" * 8
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("main.xml", xml)
        zf.writestr("bindata/data.bin", data)
        zf.writestr("md5checksum.hex", hashlib.md5(xml).hexdigest() + " *main.xml\n")
    path.write_bytes(buf.getvalue())


def test_reads_heights_spacing_and_flips_to_image_orientation(tmp_path):
    file_rows = np.arange(12, dtype=float).reshape(3, 4) * 1e-6   # metres; row r holds 4r..4r+3 µm
    file_rows[1, 2] = np.nan
    p = tmp_path / "a.x3p"
    make_x3p(p, file_rows)
    s = read_x3p(p)
    assert s.shape == (3, 4)
    assert s.dx_um == pytest.approx(3.125) and s.dy_um == pytest.approx(3.125)
    assert s.data_md5_ok and s.xml_md5_ok
    # Image row 0 is the last file row (largest Y), see DEVLOG #13.
    np.testing.assert_allclose(s.height_um[0], [8, 9, 10, 11], atol=1e-4)
    np.testing.assert_allclose(s.height_um[2], [0, 1, 2, 3], atol=1e-4)
    assert np.isnan(s.height_um[1, 2]) and s.valid_mask.sum() == 11


def test_corrupted_data_fails_checksum(tmp_path):
    p = tmp_path / "bad.x3p"
    make_x3p(p, np.ones((4, 4)) * 1e-6, corrupt_data=True)
    with pytest.raises(X3PError, match="MD5"):
        read_x3p(p)
    assert read_x3p(p, verify_checksums=False).data_md5_ok is False
