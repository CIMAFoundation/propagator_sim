import numpy as np
import pytest
import rasterio as rio
from pyproj import CRS, Transformer
from rasterio.transform import Affine

from propagator.io.geo import reproject, trim_values
from propagator.io.writer.raster_geotiff import write_geotiff


@pytest.mark.parametrize(
    "transform",
    [
        Affine(10, 0, 1000, 0, -10, 2000),
        Affine(10, 0, 1000, 0, -10, 2000) * Affine.rotation(30),
        Affine(3, -1, 1000, 1, -3, 2000),
    ],
    ids=["north-up", "rotated", "sheared"],
)
def test_trimmed_geotiff_preserves_pixel_centers(tmp_path, transform):
    values = np.zeros((8, 10), dtype=np.float32)
    values[3:5, 5:8] = 0.75
    cropped, cropped_transform = trim_values(values, transform)

    path = tmp_path / "probability.tif"
    write_geotiff(
        path,
        cropped,
        cropped_transform,
        CRS.from_epsg(3857),
        dtype=values.dtype,
    )
    with rio.open(path) as result:
        # One cell of padding puts the crop origin at column 4, row 2.
        np.testing.assert_array_equal(result.read(1), values[2:6, 4:9])
        for row, col in np.ndindex(result.shape):
            expected = transform * (col + 4.5, row + 2.5)
            assert result.xy(row, col) == pytest.approx(expected)


@pytest.mark.parametrize("trim", [False, True])
def test_reproject_keeps_opposite_corners_of_sheared_grid(trim):
    values = np.zeros((6, 6), dtype=np.float32)
    values[0, -1] = 0.75
    values[-1, 0] = 0.5
    # Both marked cells lie outside the box formed by the other two corners.
    transform = Affine(3, -1, 1000, 1, -3, 2000)
    src, dst = CRS.from_epsg(3857), CRS.from_epsg(4326)
    projected, dst_transform = reproject(
        values, transform, src, dst, trim=trim
    )

    assert 0.75 in projected
    assert 0.5 in projected
    # The lower left supplies the western limit, the upper right the northern.
    to_dst = Transformer.from_crs(src, dst, always_xy=True)
    assert dst_transform * (0, 0) == pytest.approx(to_dst.transform(994, 2006))
