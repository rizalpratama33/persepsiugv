"""Uji konversi PointCloud2 driver (layout campuran) -> format kanonik XYZI."""
import array

from lidar_acquisition.cloud_format import pointcloud2_to_xyzi, xyzi_to_pointcloud2
import numpy as np
import pytest
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header

F32, U16, U8, U32, F64 = (PointField.FLOAT32, PointField.UINT16, PointField.UINT8,
                          PointField.UINT32, PointField.FLOAT64)
# velodyne_pointcloud (VLP-32C): x, y, z, intensity float32 0..255, ring uint16, time float32
VELODYNE = [('x', 0, F32, '<f4'), ('y', 4, F32, '<f4'), ('z', 8, F32, '<f4'),
            ('intensity', 12, F32, '<f4'), ('ring', 16, U16, '<u2'), ('time', 18, F32, '<f4')]
# Layout lain dengan padding dan field intensitas alternatif.
PADDED = [('x', 0, F32, '<f4'), ('y', 4, F32, '<f4'), ('z', 8, F32, '<f4'),
          ('intensity', 16, F32, '<f4'), ('t', 20, U32, '<u4'),
          ('reflectivity', 24, U16, '<u2')]
UINT8_INTENSITY = [('x', 0, F32, '<f4'), ('y', 4, F32, '<f4'), ('z', 8, F32, '<f4'),
                   ('intensity', 12, U8, 'u1'), ('timestamp', 16, F64, '<f8')]


def make_cloud(spec, point_step, values, height=1):
    n = len(values['x'])
    dt = np.dtype({'names': [s[0] for s in spec], 'formats': [s[3] for s in spec],
                   'offsets': [s[1] for s in spec], 'itemsize': point_step})
    arr = np.zeros(n, dtype=dt)
    for s in spec:
        arr[s[0]] = values.get(s[0], 0)
    msg = PointCloud2(header=Header(frame_id='velodyne'), height=height, width=n // height,
                      fields=[PointField(name=s[0], offset=s[1], datatype=s[2], count=1)
                              for s in spec],
                      is_bigendian=False, point_step=point_step,
                      row_step=point_step * (n // height), is_dense=False)
    buf = array.array('B')
    buf.frombytes(arr.tobytes())
    msg.data = buf
    return msg


def test_velodyne_organized_cloud_scaled_intensity():
    n = 8
    x = np.arange(n, dtype=float)
    x[3] = np.nan                               # titik tanpa pantulan (organize_cloud)
    vals = {'x': x, 'y': -np.arange(n), 'z': np.full(n, 0.5),
            'intensity': np.arange(n) * 30.0, 'ring': np.arange(n) % 2}
    msg = make_cloud(VELODYNE, 22, vals, height=2)
    xyzi = pointcloud2_to_xyzi(msg, 'intensity', 1.0 / 255.0)
    assert xyzi.shape == (8, 4) and xyzi.dtype == np.float32 and np.isnan(xyzi[3, 0])
    np.testing.assert_allclose(xyzi[:, 3], np.arange(n) * 30.0 / 255.0, rtol=1e-6)
    out = xyzi_to_pointcloud2(xyzi, Header(frame_id='lidar_link'), height=2, width=4)
    assert (out.height, out.width, out.point_step, out.row_step) == (2, 4, 16, 64)
    assert [f.name for f in out.fields] == ['x', 'y', 'z', 'intensity']
    assert out.is_dense is False and len(out.data) == 8 * 16


def test_padding_and_alternative_intensity_field():
    vals = {'x': [1.0, 2.0], 'y': [0.0, 0.0], 'z': [0.0, 0.0], 'intensity': [5.0, 6.0],
            'reflectivity': [100, 200]}
    msg = make_cloud(PADDED, 32, vals)
    np.testing.assert_array_equal(pointcloud2_to_xyzi(msg)[:, 3], [5.0, 6.0])
    np.testing.assert_array_equal(pointcloud2_to_xyzi(msg, 'reflectivity')[:, 3], [100, 200])


def test_uint8_intensity_unaligned_fields():
    vals = {'x': [1.0] * 3, 'y': [0.0] * 3, 'z': [0.0] * 3, 'intensity': [0, 128, 255]}
    xyzi = pointcloud2_to_xyzi(make_cloud(UINT8_INTENSITY, 24, vals))
    np.testing.assert_array_equal(xyzi[:, 3], [0.0, 128.0, 255.0])


def test_errors_and_empty():
    vals = {'x': [1.0], 'y': [0.0], 'z': [0.0], 'intensity': [1.0]}
    msg = make_cloud(VELODYNE, 22, vals)
    with pytest.raises(ValueError, match='tidak punya field'):
        pointcloud2_to_xyzi(msg, 'reflectivity')
    msg.row_step += 2
    with pytest.raises(ValueError, match='row_step'):
        pointcloud2_to_xyzi(msg)
    empty = PointCloud2(fields=msg.fields, point_step=22)
    assert pointcloud2_to_xyzi(empty).shape == (0, 4)
    with pytest.raises(ValueError, match='height'):
        xyzi_to_pointcloud2(np.zeros((3, 4), np.float32), Header(), height=2, width=2)
