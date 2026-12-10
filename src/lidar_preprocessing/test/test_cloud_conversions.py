"""Uji konversi PointCloud2 <-> numpy dan TransformStamped -> matriks."""
import array

from geometry_msgs.msg import TransformStamped
from lidar_preprocessing import cloud_conversions as conv
import numpy as np
import pytest
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header

F32, U16, F64 = PointField.FLOAT32, PointField.UINT16, PointField.FLOAT64
# Layout velodyne_pointcloud: x, y, z, intensity (float32), ring (uint16), time (float32)
VELODYNE = [('x', 0, F32, '<f4'), ('y', 4, F32, '<f4'), ('z', 8, F32, '<f4'),
            ('intensity', 12, F32, '<f4'), ('ring', 16, U16, '<u2'), ('time', 18, F32, '<f4')]


def make_cloud(spec, point_step, values, height=1):
    n = len(values['x'])
    dt = np.dtype({'names': [s[0] for s in spec], 'formats': [s[3] for s in spec],
                   'offsets': [s[1] for s in spec], 'itemsize': point_step})
    arr = np.zeros(n, dtype=dt)
    for s in spec:
        arr[s[0]] = values[s[0]]
    msg = PointCloud2(header=Header(frame_id='lidar_link'), height=height, width=n // height,
                      fields=[PointField(name=s[0], offset=s[1], datatype=s[2], count=1)
                              for s in spec],
                      is_bigendian=False, point_step=point_step,
                      row_step=point_step * (n // height), is_dense=False)
    buf = array.array('B')
    buf.frombytes(arr.tobytes())
    msg.data = buf
    return msg


def test_velodyne_layout_to_xyzi_and_back():
    vals = {'x': [1.0, np.nan, 3.0, 4.0], 'y': [0.0, 0.0, -1.0, 2.0], 'z': [0.5] * 4,
            'intensity': [10.0, 20.0, 30.0, 255.0], 'ring': [0, 1, 0, 1], 'time': [0.0] * 4}
    msg = make_cloud(VELODYNE, 22, vals, height=2)
    xyzi = conv.pointcloud2_to_xyzi(msg)
    assert xyzi.shape == (4, 4) and xyzi.dtype == np.float32 and np.isnan(xyzi[1, 0])
    np.testing.assert_array_equal(xyzi[:, 3], vals['intensity'])
    finite = xyzi[np.isfinite(xyzi).all(axis=1)]
    out = conv.xyzi_to_pointcloud2(finite, Header(frame_id='lidar_link'))
    assert (out.height, out.width, out.point_step, out.is_dense) == (1, 3, 16, True)
    np.testing.assert_array_equal(conv.pointcloud2_to_xyzi(out), finite)


def test_conversion_errors():
    vals = {'x': [1.0], 'y': [0.0], 'z': [0.0], 'intensity': [1.0], 'ring': [0], 'time': [0.0]}
    msg = make_cloud(VELODYNE, 22, vals)
    with pytest.raises(ValueError, match='tidak punya field'):
        conv.pointcloud2_to_xyzi(msg, 'reflectivity')
    msg.row_step += 2
    with pytest.raises(ValueError, match='row_step'):
        conv.pointcloud2_to_xyzi(msg)


def test_transform_to_matrix():
    tf = TransformStamped()
    tf.transform.translation.x, tf.transform.translation.z = 0.5, 1.2
    tf.transform.rotation.z = tf.transform.rotation.w = 2 ** -0.5    # yaw 90 deg
    T = conv.transform_to_matrix(tf)
    np.testing.assert_allclose(T @ [1.0, 0.0, 0.0, 1.0], [0.5, 1.0, 1.2, 1.0], atol=1e-12)
    tf.transform.rotation.z = tf.transform.rotation.w = 0.0
    with pytest.raises(ValueError):
        conv.transform_to_matrix(tf)
