"""
Tahap algoritma Object Spatial Estimation (Frustum-Based Point Selection).

Implementasi BASELINE: metode sederhana dan dapat dijelaskan, sebagai titik awal
dan pembanding bagi metode penelitian. Paket ini tidak boleh mengimpor rclpy:
masukan dan keluaran hanya numpy dan dataclass dari ``data_types``.

Urutan pemanggilan (lihat ``pipeline.py``):
    1. coordinate_transformation.lidar_to_camera_optical   (sekali per frame)
    2. frustum_generation.generate_frustum                 (per deteksi)
    3. frustum_point_selection.select_points_in_frustum    (per deteksi)
    4. distance_estimation.estimate_distance               (per deteksi)
    5. coordinate_transformation.camera_optical_to_base    (per deteksi, bila VALID)
    6. distance_estimation.compute_distance_to_ugv         (per deteksi, bila VALID)

Modul bantu:
    camera_projection : proyeksi titik ke piksel (K + distorsi D, atau P).
    parameters        : pembacaan dan pemeriksaan parameter YAML.

Kontrak umum: setiap fungsi boleh melempar exception apa pun. Pipeline
menangkapnya dan menandai objek terkait STATUS_PROCESSING_FAILED.
"""
