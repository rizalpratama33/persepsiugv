# usb_cam 0.8.1 + patch stamp waktu (overlay workspace persepsiugv)

Salinan source `ros-drivers/usb_cam` tag **0.8.1**
(commit `cb2ae6bc0a312de629f84fef933fb3e07dac1ef8`), sama persis dengan paket apt
`ros-jazzy-usb-cam 0.8.1` (header `include/` identik), ditambah **satu baris** perbaikan.
Karena ada di `src/`, paket ini menimpa (overlay) usb_cam apt setelah
`source install/setup.bash`.

## Bug
`include/usb_cam/utils.hpp`, `get_epoch_time_shift_us()`, baris 97:

```cpp
// 0.8.1 (salah): tv_usec (mikrodetik) dibagi 1000 lalu dijumlahkan sebagai mikrodetik
epoch_time.tv_sec * 1000000 + epoch_time.tv_usec / 1000.0;
// patch (= upstream branch main):
epoch_time.tv_sec * 1000000 + epoch_time.tv_usec;
```

Selisih waktu epoch-monotonic dihitung sekali saat node mulai. Bagian pecahan detik
saat itu hilang, sehingga **setiap stamp gambar/camera_info mundur 0-999 ms (acak per
kali jalan, konstan selama jalan)**. Frame-nya sendiri segar; hanya stamp yang salah.

## Bukti (2026-12-06)
- Timestamp kernel V4L2 benar: frame diterima ~20 ms setelah `ts` buffer
  (`ts-monotonic, ts-src-soe`, uvcvideo `hwtimestamps=0`).
- usb_cam 0.8.1 (apt): waktu terima - stamp `camera_info` = 497, 926, 589 ms pada tiga
  kali jalan; LiDAR pada saat yang sama 29 ms. Akibatnya sinkronisasi deteksi-LiDAR
  (slop 0.05 s) salah pasangan atau tidak terpasang sama sekali.

## Status upstream
Sudah diperbaiki di branch `main` ros-drivers/usb_cam, tetapi belum ada rilis setelah
0.8.1 (CHANGELOG 0.7.0 menyebut perbaikan serupa, namun baris di 0.8.1 masih salah).

## Build ulang
Bangun dengan PATH tanpa miniconda (pkg-config/ffmpeg harus dari sistem):

```bash
cd ~/persepsiugv
env -u LD_LIBRARY_PATH -u CMAKE_PREFIX_PATH \
    PATH=$(echo $PATH | tr ':' '\n' | grep -v conda | paste -sd:) \
    bash -c 'source /opt/ros/jazzy/setup.bash; colcon build --symlink-install --packages-select usb_cam'
# cek: hanya pustaka /lib atau /usr/lib, tanpa miniconda
env -u LD_LIBRARY_PATH bash -c 'source /opt/ros/jazzy/setup.bash; source install/setup.bash; \
    ldd install/usb_cam/lib/usb_cam/usb_cam_node_exe | grep -E "conda|libav|libstdc"'
```

Uji penerimaan (2026-12-06, C50): 3 kali start ulang, waktu terima - stamp `camera_info`
median 46 ms setiap kali (sebelum patch: 497 / 926 / 589 ms).

## Menghapus overlay ini
Bila apt sudah menyediakan versi yang memperbaiki bug ini:

```bash
rm -rf ~/persepsiugv/src/usb_cam ~/persepsiugv/build/usb_cam ~/persepsiugv/install/usb_cam
```

Hapus ketiganya. Bila `install/usb_cam` tertinggal, ia tetap menimpa paket apt.
