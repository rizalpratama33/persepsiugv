"""
Penerima data UDP (objek, peta, status, info stream) di thread terpisah.

Thread ini juga melakukan pemrosesan ringan (decode protokol, dekompresi zlib peta,
pembuatan gambar peta) sehingga thread GUI hanya menggambar. Hasil dikirim lewat
sinyal Qt (queued ke thread GUI).
"""
import socket
import threading
import time

from PySide6.QtCore import QObject, Signal

from . import protocol as proto
from .map_render import render


class DataReceiver(QObject):
    # msg_type, objek hasil decode (MapImage untuk MSG_MAP), rx monotonic, stamp UGV (ns)
    message = Signal(int, object, float, object)   # stamp ns > 32 bit: jangan pakai int
    failed = Signal(str)

    def __init__(self, bind_address: str, port: int, recv_buffer: int = 1 << 22,
                 reassembly_timeout_s: float = 0.5):
        super().__init__()
        self.bind_address, self.port = bind_address, int(port)
        self.recv_buffer = int(recv_buffer)
        self.reasm = proto.Reassembler(reassembly_timeout_s)
        self.decode_errors = 0
        self.last_decode_error = ''
        self._lock = threading.Lock()
        self._running = False
        self._thread = None
        self.sock = None

    def start(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, self.recv_buffer)
        self.sock.bind((self.bind_address, self.port))     # OSError bila port terpakai
        self.sock.settimeout(0.2)
        self._running = True
        self._thread = threading.Thread(target=self._run, name='gcs-data-rx', daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self.sock is not None:
            self.sock.close()

    def stats(self) -> dict:
        with self._lock:
            s = dict(self.reasm.stats)
            s['decode_errors'] = self.decode_errors
            s['last_decode_error'] = self.last_decode_error
            s['last_version_seen'] = self.reasm.last_version_seen
            return s

    def _run(self):
        while self._running:
            try:
                data = self.sock.recv(65535)
            except socket.timeout:
                with self._lock:
                    self.reasm.expire(time.monotonic())
                continue
            except OSError as err:
                if self._running:
                    self.failed.emit(f'socket data: {err}')
                return
            now = time.monotonic()
            with self._lock:
                msg = self.reasm.feed(data, now)
                self.reasm.expire(now)
            if msg is None:
                continue
            try:
                obj = proto.DECODERS[msg.msg_type](msg.payload)
                if msg.msg_type == proto.MSG_MAP:
                    obj = render(obj)
            except (proto.ProtocolError, ValueError) as err:
                with self._lock:
                    self.decode_errors += 1
                    self.last_decode_error = f'{proto.MSG_NAMES[msg.msg_type]}: {err}'
                continue
            self.message.emit(msg.msg_type, obj, msg.rx_time, msg.stamp_ns)
