"""Pengirim UDP unicast untuk protokol data (protocol.py). Tanpa rclpy."""
import socket

from . import protocol as proto


class UdpSender:
    """Satu socket UDP ke laptop GCS; seq per msg_type, session acak per proses."""

    def __init__(self, host: str, port: int, max_datagram: int = 1200,
                 sndbuf_bytes: int = 1 << 20):
        infos = socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_DGRAM)
        if not infos:
            raise OSError(f'tidak bisa menyelesaikan alamat {host}')
        self.addr = infos[0][4]
        self.max_datagram = int(max_datagram)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, int(sndbuf_bytes))
        self.sock.setblocking(False)
        self.session = proto.new_session()
        self.seq = {}
        self.stats = {'messages': 0, 'datagrams': 0, 'bytes': 0, 'send_errors': 0,
                      'dropped_messages': 0}
        self.last_error = ''

    def send(self, msg_type: int, payload: bytes, stamp_ns: int) -> bool:
        """Kirim satu pesan (terfragmentasi bila perlu). False bila ada datagram gagal."""
        seq = self.seq.get(msg_type, 0)
        self.seq[msg_type] = (seq + 1) & 0xFFFFFFFF
        datagrams = proto.packetize(msg_type, self.session, seq, stamp_ns, payload,
                                    self.max_datagram)
        ok = True
        for dg in datagrams:
            try:
                self.sock.sendto(dg, self.addr)
                self.stats['datagrams'] += 1
                self.stats['bytes'] += len(dg)
            except OSError as err:   # jaringan putus, buffer penuh, host tak terjangkau
                self.stats['send_errors'] += 1
                self.last_error = str(err)
                ok = False
                break
        if ok:
            self.stats['messages'] += 1
        else:
            self.stats['dropped_messages'] += 1
        return ok

    def close(self):
        self.sock.close()
