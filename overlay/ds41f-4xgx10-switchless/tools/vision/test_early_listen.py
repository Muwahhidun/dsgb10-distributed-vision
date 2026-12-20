"""Early-listen startup, without a GPU or a live serving process."""
import json
import socket
import struct
import threading
import unittest
from unittest.mock import patch

from test_encoder_limits import load_encoder
from probe_ready import wait_ready


class TestEarlyListen(unittest.TestCase):
    def exercise(self, succeeds):
        enc = load_encoder(max_rows=40000, cache_mb=1)
        entered = threading.Event()
        resume = threading.Event()

        def paused_warmup():
            entered.set()
            resume.wait(4)
            return succeeds

        with enc.S(("127.0.0.1", 0), enc.H) as server, patch.object(enc, "warm", paused_warmup):
            t = threading.Thread(target=enc.serve, args=(server,), daemon=True)
            t.start()
            try:
                self.assertTrue(entered.wait(2))
                port = server.server_address[1]
                with socket.create_connection(server.server_address, 3) as client:
                    req = json.dumps({"images": [{"data": "MzA="}]}).encode()
                    client.sendall(struct.pack("<I", len(req)) + req)
                    with self.assertRaises(TimeoutError):
                        wait_ready(port, 0.1)
                    self.assertFalse(enc.calls)
                    resume.set()
                    self.assertEqual(wait_ready(port, 3), succeeds)
                    n, = struct.unpack("<I", enc.recv_exact(client, 4))
                    hdr = json.loads(enc.recv_exact(client, n))
                    self.assertTrue(hdr["ok"], hdr)
                    self.assertEqual(hdr["images"][0]["rows"], 30)
                    enc.recv_exact(client, struct.unpack("<Q", enc.recv_exact(client, 8))[0])
            finally:
                resume.set()
                if t.is_alive():
                    server.shutdown()
                t.join(3)

    def test_is_not_ready_until_warm(self):
        self.exercise(True)

    def test_falls_back_to_real_request(self):
        self.exercise(False)
