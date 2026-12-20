"""Check that the Vision request loop can actually answer, even during cold startup."""
import json
import socket
import struct
import sys
import time


def wait_ready(port, timeout):
    deadline = time.monotonic() + timeout
    payload = b'{"op":"ready"}'
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1) as conn:
                conn.settimeout(max(0.01, deadline - time.monotonic()))
                conn.sendall(struct.pack("<I", len(payload)) + payload)
                with conn.makefile("rb") as stream:
                    size, = struct.unpack("<I", stream.read(4))
                    if not 0 < size < 4096:
                        raise ValueError("Invalid probe response length")
                    reply = json.loads(stream.read(size))
                    if stream.read(8) != bytes(8) or reply.get("ok") is not True:
                        raise ValueError("Invalid probe response")
                    return reply["warmed"]
        except ConnectionRefusedError:
            time.sleep(0.1)
    raise TimeoutError("Vision did not answer the readiness probe")


if __name__ == "__main__":
    warmed = wait_ready(int(sys.argv[1]), float(sys.argv[2]))
    print("warm" if warmed else "cold fallback")
