import contextlib
import msvcrt
from pathlib import Path
import time

from common import ROOT


@contextlib.contextmanager
def gpu_slot():
    path = ROOT / "local" / "pilot_gpu.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        lock.seek(0)
        if not lock.read(1):
            lock.write(b"0")
            lock.flush()
        deadline = time.monotonic() + 4 * 60 * 60
        while True:
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Pilot GPU slot did not become available")
                time.sleep(5)
            else:
                break
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
