# SPDX-License-Identifier: AGPL-3.0-or-later
"""Process-scoped advisory lock released automatically on process exit."""
from contextlib import contextmanager
from pathlib import Path
import os
import errno
import time
import threading

_thread_locks = [threading.Lock() for _ in range(128)]

@contextmanager
def file_lock(path: Path):
    lock_path = path.with_name('.' + path.name + '.lock')
    local = _thread_locks[hash(os.path.normcase(str(lock_path.resolve()))) % len(_thread_locks)]
    with local:
        with lock_path.open('a+b') as f:
            if os.name == 'nt':
                import msvcrt
                f.seek(0)
                if not f.read(1):
                    f.write(b'0')
                    f.flush()
                f.seek(0)
                while True:
                    try:
                        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError as exc:
                        if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                            raise
                        time.sleep(0.05)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if os.name == 'nt':
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
