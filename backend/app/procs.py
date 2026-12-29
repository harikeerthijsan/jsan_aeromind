"""Several server processes (uvicorn --workers / WEB_CONCURRENCY) share one database and one disk. Requests of one user
land on any of them, so nothing a later request needs may live in a module variable. This module covers the two things
that must not happen in every process at once: startup work (tables, seeds), and housekeeping of the shared disk."""
from __future__ import annotations

import hashlib, os, tempfile, time
from contextlib import contextmanager
from pathlib import Path
from sqlalchemy import text

_STARTUP_KEY = 7241150  # pg_advisory_lock id, any constant
_leader = None          # the open lock file while this process is the leader; the OS releases it if the process dies

def _lock_file(name):
    from .database import DB_URL
    return Path(tempfile.gettempdir()) / f'aeromind-{hashlib.sha256(DB_URL.encode()).hexdigest()[:16]}.{name}.lock'

def _try_lock(name):
    """The open, exclusively locked file, or None when another process holds it."""
    f = open(_lock_file(name), 'a+b')
    try:
        if os.name == 'nt':
            import msvcrt
            f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except OSError:
        f.close(); return None

@contextmanager
def one_at_a_time(engine):
    """Processes starting together (also those of an old and a new deployment) take turns."""
    if engine.dialect.name == 'postgresql':
        with engine.begin() as conn:  # released with the transaction, also if this process dies
            conn.execute(text('SELECT pg_advisory_xact_lock(:k)'), {'k': _STARTUP_KEY}); yield
        return
    while (f := _try_lock('startup')) is None: time.sleep(.1)
    try: yield
    finally: f.close()

def leader() -> bool:
    """True in one process per machine. When that process dies, the next one to ask takes over."""
    global _leader
    if _leader is None: _leader = _try_lock('leader')
    return _leader is not None
