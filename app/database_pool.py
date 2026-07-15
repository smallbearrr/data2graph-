"""
Database Connection Pool Implementation

Provides efficient connection pooling for SQLite database operations
to replace the current pattern of creating new connections for each operation.
"""

import logging
import queue
import sqlite3
import threading
from dataclasses import dataclass
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PooledConnection:
    connection: sqlite3.Connection
    is_overflow: bool


class SQLiteConnectionPool:
    """
    Thread-safe SQLite connection pool.

    SQLite has some limitations with concurrent access, but connection pooling
    still helps by:
    1. Reducing connection creation/teardown overhead
    2. Managing connection lifecycle properly
    3. Providing consistent connection configuration
    """

    def __init__(
        self,
        db_path: str,
        pool_size: int = 5,
        max_overflow: int = 3,
        timeout: float = 30.0,
    ):
        self.db_path = db_path
        self.pool_size = pool_size
        self.max_overflow = max_overflow
        self.timeout = timeout

        self._pool = queue.Queue(maxsize=pool_size)
        self._overflow_count = 0
        self._lock = threading.Lock()

        self._initialize_pool()

        logger.info("SQLite connection pool initialized: %s connections for %s", pool_size, db_path)

    def _initialize_pool(self) -> None:
        """Initialize the connection pool with base connections."""
        for _ in range(self.pool_size):
            self._pool.put(self._create_connection())

    def _create_connection(self) -> sqlite3.Connection:
        """Create a properly configured SQLite connection."""
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(
            self.db_path,
            check_same_thread=False,
            timeout=self.timeout,
            isolation_level=None,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA cache_size=10000")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute("PRAGMA mmap_size=268435456")
        conn.execute("PRAGMA page_size=4096")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def get_connection(self) -> PooledConnection:
        """
        Get a connection from the pool.

        Returns:
            Wrapper containing the leased SQLite connection and its origin.

        Raises:
            TimeoutError: If no connection available within timeout.
        """
        try:
            return PooledConnection(connection=self._pool.get_nowait(), is_overflow=False)
        except queue.Empty:
            with self._lock:
                if self._overflow_count < self.max_overflow:
                    self._overflow_count += 1
                    logger.debug(
                        "Creating overflow connection (%s/%s)",
                        self._overflow_count,
                        self.max_overflow,
                    )
                    return PooledConnection(connection=self._create_connection(), is_overflow=True)

            try:
                conn = self._pool.get(timeout=self.timeout)
                logger.debug("Retrieved connection from pool after waiting")
                return PooledConnection(connection=conn, is_overflow=False)
            except queue.Empty as exc:
                raise TimeoutError(f"Could not get connection within {self.timeout} seconds") from exc

    def return_connection(self, conn: sqlite3.Connection, is_overflow: bool = False) -> None:
        """Return a connection to the pool or close an overflow connection."""
        if is_overflow:
            with self._lock:
                self._overflow_count = max(0, self._overflow_count - 1)
            conn.close()
            logger.debug("Closed overflow connection")
            return

        try:
            self._pool.put_nowait(conn)
        except queue.Full:
            conn.close()
            logger.debug("Pool full, closed connection")

    @contextmanager
    def connection(self):
        """Context manager for getting and returning connections."""
        conn: Optional[sqlite3.Connection] = None
        leased: Optional[PooledConnection] = None

        try:
            leased = self.get_connection()
            conn = leased.connection
            yield conn
        except Exception as e:
            logger.error("Database operation failed: %s", e)
            if conn:
                try:
                    conn.rollback()
                except Exception as exc:
                    logger.debug("connection: suppressed error: %s", exc)
            raise
        finally:
            if conn:
                self.return_connection(conn, leased.is_overflow if leased else False)

    def close_pool(self) -> None:
        """Close all connections in the pool."""
        logger.info("Closing connection pool...")
        while not self._pool.empty():
            try:
                self._pool.get_nowait().close()
            except queue.Empty:
                break
        logger.info("Connection pool closed")

    def get_stats(self) -> dict:
        """Get pool statistics."""
        return {
            "pool_size": self.pool_size,
            "available_connections": self._pool.qsize(),
            "overflow_connections": self._overflow_count,
            "max_overflow": self.max_overflow,
        }


_connection_pool: Optional[SQLiteConnectionPool] = None
_pool_lock = threading.Lock()


def initialize_connection_pool(
    db_path: str = "tasks.db",
    pool_size: int = 5,
    max_overflow: int = 3,
    timeout: float = 30.0,
) -> SQLiteConnectionPool:
    """Initialize the global connection pool."""
    global _connection_pool

    with _pool_lock:
        if _connection_pool is not None:
            logger.warning("Connection pool already initialized, closing existing pool")
            _connection_pool.close_pool()

        _connection_pool = SQLiteConnectionPool(
            db_path=db_path,
            pool_size=pool_size,
            max_overflow=max_overflow,
            timeout=timeout,
        )
        return _connection_pool


def get_connection_pool() -> SQLiteConnectionPool:
    """Get the global connection pool instance."""
    global _connection_pool

    if _connection_pool is None:
        with _pool_lock:
            if _connection_pool is None:
                logger.info("Auto-initializing connection pool with default settings")
                _connection_pool = SQLiteConnectionPool("tasks.db")

    return _connection_pool


@contextmanager
def get_db():
    """
    Get database connection using connection pool.

    This replaces the old get_db() function to use connection pooling.
    Maintains the same interface for backward compatibility.
    """
    pool = get_connection_pool()
    with pool.connection() as conn:
        yield conn


def close_connection_pool() -> None:
    """Close the global connection pool."""
    global _connection_pool

    with _pool_lock:
        if _connection_pool:
            _connection_pool.close_pool()
            _connection_pool = None


def get_pool_stats() -> dict:
    """Get connection pool statistics."""
    pool = get_connection_pool()
    return pool.get_stats()
