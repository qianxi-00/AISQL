"""Read-only SQLAlchemy database engine wrapper with timeout, normalization, and PII masking."""

from __future__ import annotations

import datetime as dt
import decimal
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote_plus

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from app.config import Settings


@dataclass
class QueryExecutionResult:
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    duration_ms: int


def normalize_value(value: Any) -> Any:
    """Convert DB values (Decimal, datetime, bytes, etc.) into JSON-safe primitives."""
    if value is None:
        return None
    if isinstance(value, decimal.Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, dt.datetime):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, dt.date):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, dt.time):
        return value.strftime("%H:%M:%S")
    if isinstance(value, (bytes, bytearray)):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return value.hex()
    return value


def mask_name(name: str | None) -> str:
    """Mask personal real_name while retaining minimal disambiguation hint."""
    if not name:
        return "未知"
    s = str(name).strip()
    if len(s) <= 1:
        return "*"
    if len(s) == 2:
        return s[0] + "*"
    return s[0] + "*" * (len(s) - 2) + s[-1]


def mask_code(code: str | None, keep_head: int = 4, keep_tail: int = 4) -> str:
    """Mask long sensitive codes (ID numbers / phones) while preserving prefix/suffix."""
    if not code:
        return ""
    s = str(code).strip()
    if len(s) <= keep_head + keep_tail:
        return s
    return f"{s[:keep_head]}****{s[-keep_tail:]}"


class DatabaseClient:
    """Lazy, fault-tolerant read-only database client."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._engine: Engine | None = None

    def _build_url(self) -> str:
        dialect = self.settings.db_dialect.lower()
        user = quote_plus(self.settings.db_user)
        password = quote_plus(self.settings.db_password)
        host = self.settings.db_host
        port = self.settings.db_port
        db_name = quote_plus(self.settings.db_name)

        if dialect == "mysql":
            return f"mysql+pymysql://{user}:{password}@{host}:{port}/{db_name}?charset=utf8mb4"
        if dialect in ("postgresql", "kingbase"):
            return f"postgresql+psycopg://{user}:{password}@{host}:{port}/{db_name}"
        if dialect == "dm":
            return f"dm+dmPython://{user}:{password}@{host}:{port}/{db_name}"
        raise ValueError(f"Unsupported DB_DIALECT: {dialect}")

    def _get_engine(self) -> Engine | None:
        if not self.settings.db_configured:
            return None
        if self._engine is None:
            connect_args: dict[str, Any] = {}
            if self.settings.db_dialect == "mysql":
                timeout = int(self.settings.db_query_timeout_sec)
                connect_args = {
                    "connect_timeout": min(timeout, 10),
                    "read_timeout": timeout,
                    "write_timeout": timeout,
                }
            self._engine = create_engine(
                self._build_url(),
                pool_pre_ping=True,
                pool_size=5,
                max_overflow=5,
                pool_recycle=1800,
                connect_args=connect_args,
            )
        return self._engine

    def check_connection(self) -> tuple[bool, str]:
        """Non-throwing connectivity check."""
        if not self.settings.db_configured:
            return False, "数据库未配置（请在项目根目录 .env 填写 DB_HOST/DB_USER/DB_PASSWORD/DB_NAME）"
        try:
            engine = self._get_engine()
            if engine is None:
                return False, "数据库引擎未初始化"
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True, "ok"
        except Exception as exc:
            return False, str(exc)

    def execute_readonly(
        self,
        sql: str,
        params: dict[str, Any] | None = None,
        timeout_sec: int | None = None,
    ) -> QueryExecutionResult:
        """Execute a validated read-only SQL query and return normalized rows."""
        engine = self._get_engine()
        if engine is None:
            raise RuntimeError("数据库未配置，无法执行查询。请在项目根目录 .env 中配置只读数据库连接。")

        start = time.perf_counter()
        timeout = timeout_sec or self.settings.db_query_timeout_sec
        with engine.connect() as conn:
            if self.settings.db_dialect == "mysql":
                try:
                    conn.execute(text(f"SET SESSION max_execution_time = {int(timeout * 1000)}"))
                except Exception:
                    pass
            result = conn.execute(text(sql), params or {})
            columns = list(result.keys())
            raw_rows = result.fetchall()

        rows = [
            {col: normalize_value(row[idx]) for idx, col in enumerate(columns)}
            for row in raw_rows
        ]
        duration_ms = int((time.perf_counter() - start) * 1000)
        return QueryExecutionResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            duration_ms=duration_ms,
        )

    def dispose(self) -> None:
        if self._engine is not None:
            self._engine.dispose()
            self._engine = None
