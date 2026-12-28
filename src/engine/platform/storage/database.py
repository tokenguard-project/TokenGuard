import logging
import sys
import threading
from pathlib import Path

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine.url import make_url
from sqlalchemy.orm import sessionmaker

from src.engine.platform.foundation.config import settings
from src.engine.platform.storage.models import Base

database_write_lock = threading.RLock()
_logger = logging.getLogger(__name__)


def _schema_bootstrap_action(
    *,
    existing_tables: set[str],
    current_rev: str | None,
    head_rev: str | None,
) -> str:
    """Choose schema startup work without replaying migrations at head."""
    if not existing_tables:
        return "create"
    if current_rev is not None and head_rev is not None and current_rev == head_rev:
        return "noop"
    if current_rev is None:
        return "reconcile"
    future_tables = {
        "redundancy_decision_cache",
        "redundancy_intent_checklists",
        "redundancy_finding_contributions",
        "causal_chain_pattern_contributions",
    }
    if future_tables & existing_tables:
        return "reconcile"
    return "upgrade"


def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.execute("PRAGMA busy_timeout=5000")
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def _ensure_sqlite_parent_dir(database_url: str) -> None:
    """Create the parent directory for file-backed SQLite databases if missing."""
    try:
        url = make_url(database_url)
    except Exception:
        return
    if not url.drivername.startswith("sqlite"):
        return
    db_file = url.database
    if not db_file or db_file == ":memory:" or url.query.get("mode") == "memory":
        return
    if db_file.startswith("file:"):
        raw = db_file[5:]
        if not raw or raw.startswith(":memory:"):
            return
        db_file = raw
    Path(db_file).parent.mkdir(parents=True, exist_ok=True)


_ensure_sqlite_parent_dir(settings.database_url)

engine = create_engine(
    settings.database_url,
    connect_args={"check_same_thread": False} if settings.is_sqlite else {},
    echo=False,
)

if settings.is_sqlite:
    event.listen(engine, "connect", _enable_sqlite_foreign_keys)


def _ensure_schema() -> None:
    """Bring the database schema up to date.

    Strategy:
    1. Empty database → ``create_all`` from ORM models, then stamp Alembic to
       the latest head.  Fast path for brand-new databases.
    2. Existing database → check whether the schema is in a *mixed state*
       (tables already created by a previous ``create_all`` call, but
       Alembic revision is behind or missing).  In that case stamp to the
       second-last migration (e2) and then run ``upgrade head``, which
       executes only the idempotent reconciliation migration (e3).
    3. Otherwise (clean Alembic-managed database) → run ``upgrade head``
       normally.
    """
    if not settings.is_sqlite:
        _run_alembic_upgrade()
        return

    inspector = inspect(engine)
    existing_tables = inspector.get_table_names()

    current_rev = _alembic_current_rev() if existing_tables else None
    head_rev = _alembic_head_rev() if existing_tables else None
    action = _schema_bootstrap_action(
        existing_tables=set(existing_tables),
        current_rev=current_rev,
        head_rev=head_rev,
    )

    if action == "create":
        # Phase 1 — brand-new empty database.
        _logger.info("Empty database — creating schema from ORM models.")
        Base.metadata.create_all(bind=engine)
        _stamp_alembic_head()
        return

    # Phase 2 — existing database.
    if action == "noop":
        _logger.info("Database is already at Alembic head %s.", current_rev)
        return

    if action == "reconcile" and current_rev is None:
        # No alembic_version table at all.  The database was created by
        # an older code path (pre-Alembic or pure create_all).
        _logger.info(
            "Database has %d table(s) but no Alembic revision — "
            "stamping to e2 then reconciling.",
            len(existing_tables),
        )
        _stamp_alembic("e2f3a4b5c6d7")
        _run_alembic_upgrade()
        return

    # If tables from future migrations already exist (create_all leak),
    # stamp past the conflicting migrations and let the reconciliation
    # migration (e3) fill in whatever is missing.
    if action == "reconcile":
        _logger.info(
            "Mixed-state database detected (future tables exist, "
            "current revision=%s) — stamping to e2 then reconciling.",
            current_rev,
        )
        _stamp_alembic("e2f3a4b5c6d7")
        _run_alembic_upgrade()
        return

    # Phase 3 — clean Alembic-managed database.
    _logger.info(
        "Existing database at revision %s — running Alembic upgrade.",
        current_rev,
    )
    _run_alembic_upgrade()


def _alembic_current_rev() -> str | None:
    """Return the current Alembic revision, or None if no version table."""
    try:
        with engine.connect() as conn:
            row = conn.execute(
                text("SELECT version_num FROM alembic_version")
            ).scalar()
            return str(row) if row else None
    except Exception:
        return None


def _alembic_head_rev() -> str | None:
    """Return the head revision ID from the migration scripts."""
    try:
        from alembic.config import Config as AlembicConfig
        from alembic.script import ScriptDirectory
    except ImportError:
        return None

    ini_path = _alembic_ini_path()
    if ini_path is None:
        return None

    alembic_cfg = AlembicConfig(str(ini_path))
    alembic_cfg.set_main_option("sqlalchemy.url", settings.database_url)
    script = ScriptDirectory.from_config(alembic_cfg)
    head = script.get_current_head()
    return str(head) if head else None


def _alembic_ini_path():
    candidates = [
        Path(__file__).resolve().parents[4] / "src" / "app" / "backend" / "alembic.ini",
    ]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.extend(
            [
                Path(meipass) / "alembic.ini",
                Path(meipass) / "src" / "app" / "backend" / "alembic.ini",
            ]
        )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _run_alembic_upgrade() -> None:
    """Run ``alembic upgrade head`` against the configured database."""
    try:
        from alembic import command
        from alembic.config import Config as AlembicConfig
    except ImportError:
        _logger.warning("Alembic not available — skipping migration.")
        return

    ini_path = _alembic_ini_path()
    if ini_path is None:
        _logger.warning("Alembic config not found — skipping migration.")
        return

    alembic_cfg = AlembicConfig(str(ini_path))
    alembic_cfg.set_main_option("sqlalchemy.url", settings.database_url)
    command.upgrade(alembic_cfg, "head")


def _stamp_alembic_head() -> None:
    """Stamp a freshly-created database to the current Alembic head."""
    _stamp_alembic("head")


def _stamp_alembic(revision: str) -> None:
    """Stamp the database to *revision* without running migrations."""
    try:
        from alembic import command
        from alembic.config import Config as AlembicConfig
    except ImportError:
        return

    ini_path = _alembic_ini_path()
    if ini_path is None:
        return

    alembic_cfg = AlembicConfig(str(ini_path))
    alembic_cfg.set_main_option("sqlalchemy.url", settings.database_url)
    command.stamp(alembic_cfg, revision)


_ensure_schema()

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
