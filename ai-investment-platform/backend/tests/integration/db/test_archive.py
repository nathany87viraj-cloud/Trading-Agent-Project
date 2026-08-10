"""
Tests for the point-in-time archive export/import.

These guard the only data in the system that cannot be re-fetched. A price bar
lost is a re-run of ingest_prices.py; a fundamentals observation lost is gone,
and every score computed against that date afterwards is measuring something
that no longer exists. So the properties worth asserting are round-trip
fidelity, idempotence, and portability across databases -- the archive is
restored into a freshly-built database on every workflow run, so an archive
that only loads into the database that wrote it would be useless.

Built against real SQLite files rather than mocks: the export and import are
almost entirely SQL and file I/O, and a mocked version would assert that the
mocks agree with each other.
"""
import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[3]
SCHEMA = BACKEND / "src" / "invest_platform" / "infrastructure" / "db" / "schema.sql"
SCRIPTS = BACKEND / "scripts"


def _load_script(name: str):
    """
    Import a file from backend/scripts/, which is not an installed package.

    Loaded by path rather than by putting the directory on `sys.path`: the
    scripts have short, generic names, and adding them to the global import
    path for the whole test session invites a collision with something else
    called `export_archive`.
    """
    spec = importlib.util.spec_from_file_location(f"_scripts_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fresh_db(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA.read_text())
    return conn


def _seed(conn: sqlite3.Connection, *, retrieved_at: str, news_id: str) -> None:
    conn.execute(
        "INSERT OR IGNORE INTO instruments (id, symbol, exchange, sector) "
        "VALUES ('inst-local-1', 'AAPL', 'NMS', 'Technology')"
    )
    conn.execute(
        "INSERT OR IGNORE INTO fundamentals "
        "(instrument_id, metric, value, unit, period_end, reported_at, retrieved_at, source) "
        "VALUES ('inst-local-1', 'trailing_pe', 40.94, 'x', NULL, NULL, ?, 'yfinance')",
        (retrieved_at,),
    )
    conn.execute(
        "INSERT OR IGNORE INTO news_items "
        "(id, instrument_id, published_at, title, publisher, url, summary, "
        " content_type, retrieved_at, source) "
        "VALUES (?, 'inst-local-1', '2026-08-01T12:00:00+00:00', 'A headline', "
        "        'Reuters', 'https://example.test/1', NULL, 'STORY', ?, 'yfinance')",
        (news_id, retrieved_at),
    )
    conn.commit()


@pytest.fixture
def archive_env(tmp_path, monkeypatch):
    """
    Point the scripts at a throwaway data directory.

    `settings` resolves DATA_DIR at import time, so the module attributes are
    patched directly rather than the environment variable — setting the env var
    after import would have no effect, which is the kind of test that passes
    while testing nothing.
    """
    import invest_platform.config.settings as settings
    from invest_platform.infrastructure.db import session

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    db_path = data_dir / "platform.db"

    monkeypatch.setattr(settings, "DATA_DIR", data_dir)
    monkeypatch.setattr(settings, "DB_PATH", db_path)
    monkeypatch.setattr(session, "DB_PATH", db_path)
    monkeypatch.setattr(settings, "database_is_readonly", lambda: False)
    monkeypatch.setattr(session, "database_is_readonly", lambda: False)

    export_archive = _load_script("export_archive")
    import_archive = _load_script("import_archive")

    for mod in (export_archive, import_archive):
        monkeypatch.setattr(mod, "ARCHIVE_DIR", data_dir / "archive")
        monkeypatch.setattr(mod, "FUNDAMENTALS_PATH", data_dir / "archive" / "fundamentals.jsonl")
        monkeypatch.setattr(mod, "NEWS_PATH", data_dir / "archive" / "news.jsonl")

    return {"db_path": db_path, "archive": data_dir / "archive",
            "export": export_archive, "import": import_archive}


def _rows(conn):
    f = sorted(tuple(r) for r in conn.execute(
        "SELECT i.symbol, f.metric, f.value, f.unit, f.retrieved_at "
        "FROM fundamentals f JOIN instruments i ON i.id = f.instrument_id"))
    n = sorted(tuple(r) for r in conn.execute(
        "SELECT n.id, i.symbol, n.title, n.published_at "
        "FROM news_items n JOIN instruments i ON i.id = n.instrument_id"))
    return f, n


class TestRoundTrip:
    def test_export_then_import_preserves_rows(self, archive_env):
        conn = _fresh_db(archive_env["db_path"])
        _seed(conn, retrieved_at="2026-08-01T00:00:00+00:00", news_id="story-1")
        before = _rows(conn)

        archive_env["export"].export(conn)
        conn.execute("DELETE FROM fundamentals")
        conn.execute("DELETE FROM news_items")
        conn.commit()

        archive_env["import"].import_archive(conn)
        assert _rows(conn) == before
        conn.close()

    def test_restores_into_a_database_with_different_instrument_ids(self, archive_env, tmp_path):
        """
        The property that makes the archive portable. The workflow rebuilds a
        database from the snapshot on every run, so instrument ids differ from
        whatever wrote the archive — keying on them would make the file
        loadable only by its author.
        """
        conn = _fresh_db(archive_env["db_path"])
        _seed(conn, retrieved_at="2026-08-01T00:00:00+00:00", news_id="story-1")
        archive_env["export"].export(conn)
        conn.close()

        # A second database for the same symbol, with a different local id.
        other_path = tmp_path / "other.db"
        other = _fresh_db(other_path)
        other.execute(
            "INSERT INTO instruments (id, symbol, exchange, sector) "
            "VALUES ('inst-COMPLETELY-different', 'AAPL', 'NMS', 'Technology')"
        )
        other.commit()

        stats = archive_env["import"].import_archive(other)
        assert stats["fundamentals"] == 1
        assert stats["news"] == 1
        row = other.execute(
            "SELECT instrument_id, metric FROM fundamentals"
        ).fetchone()
        assert row["instrument_id"] == "inst-COMPLETELY-different"
        assert row["metric"] == "trailing_pe"
        other.close()


class TestIdempotence:
    def test_exporting_twice_appends_nothing(self, archive_env):
        conn = _fresh_db(archive_env["db_path"])
        _seed(conn, retrieved_at="2026-08-01T00:00:00+00:00", news_id="story-1")

        first = archive_env["export"].export(conn)
        second = archive_env["export"].export(conn)

        assert first["fundamentals_added"] == 1
        assert second["fundamentals_added"] == 0
        assert second["news_added"] == 0
        # The file itself must not have grown — this is the check that catches
        # a dedup keyed on something that is not actually stable.
        lines = archive_env["archive"].joinpath("fundamentals.jsonl").read_text().splitlines()
        assert len(lines) == 1
        conn.close()

    def test_importing_twice_inserts_nothing_new(self, archive_env):
        conn = _fresh_db(archive_env["db_path"])
        _seed(conn, retrieved_at="2026-08-01T00:00:00+00:00", news_id="story-1")
        archive_env["export"].export(conn)

        conn.execute("DELETE FROM fundamentals")
        conn.execute("DELETE FROM news_items")
        conn.commit()

        first = archive_env["import"].import_archive(conn)
        second = archive_env["import"].import_archive(conn)
        assert first["fundamentals"] == 1
        assert second["fundamentals"] == 0
        assert second["news"] == 0
        conn.close()


class TestAccumulation:
    def test_a_second_day_appends_rather_than_replacing(self, archive_env):
        """
        The whole point of the archive: the same metric observed on two days is
        two rows, not one. If a later observation overwrote an earlier one the
        record would only ever show the present, and every past score would be
        computed against data that has since changed.
        """
        conn = _fresh_db(archive_env["db_path"])
        _seed(conn, retrieved_at="2026-08-01T00:00:00+00:00", news_id="story-1")
        archive_env["export"].export(conn)

        _seed(conn, retrieved_at="2026-08-02T00:00:00+00:00", news_id="story-2")
        stats = archive_env["export"].export(conn)

        assert stats["fundamentals_added"] == 1
        assert stats["fundamentals_total"] == 2
        stamps = {
            json.loads(line)["retrieved_at"]
            for line in archive_env["archive"].joinpath("fundamentals.jsonl")
            .read_text().splitlines()
        }
        assert stamps == {"2026-08-01T00:00:00+00:00", "2026-08-02T00:00:00+00:00"}
        conn.close()


class TestCorruption:
    def test_a_bad_line_stops_the_export(self, archive_env):
        """
        Silently skipping an unparseable line would drop it from the dedup set
        and re-append rows already in the file — doubling the record of what
        was known when, which is the one thing this file exists to prevent.
        """
        archive_env["archive"].mkdir(parents=True, exist_ok=True)
        archive_env["archive"].joinpath("fundamentals.jsonl").write_text("{not json\n")

        conn = _fresh_db(archive_env["db_path"])
        _seed(conn, retrieved_at="2026-08-01T00:00:00+00:00", news_id="story-1")
        with pytest.raises(SystemExit):
            archive_env["export"].export(conn)
        conn.close()
