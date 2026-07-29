"""
Example queries against the Phase 0 database.

This is the "done when" check from the brief: pull 23 months of daily bars
and query them. Run this after init_db.py and ingest_prices.py.

Usage (from the repo root, with the venv active):
    python backend/scripts/query_examples.py
"""
from __future__ import annotations

import pandas as pd

from invest_platform.infrastructure.db.session import get_connection


def main() -> None:
    conn = get_connection()

    print("=== Row counts per instrument ===")
    rows = conn.execute(
        """
        SELECT i.symbol, COUNT(*) AS n_bars, MIN(p.ts) AS first_bar, MAX(p.ts) AS last_bar
        FROM price_bars p
        JOIN instruments i ON i.id = p.instrument_id
        GROUP BY i.symbol
        ORDER BY i.symbol
        """
    ).fetchall()
    for row in rows:
        print(f"{row['symbol']:6s}  {row['n_bars']:4d} bars   {row['first_bar'][:10]} -> {row['last_bar'][:10]}")

    print("\n=== Last 5 daily bars for AAPL (via pandas) ===")
    df = pd.read_sql_query(
        """
        SELECT p.ts, p.open, p.high, p.low, p.close, p.volume
        FROM price_bars p
        JOIN instruments i ON i.id = p.instrument_id
        WHERE i.symbol = 'AAPL'
        ORDER BY p.ts DESC
        LIMIT 5
        """,
        conn,
    )
    print(df.to_string(index=False))

    conn.close()


if __name__ == "__main__":
    main()
