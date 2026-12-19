"""Phase 3: FRED macro data -> state-month macro panel."""
import io
import time
import urllib.error
import urllib.request

import polars as pl

from creditmc.panel import RAW

FRED_DIR = RAW / "fred"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
STATES = ["AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL", "IN", "IA", "KS", "KY",
          "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH",
          "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY", "PR", "GU", "VI"]
NATIONAL = ["UNRATE", "USSTHPI", "MORTGAGE30US"]


def fetch(series_id: str) -> pl.DataFrame | None:
    """Download one FRED series to data/raw/fred (cached). Returns None if FRED has no such series."""
    FRED_DIR.mkdir(parents=True, exist_ok=True)
    path, missing = FRED_DIR / f"{series_id}.csv", FRED_DIR / f"{series_id}.missing"
    if missing.exists():  # FRED had no such series last time: don't ask again (reruns stay offline)
        return None
    if not path.exists():
        try:
            with urllib.request.urlopen(FRED_URL.format(series_id), timeout=30) as r:
                body = r.read()
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                missing.touch()
                return None
            raise
        path.write_bytes(body)
        time.sleep(0.2)  # be polite to FRED
    df = pl.read_csv(path, infer_schema=False)
    if df.width != 2:
        raise ValueError(f"{series_id}: unexpected FRED format, columns {df.columns}")
    df.columns = ["date", "value"]
    return df.with_columns(pl.col("date").str.to_date(), pl.col("value").cast(pl.Float64, strict=False)).drop_nulls()


def _monthly_hpi(q: pl.DataFrame) -> pl.DataFrame:
    """Quarterly index (dated first month of quarter) -> monthly by linear interpolation in logs."""
    months = pl.date_range(q["date"].min(), q["date"].max().replace(month=q["date"].max().month + 2), "1mo", eager=True)
    return (pl.DataFrame({"date": months}).join(q.with_columns(pl.col("value").log()), on="date", how="left", maintain_order="left")
            .with_columns(pl.col("value").interpolate().forward_fill().exp()))


def build_macro_panel() -> pl.DataFrame:
    """One row per (property_state, month): unemployment, its 12m change, HPI level and 12m change, mortgage rate.
    Territories without a FRED series use the national series (flagged in `macro_source`)."""
    ur_nat, hpi_nat = fetch("UNRATE"), _monthly_hpi(fetch("USSTHPI"))
    mort = fetch("MORTGAGE30US").group_by(pl.col("date").dt.truncate("1mo")).agg(mortgage30=pl.col("value").mean())
    frames = []
    for s in STATES:
        ur, hpi_q = fetch(f"{s}UR"), fetch(f"{s}STHPI")
        source = f"ur:{'state' if ur is not None else 'national'},hpi:{'state' if hpi_q is not None else 'national'}"
        ur = ur if ur is not None else ur_nat
        # BLS gaps (Oct 2025 shutdown; PR Mar-Apr 2020): fill linearly on a complete monthly grid.
        grid = pl.date_range(ur["date"].min(), ur["date"].max(), "1mo", eager=True).to_frame("date")
        ur = grid.join(ur, on="date", how="left", maintain_order="left").with_columns(pl.col("value").interpolate())
        hpi = _monthly_hpi(hpi_q) if hpi_q is not None else hpi_nat
        frames.append(ur.rename({"value": "ur"}).join(hpi.rename({"value": "hpi"}), on="date", how="inner")
                      .with_columns(property_state=pl.lit(s), macro_source=pl.lit(source)))
    m = pl.concat(frames).join(mort, on="date", how="left").sort("property_state", "date")
    return m.with_columns(
        ur_chg12=(pl.col("ur") - pl.col("ur").shift(12)).over("property_state"),
        hpi_chg12=(pl.col("hpi") / pl.col("hpi").shift(12) - 1).over("property_state"),
    ).rename({"date": "period"})
