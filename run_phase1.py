"""Phase 1 entry point: schema -> typed parquet -> loan-month panel -> sanity checks."""
import sys
import time

sys.path.insert(0, "src")
import polars as pl  # noqa: E402

from creditmc import checks, panel  # noqa: E402

TRAIN = [2005, 2006, 2007, 2008]
HOLDOUT = [2012, 2013]

if __name__ == "__main__":
    pl.Config.set_tbl_rows(40)
    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_width_chars(160)
    t = time.time()
    vintages = TRAIN + HOLDOUT
    if panel.LAYOUT_XLSX.exists():
        panel.build_schema()
    for v in vintages:
        for kind in ("origination", "performance"):
            panel.load(kind, v)
        print(f"loaded {v} ({time.time() - t:.0f}s)")
    path = panel.build_panel(vintages)
    print(f"panel written to {path} ({time.time() - t:.0f}s)")
    print(checks.run(vintages, path))
    print(f"done in {time.time() - t:.0f}s")
