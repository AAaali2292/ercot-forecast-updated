"""Holiday-flag test: does the hybrid forecast holidays better if it knows about them?

SIMULATED - this never touches the live record or the production model.

Candidates (same rows, same hours, same model; only the two calendar flags differ)
  v1    production hybrid: wknd_t / wknd_d = Saturday or Sunday
  v1h   wknd_t / wknd_d = Saturday, Sunday OR a market holiday (src.holidays)

Replayed day by day from 1 Jan 2025 to yesterday with the live information set
(DAM up to T-1, the weather forecast for T as it stood ~24h earlier).

Decision rule (written before the results are seen)
  Adopt v1h if (a) its daily-average MAE on holiday days is lower than v1's, and
  (b) its daily-average MAE over all test days is no worse than v1's by more than 1%.
  Otherwise keep v1.
"""
from __future__ import annotations

import datetime as dt
import json

import pandas as pd

from . import history, sources
from .config import CFG, CT, ROOT
from .experiment import _metrics, load_dam, load_weather
from .holidays import is_holiday, is_off_day
from .hybrid import HybridModel, build_rows, weather_by_hour

OUT = ROOT / "backtest" / "holiday_test"
FIRST_TEST = dt.date(2025, 1, 1)


def with_holiday_flags(rows: pd.DataFrame) -> pd.DataFrame:
    r = rows.copy()
    r["wknd_t"] = [float(is_off_day(d)) for d in r["op_date"]]
    r["wknd_d"] = [float(is_off_day(d - dt.timedelta(days=1))) for d in r["op_date"]]
    return r


def with_weekend_flags(rows: pd.DataFrame) -> pd.DataFrame:
    r = rows.copy()
    r["wknd_t"] = [float(d.weekday() >= 5) for d in r["op_date"]]
    r["wknd_d"] = [float((d - dt.timedelta(days=1)).weekday() >= 5) for d in r["op_date"]]
    return r


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(CT)
    meta = {"generated_at_ct": now.isoformat(timespec="seconds"),
            "label": "SIMULATED - holiday-flag test, not part of the live record",
            "method": __doc__.strip()}
    dam = load_dam()
    full = history.complete_days(dam)
    test_days = sorted(d for d in full if FIRST_TEST <= d < now.date())
    wstart = FIRST_TEST - dt.timedelta(days=CFG.hybrid_train_days + 15)
    wx = load_weather(wstart, test_days[-1] if test_days else now.date())
    if not test_days or not len(wx):
        meta.update(status="unavailable", reason="no DAM or weather history")
        (OUT / "summary.json").write_text(json.dumps(meta, indent=2, default=str))
        return meta
    wxh = weather_by_hour(wx)
    days = sorted(d for d in dam["op_date"].unique() if d >= wstart)
    base = build_rows(days, dam, wxh)
    rows = {"v1": with_weekend_flags(base), "v1h": with_holiday_flags(base)}

    out = []
    for t in test_days:
        r = {k: v[v["op_date"] == t] for k, v in rows.items()}
        if r["v1"]["he"].nunique() < 23:
            continue
        as_of = t - dt.timedelta(days=1)
        try:
            preds = {k: HybridModel(CFG).fit(rows[k], as_of).predict(r[k]) for k in rows}
        except ValueError:
            continue
        o = r["v1"][["op_date", "he", "y", "lag1"]].rename(
            columns={"y": "actual", "lag1": "persistence"})
        for k, v in preds.items():
            o[k] = v
        o["holiday"] = is_holiday(t)
        o["after_holiday"] = is_holiday(t - dt.timedelta(days=1))
        out.append(o)

    h = pd.concat(out, ignore_index=True)
    h.round(2).to_csv(OUT / "hourly.csv", index=False)
    models = ["v1", "v1h"]
    res = {"all_days": _metrics(h, models),
           "holiday_days": _metrics(h[h["holiday"]], models),
           "day_after_holiday": _metrics(h[h["after_holiday"]], models),
           "other_days": _metrics(h[~h["holiday"] & ~h["after_holiday"]], models)}
    daily = h.groupby("op_date")[["actual", "v1", "v1h"]].mean()
    hol = sorted(set(h.loc[h["holiday"], "op_date"]))
    res["each_holiday"] = [{"date": str(d), "actual": round(daily.loc[d, "actual"], 2),
                            "v1": round(daily.loc[d, "v1"], 2),
                            "v1h": round(daily.loc[d, "v1h"], 2)} for d in hol]

    a, hd = res["all_days"], res["holiday_days"]
    adopt = (hd["v1h"]["mae_atc"] < hd["v1"]["mae_atc"]
             and a["v1h"]["mae_atc"] <= 1.01 * a["v1"]["mae_atc"])
    meta.update(status="ok", results=res, decision={
        "chosen": "v1h" if adopt else "v1",
        "rule": "v1h if holiday-day ATC MAE is lower and all-day ATC MAE within 1% of v1"})
    meta["data"] = {"test_days": int(h["op_date"].nunique()), "holiday_days": len(hol)}
    meta["feeds"] = sources.FEED
    (OUT / "summary.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps(meta["decision"], indent=2))
    return meta


if __name__ == "__main__":
    run()
