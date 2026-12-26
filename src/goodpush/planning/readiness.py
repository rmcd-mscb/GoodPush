"""Today's readiness (green / amber / red) from Garmin wellness, training load, your markers and
how you say you feel."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from ..models.load_trend import LoadTrend
from .workouts import LABELS

EASY_DAYS = {"red": 2, "amber": 1}   # days kept easy from today (readiness["easy_days"])
STREAK = 4                  # non-green mornings of the last 7 (this one too) that keep tomorrow easy as well
LATE_BED_H = 0.75           # bedtime this much later than your usual, two nights running: a sign
BED_BASE_DAYS = 42
OVERRIDES = {"off": ("amber", "you said you feel off today"),
             "sick": ("red", "you said you're sick / coming down with something")}


class LoadResponse:
    """What the training of the days before does to a morning marker, learned from the rider's own mornings, so it
    can be taken out before the marker is judged: a raised resting HR or a low HRV the morning after a big day is
    the expected response to load (the point of a loading block), the same reading after an easy day is news
    (illness, stress, not recovering).
    The response over the days after a ride: each of the last LAGS days' training stress above its usual level (the
    mean of the USUAL_DAYS before), fitted together (ridge on standardised lags: neighbouring days overlap). On one
    rider's history (2026-12-15, checks.lag_sweep) HRV and body battery fell the morning after a big day and sat above
    usual 2-6 days later, resting HR the mirror; the seven days explained 2-5 x the out-of-sample share of yesterday
    alone (HRV R² 0.03 -> 0.16). Only load above usual: a fit of signed load read days off the bike (a break, an
    illness) as the reason HRV was low (a 5-day break excused 0.7 SD), and catching that is what readiness is for.
    Taken out against an average day of the mornings it was learned from, faded out as the days before carry less
    load above usual than a typical loaded morning (see `explained`), per marker only when the fit predicts out of
    sample (MIN_R2 on FOLDS blocked folds); else nothing is."""
    LAGS = 7                    # days back, each its own weight
    USUAL_DAYS = 42             # a day's usual load: the mean of the mornings before
    DAYS = 730                  # mornings the response is learned from
    MIN_DAYS = 90               # ... at least this many with the marker, else nothing is taken out
    MIN_R2 = 0.02               # ... and an out-of-sample R² this high: a clear response only
    FOLDS = 5
    RIDGE = 10.0

    def __init__(self, d: pd.DataFrame):
        self.X = self.lags_of(d)

    @classmethod
    def lags_of(cls, d: pd.DataFrame) -> pd.DataFrame:
        """each morning: the training stress k = 1..LAGS days before above this morning's usual level, in 100 TSS"""
        tss = d["tss"].fillna(0.0) if "tss" in d else pd.Series(0.0, d.index)
        usual = tss.rolling(cls.USUAL_DAYS, min_periods=cls.USUAL_DAYS // 3).mean().shift(1)
        return pd.DataFrame({k: (tss.shift(k) - usual).clip(lower=0) / 100 for k in range(1, cls.LAGS + 1)})

    @classmethod
    def strain_at(cls, d: pd.DataFrame, tau: float) -> pd.Series:
        """each morning's training stress of the days before (not the day itself), a day's weight falling to 1 / e
        `tau` days later, less its mean over the USUAL_DAYS mornings before (the lag sweep's)"""
        tss = d["tss"].fillna(0.0).to_numpy(float) if "tss" in d else np.zeros(len(d))
        strain = pd.Series(lfilter([0.0, 1.0], [1.0, -np.exp(-1.0 / tau)], tss), index=d.index)
        return strain - strain.rolling(cls.USUAL_DAYS, min_periods=cls.USUAL_DAYS // 3).mean().shift(1)

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        """ridge on standardised columns: (column means, column SDs, intercept, weights per SD)"""
        mu, sd = X.mean(axis=0), X.std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        Z = (X - mu) / sd
        b = np.linalg.solve(Z.T @ Z + cls.RIDGE * np.eye(X.shape[1]), Z.T @ (y - y.mean()))
        return mu, sd, float(y.mean()), b

    @staticmethod
    def predict(model: tuple, X: np.ndarray) -> np.ndarray:
        mu, sd, a, b = model
        return a + ((X - mu) / sd) @ b

    @classmethod
    def folds(cls, n: int, k: int | None = None, purge: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
        """(train, test) masks over n rows in time order: k contiguous test blocks, `purge` rows dropped either side"""
        edges = np.linspace(0, n, (k or cls.FOLDS) + 1).astype(int)
        i = np.arange(n)
        return [(~((i >= a - purge) & (i < b + purge)), (i >= a) & (i < b))
                for a, b in zip(edges[:-1], edges[1:]) if b > a]

    @classmethod
    def r2_oos(cls, X: np.ndarray, y: np.ndarray, k: int | None = None, purge: int = 0) -> float:
        """out-of-sample R² over blocked folds"""
        pred = np.full(len(y), np.nan)
        for train, test in cls.folds(len(y), k, purge):
            if train.sum() > X.shape[1] + 2:
                pred[test] = cls.predict(cls.fit(X[train], y[train]), X[test])
        ok = np.isfinite(pred)
        sst = np.sum((y[ok] - y[ok].mean()) ** 2)
        return float(1 - np.sum((y[ok] - pred[ok]) ** 2) / sst) if ok.any() and sst > 0 else float("nan")

    def response(self, marker: pd.Series) -> tuple | None:
        """the fit on the mornings before the marker's latest one (LoadResponse.fit) and those mornings' typical
        load above usual (median of the loaded ones, summed over the LAGS days), or None without a clear response"""
        m = marker.dropna().iloc[:-1].iloc[-self.DAYS:]
        X = self.X.reindex(m.index)
        ok = X.notna().all(axis=1).to_numpy()
        X, y = X.to_numpy(float)[ok], m.to_numpy(float)[ok]
        if len(y) < self.MIN_DAYS or y.std() == 0 or not (self.r2_oos(X, y, purge=self.LAGS) >= self.MIN_R2):
            return None
        load = X.sum(axis=1)
        return (*self.fit(X, y), float(np.median(load[load > 0])) if (load > 0).any() else 1.0)

    def explained(self, marker: pd.Series) -> pd.Series:
        """the part of each morning's marker the training before it explains, against an average day, scaled by the
        load above usual of the LAGS days before against a typical loaded morning's (at most 1): none after a week off
        the bike. 2026-12-15, one rider: mornings without recent load sat lower (HRV -0.67 SD: breaks, illness, and
        plasma volume after training lifts HRV for days), so against an average day a week off would have excused a
        low HRV (0.3 SD that morning); against a rested morning instead, a normal HRV in the days after training read
        low (HRV under -1 SD on 27 % of mornings, 19 % raw). Faded: 18 %, a week off excuses ~0. 0 without a clear
        response or before there is load to read."""
        model = self.response(marker)
        if model is None:
            return pd.Series(0.0, marker.index)
        mu, sd, _, b, typical = model
        X = self.X.reindex(marker.index).to_numpy(float)
        share = np.clip(np.nansum(X, axis=1) / typical, 0.0, 1.0)
        return pd.Series(share * (((X - mu) / sd) @ b), marker.index).fillna(0.0)


class RecoveryTrend:
    """Are you recovering? Judged on the trend, not on one morning: the mean over the last DAYS mornings of each
    marker with the training before taken out (LoadResponse). A loading block is meant to load you, and a marker
    off after a hard day comes back after an easy one; one that stays off through the easy days - a week's mean
    OFF from your usual and this morning still STILL off - is not coming back (HRV-guided training judges a 7-day
    mean for the same reason: single mornings are mostly noise and the day before). On one rider's 3 years this
    came up about once a month, 2-3 mornings at a time (2026-11-10)."""
    DAYS = 7
    MIN_MORNINGS = 4            # of the last DAYS with the marker
    OFF, STILL = 1.0, 0.5       # in SDs of your usual (the markers are z-scores)
    MARKERS = (("hrv_z", -1.0, "HRV", "below"), ("rhr_z", 1.0, "resting HR", "above"))   # column, the strained sign
    LOADED_TSB = -10            # the opposite pattern (HRV up, resting HR down) is only worth a note under load

    def __init__(self, d: pd.DataFrame, today: pd.Timestamp, load: LoadResponse | None = None):
        load = load or LoadResponse(d)
        self.today, self.mean, self.now = today, {}, {}
        for col, _, _, _ in self.MARKERS:
            m = d[col].dropna() if col in d else pd.Series(dtype=float)
            if not len(m) or (today - m.index[-1]).days > 1:
                continue
            res = (m - load.explained(m)).loc[today - pd.Timedelta(days=self.DAYS - 1):]
            if len(res) >= self.MIN_MORNINGS:
                self.mean[col], self.now[col] = float(res.mean()), float(res.iloc[-1])
        tsb = d["tsb"].dropna() if "tsb" in d else pd.Series(dtype=float)
        self.loaded = bool(len(tsb) and tsb.iloc[-1] < self.LOADED_TSB)

    def off(self) -> list[str]:
        """the markers not coming back, in words (none: [])"""
        return [f"{name} has averaged {abs(self.mean[col]):.1f} SD {word} your usual over the last {self.DAYS} mornings, "
                "beyond what your training explains, and still is today"
                for col, sign, name, word in self.MARKERS
                if col in self.mean and sign * self.mean[col] >= self.OFF and sign * self.now[col] >= self.STILL]

    def held_down(self) -> bool:
        """HRV up and resting HR down for a week while loaded: the picture of an overreached rider when power is
        down too (Le Meur et al. 2013) - and of a fit, fresh one when it isn't. A note, never a flag."""
        return (self.loaded and len(self.mean) == len(self.MARKERS)
                and all(-sign * self.mean[col] >= self.OFF for col, sign, _, _ in self.MARKERS))


class MorningSigns:
    """This morning's signs, each 0 (fine), 1 (a bit off) or 2 (well off) points. One sign on its own is only a
    note; AMBER_POINTS together make the day amber, RED_POINTS red (flag when several agree, e.g.
    a low HRV with a low resting HR, not on HRV alone)."""
    AMBER_POINTS, RED_POINTS = 2, 4
    MILD_Z = 1.5                # sleep score / body battery / stress this many SD off your usual: a sign
    RHR_UP_BPM, RHR_WAY_UP_BPM = 3, 5
    RHR_LOW_BPM = 3             # resting HR this far below usual: a sign only together with a low HRV
    VERY_SHORT_H, TWO_NIGHTS_H = 5.5, 6.5
    DEEP_TSB = -30
    WEEK_OFF, WEEK_WAY_OFF = 0.5, 1.0   # HRV's 7 nights this many SDs under the 90 days before: 1 / 2 points

    EXPLAINED = ("hrv_z", "body_battery_max_z")     # judged with the load of the days before taken out (LoadResponse)
    WORTH_SAYING = 0.3          # that much of a z (or 1 bpm) explained by load: said in the sign's text

    def __init__(self, d: pd.DataFrame, today: pd.Timestamp, load: LoadResponse | None = None):
        self.d, self.today, self.signs = d, today, []
        self.load = load

    def unexplained(self, col: str) -> tuple[float | None, str]:
        """this morning's value of a marker with what the training before explains taken out (what it is judged
        on), and words for the text when that is worth saying"""
        v = self.last(col)
        if v is None or self.load is None or col not in self.EXPLAINED:
            return v, ""
        e = float(self.load.explained(self.d[col].dropna()).iloc[-1])
        return v - e, (f"; measured {v:+.1f}, {e:+.1f} of it the training before" if abs(e) >= self.WORTH_SAYING else "")

    def last(self, col: str) -> float | None:
        """this morning's value (or yesterday's), else None"""
        v = self.d[col].dropna() if col in self.d else pd.Series(dtype=float)
        return float(v.iloc[-1]) if len(v) and (self.today - v.index[-1]).days <= 1 else None

    def add(self, name: str, points: int, text: str) -> None:
        self.signs.append({"name": name, "points": int(points), "text": text})

    def wellness(self, rhr_delta: float | None, rhr_load: float = 0.0) -> None:
        """HRV, resting HR, sleep, sleep score, body battery, stress, bedtime. rhr_delta: resting HR vs usual with
        rhr_load, the bpm the training before explains, already taken out."""
        hz, said = self.unexplained("hrv_z")
        if hz is not None:
            self.add("HRV", 2 if hz <= -2 else 1 if hz <= -1 else 0,
                     f"HRV {'very low' if hz <= -2 else 'low' if hz <= -1 else 'normal'} (z {hz:+.1f}{said})")
        self.hrv_week()
        if rhr_delta is not None:
            low_both = rhr_delta <= -self.RHR_LOW_BPM and hz is not None and hz <= -1
            pts = 2 if rhr_delta >= self.RHR_WAY_UP_BPM else 1 if rhr_delta >= self.RHR_UP_BPM or low_both else 0
            self.add("Resting HR", pts, f"resting HR {rhr_delta:+.0f} bpm vs usual"
                     + (f" (measured {rhr_delta + rhr_load:+.0f}, {rhr_load:+.0f} of it the training before)"
                        if abs(rhr_load) >= 1 else "")
                     + (" - low together with a low HRV (can mean deep fatigue)" if low_both else ""))
        self.sleep()
        for col, name, high in (("sleep_score_z", "Sleep score", False), ("body_battery_max_z", "Body battery", False),
                                ("stress_z", "Stress", True)):
            z, said = self.unexplained(col)
            if z is not None:
                off = z >= self.MILD_Z if high else z <= -self.MILD_Z
                self.add(name, off, f"{name.lower()} {('high' if high else 'low') if off else 'normal'} (z {z:+.1f}{said})")
        if "bedtime_h" in self.d and self.d["bedtime_h"].notna().any():
            late = late_bedtimes(self.d, self.today)
            self.add("Bedtime", bool(late), f"bedtime {late} min later than usual two nights running (tiredness "
                                            "pushes your bedtime)" if late else "bedtime as usual")

    def hrv_week(self) -> None:
        """HRV's last 7 nights against your level of the 90 days before them (Slump.week_off), beside the night's
        sign (one night against a 28-day baseline, which follows a slide of weeks down: 2026-12-15 it said normal
        with the week's HRV 0.7 SD under the months before). WEEK_OFF SDs under: 1 point (outside the smallest
        worthwhile change of HRV-guided training, 0.5 SD: Plews et al. 2012), WEEK_WAY_OFF: 2."""
        if "hrv" not in self.d or self.last("hrv") is None:
            return
        z = Slump.week_off(self.d["hrv"].astype(float)).get(self.today, np.nan)
        if np.isfinite(z):
            pts = 2 if z <= -self.WEEK_WAY_OFF else 1 if z <= -self.WEEK_OFF else 0
            self.add("HRV 7-day", pts, f"HRV over 7 nights {abs(z):.1f} SD {'below' if z < 0 else 'above'} your level "
                     f"of the {Slump.BASE_DAYS} days before")

    def sleep(self) -> None:
        sl = self.d["sleep_h"].dropna()
        if not len(sl) or (self.today - sl.index[-1]).days > 1:
            return
        two = sl.iloc[-2:].mean() if len(sl) >= 2 and (sl.index[-1] - sl.index[-2]).days == 1 else None
        base = self.d["sleep_h_base"].dropna() if "sleep_h_base" in self.d else pd.Series(dtype=float)
        three = sl.iloc[-3:].mean()
        if sl.iloc[-1] < self.VERY_SHORT_H:
            self.add("Sleep", 2, f"very short sleep ({sl.iloc[-1]:.1f} h)")
        elif two is not None and two < self.TWO_NIGHTS_H:      # it's two short nights that cost you, not one
            self.add("Sleep", 2, f"two short nights ({two:.1f} h a night)")
        elif len(base) and three < base.iloc[-1] - 0.75:
            self.add("Sleep", 1, f"3-night sleep {three:.1f} h vs usual {base.iloc[-1]:.1f} h")
        else:
            self.add("Sleep", 0, f"sleep {sl.iloc[-1]:.1f} h")

    def riding(self) -> None:
        """DFA alpha1 and heart rate in your most recent warm-up (vs your normal at that power), and load"""
        az = self.d["a1_warm_z"].dropna() if "a1_warm_z" in self.d else pd.Series(dtype=float)
        if len(az) and (self.today - az.index[-1]).days <= 1:
            zv, when = az.iloc[-1], "today's" if az.index[-1] == self.today else "yesterday's"
            word = "unusually low" if zv <= -2 else "unusually high" if zv >= 2 else "normal"
            self.add("Warm-up alpha1", abs(zv) >= 2, f"alpha1 in {when} warm-up {word} for the power ({zv:+.1f} SD)")
        whz = self.last("a1_warm_hr_z")
        if whz is not None and whz >= 2:
            self.add("Warm-up HR", 1, f"heart rate high for the power in the last warm-up ({whz:+.1f} SD)")
        tsb = self.d["tsb"].dropna() if "tsb" in self.d else pd.Series(dtype=float)
        if len(tsb):
            deep = tsb.iloc[-1] < self.DEEP_TSB
            self.add("Load", deep, f"{'deep fatigue' if deep else 'form'} (TSB {tsb.iloc[-1]:.0f})")

    def level(self) -> tuple[str | None, list[str], str | None]:
        """("red" | "amber" | None, the texts of the signs that are off, a note when one sign is off on its own)"""
        off = [s for s in self.signs if s["points"]]
        points = sum(s["points"] for s in off)
        texts = [s["text"] for s in off]
        if points >= self.RED_POINTS:
            return "red", texts, None
        if points >= self.AMBER_POINTS:
            return "amber", texts, None
        return None, [], (f"{texts[0]} - one sign on its own, the rest normal: no change" if off else None)


def readiness(daily: pd.DataFrame, today: pd.Timestamp, recent_illness: bool = False,
              override: str | None = None, markers: dict | None = None,
              markers_learned: bool = False) -> dict:
    """Green / amber / red from the most recent Garmin + load data (+ how you say you feel): the morning signs
    (MorningSigns) count together; your learned illness markers, the resting-HR illness rule, a
    sickness note and how you feel decide on their own. "signs": every sign checked (name, points, text)."""
    d = daily.loc[:today]
    out = {"status": "green", "reasons": [], "notes": [], "signs": [], "data_age_days": None}
    well = d[["rhr", "hrv", "sleep_h"]].dropna(how="all")
    if len(well):
        out["data_age_days"] = int((today - well.index[-1]).days)
    stale = out["data_age_days"] is None or out["data_age_days"] > 2
    reds, ambers = [], []
    load = LoadResponse(d)
    signs = MorningSigns(d, today, load)
    if not stale:
        rb = d["rhr"].rolling(42, min_periods=15).median().shift(1)
        rd = (d["rhr"] - rb).dropna()
        rhr_load = load.explained(rd)         # resting HR up after a big day is the load, not an illness signal
        rd = rd - rhr_load
        if not markers_learned and len(rd) >= 2 and (rd.iloc[-2:] >= 3).all():
            reds.append(f"resting HR +{rd.iloc[-1]:.0f} bpm two days running beyond what your training explains "
                        "(your illness signal)")
        if markers and markers.get("as_of") and (today - pd.Timestamp(markers["as_of"])).days <= 1:
            lv, names = markers.get("level"), ", ".join(markers.get("firing") or [])
            if lv == "warning":
                reds.append(f"illness warning - your markers: {names}")
            elif lv == "watch":
                ambers.append(f"illness watch - {names}")
        two_days = len(rd) >= 2 and (rd.iloc[-2:] >= 3).all()
        rhr_delta = float(rd.iloc[-1]) if len(rd) and (today - rd.index[-1]).days <= 1 and not \
            (two_days and not markers_learned) else None        # the illness rule above already counted it
        signs.wellness(rhr_delta, float(rhr_load.iloc[-1]) if len(rhr_load) else 0.0)
    signs.riding()
    out["signs"] = signs.signs
    lvl, texts, note = signs.level()
    (reds if lvl == "red" else ambers).extend(texts)
    if note:
        out["notes"].append(note)
    if recent_illness:
        ambers.append("sickness mentioned in a ride note in the last 10 days")
    if override in OVERRIDES:
        lvl, why = OVERRIDES[override]
        (reds if lvl == "red" else ambers).insert(0, why)
    if reds:
        out["status"], out["reasons"] = "red", reds + ambers
    elif ambers:
        out["status"], out["reasons"] = "amber", ambers
    out["easy_days"] = EASY_DAYS.get(out["status"], 0)
    if stale:
        out["notes"].append("no recent Garmin sleep/HRV/RHR - adapting on training load only "
                            "(run `goodpush sync garmin`)")
    return out


NOT_RECOVERING_DAYS = 2     # days kept easy when a marker's trend isn't coming back (RecoveryTrend)
RECOVER_ON_DAYS = 3         # ... and when that is so in a recovery week: the recovery goes on this long


def sustained(daily: pd.DataFrame, today: pd.Timestamp, ready: dict, recovery_week: bool = False,
              slump: Slump | None = None) -> dict:
    """`ready` (today's readiness) with the last 7 mornings ("mornings": date, status, reasons; the earlier ones
    from Garmin + load only) and tomorrow kept easy too when an amber morning ends a run of STREAK of them not
    green: a decline, not one bad night. Checked every morning, so the first green morning ends it. (4 of 7 is
    rare enough to mean something; 3 of 7 came up about every other week.)
    Also the trend (RecoveryTrend): a marker that isn't coming back makes the day at least amber and keeps
    NOT_RECOVERING_DAYS easy - intensity waits, easy riding goes on. recovery_week (today is in one, or it ended
    yesterday): the recovery week is the test of a block, so then the recovery goes on for RECOVER_ON_DAYS before
    the next block's hard sessions. slump: a decline over weeks (Slump), applied last."""
    ready = recovering(daily, today, ready, recovery_week)
    past = [(today - pd.Timedelta(days=k), readiness(daily, today - pd.Timedelta(days=k))) for k in range(6, 0, -1)]
    mornings = [{"date": str(d.date()), "status": r["status"], "reasons": r["reasons"]} for d, r in past] + \
        [{"date": str(today.date()), "status": ready.get("status", "green"), "reasons": ready.get("reasons", [])}]
    ready = {**ready, "mornings": mornings}
    n = sum(m["status"] != "green" for m in mornings)
    if ready.get("status") == "amber" and n >= STREAK:
        ready = {**ready, "easy_days": max(ready.get("easy_days", 0), 2), "streak": n,
                 "reasons": ready["reasons"] + [f"{n} of the last 7 mornings not green: easy today and tomorrow"]}
    return slump.apply(today, ready) if slump is not None else ready


def recovering(daily: pd.DataFrame, today: pd.Timestamp, ready: dict, recovery_week: bool = False) -> dict:
    """`ready` with the recovery trend applied (see `sustained`); "trend": the markers not coming back."""
    if ready.get("data_age_days") is None or ready["data_age_days"] > 2:
        return ready
    trend = RecoveryTrend(daily.loc[:today], today)
    notes = ready.get("notes", []) + (["HRV up and resting HR down for a week while you're loaded: fine if your power "
                                       "is there - with power down it can mean deep fatigue"] if trend.held_down() else [])
    off = trend.off()
    if not off:
        return {**ready, "notes": notes, "trend": []}
    days = RECOVER_ON_DAYS if recovery_week else NOT_RECOVERING_DAYS
    why = ("not recovering yet, so the recovery week goes on: " if recovery_week else "not recovering: ") + "; ".join(off)         + f" - easy riding only for {days} days"
    return {**ready, "notes": notes, "trend": off, "status": "red" if ready.get("status") == "red" else "amber",
            "reasons": ready.get("reasons", []) + [why], "easy_days": max(ready.get("easy_days", 0), days)}


def bedtime_hours(bed: pd.Series) -> pd.Series:
    """Garmin bedtime as hours on one evening scale: after midnight counts as 24 + (00:30 -> 24.5)."""
    return bed.where(bed >= 12, bed + 24)


def late_bedtimes(d: pd.DataFrame, today: pd.Timestamp) -> int:
    """Minutes later than usual (median of the last BED_BASE_DAYS nights) if the last two nights both
    were at least LATE_BED_H late, else 0."""
    if "bedtime_h" not in d:
        return 0
    bed = bedtime_hours(d["bedtime_h"].dropna())
    if len(bed) < 10 or (today - bed.index[-1]).days > 1 or (bed.index[-1] - bed.index[-2]).days != 1:
        return 0
    usual = bed.iloc[:-2].iloc[-BED_BASE_DAYS:].median()
    late = bed.iloc[-2:] - usual
    return int(round(late.min() * 60)) if (late >= LATE_BED_H).all() else 0


class SlumpCause:
    """Why a slump: worn out, or riding too little (2026-12-24). Fitness slides and rides fall short of the plan either
    way, but the answers are opposite: rest, or more time on the bike - and holding a rider who rides too little at
    those hours keeps the slide going. Riding too little: the last RECENT_DAYS under LESS_SHARE of your usual hours, with
    form (TSB, its week's mean) at FRESH or more. Usual: the USUAL_DAYS before that, ending RECENT_DAYS before the slump
    began, so the slide itself doesn't lower it. Being fresh doesn't rule out being worn out - you also ride less when
    you feel bad - so in order:
    * your own answer ("flat" / "busy", good for ANSWER_DAYS) decides;
    * marked sick within SICK_DAYS, not riding less, or HRV / resting HR clearly off: worn out;
    * HRV / resting HR a little off (Slump's near sign): asked, and taken as worn out until you say - unless an all-out
      effort of the last EFFORT_DAYS had both power and heart rate there (models.effort_verdict);
    * else riding too little.
    Without MIN_USUAL_DAYS of history there is no usual: worn out, the careful answer."""
    WORN, LESS = "worn_out", "riding_less"
    ANSWERS = {"flat": WORN, "busy": LESS}
    RECENT_DAYS, USUAL_DAYS, MIN_USUAL_DAYS = 28, 84, 56
    LESS_SHARE = 0.75
    FRESH, FRESH_DAYS = 5.0, 7
    ANSWER_DAYS, SICK_DAYS, EFFORT_DAYS = 28, 14, 14
    FLOOR_SHARE = 0.6                 # worn out: the hours held no lower than this share of your usual
    BUILD_SHARE = 0.75                # riding too little: the hours build from this share of it

    def __init__(self, daily: pd.DataFrame, answers: dict | None = None, clear_efforts=(), sick=()):
        """answers: {day you said it: "flat" / "busy"} (PlanState "slump_answers"); clear_efforts: days of all-out
        efforts that went as they should; sick: days you marked sick"""
        self.d = daily
        self.answers = {pd.Timestamp(k): v for k, v in (answers or {}).items() if v in self.ANSWERS}
        self.clear_efforts = [pd.Timestamp(x) for x in clear_efforts]
        self.sick = [pd.Timestamp(x) for x in sick]

    def hours_a_week(self, first: pd.Timestamp, last: pd.Timestamp) -> float:
        h = self.d["hours"].fillna(0.0).loc[first:last] if "hours" in self.d else pd.Series(dtype=float)
        return 7 * float(h.mean()) if len(h) else np.nan

    def usual(self, since: pd.Timestamp) -> float | None:
        """your usual hours a week before the slide into a slump that began on `since`; None without the history"""
        last = since - pd.Timedelta(days=self.RECENT_DAYS)
        first = max(last - pd.Timedelta(days=self.USUAL_DAYS - 1), self.d.index[0])
        if (last - first).days + 1 < self.MIN_USUAL_DAYS:
            return None
        return self.hours_a_week(first, last) or None

    def recent(self, day: pd.Timestamp) -> float:
        """hours a week over the RECENT_DAYS before the morning of `day`"""
        return self.hours_a_week(day - pd.Timedelta(days=self.RECENT_DAYS), day - pd.Timedelta(days=1))

    def fresh(self, day: pd.Timestamp) -> bool:
        if "tsb" not in self.d:
            return False
        return bool(self.d["tsb"].loc[day - pd.Timedelta(days=self.FRESH_DAYS - 1):day].mean() >= self.FRESH)

    def answer(self, today: pd.Timestamp) -> str:
        """what you said last, if it still counts; "" without"""
        said = [k for k in self.answers if 0 <= (today - k).days < self.ANSWER_DAYS]
        return self.answers[max(said)] if said else ""

    @staticmethod
    def lately(days: list, today: pd.Timestamp, within: int) -> bool:
        return any(0 <= (today - x).days < within for x in days)

    def judge(self, today: pd.Timestamp, last: pd.Timestamp, since: pd.Timestamp, off: bool, near: bool) -> dict:
        """the cause for the slump since `since`, read on its last morning with the signs (`last`; HRV / resting HR
        clearly `off`, or `near` it): {cause, ask, answer, usual_hours, recent_hours}"""
        usual, recent, said = self.usual(since), self.recent(last), self.answer(today)
        less = usual is not None and recent < self.LESS_SHARE * usual and self.fresh(last)
        ask = False
        if said:
            cause = self.ANSWERS[said]
        elif self.lately(self.sick, today, self.SICK_DAYS) or not less or off:
            cause = self.WORN
        elif near and not self.lately(self.clear_efforts, today, self.EFFORT_DAYS):
            cause, ask = self.WORN, True
        else:
            cause = self.LESS
        out = {"cause": cause, "ask": ask, "answer": said, "usual_hours": None if usual is None else round(usual, 1),
               "recent_hours": round(recent, 1)}
        if usual is not None and cause == self.WORN:
            out["floor_hours"] = round(self.FLOOR_SHARE * usual, 2)
        elif usual is not None:
            out["start_hours"] = round(self.BUILD_SHARE * usual, 2)
        return out


class Slump:
    """A decline over weeks, not one bad morning: the plan's answer is a recovery week and no tests, not one easy day.
    Each morning four signs are read on rolling windows (all days at once):
    * recovery: HRV's or resting HR's mean over the last DAYS mornings OFF SDs from its BASE_DAYS baseline, a
      baseline that ends before those mornings - the analysis' own 28-day baselines follow a slide of weeks down,
      so they can't see one;
    * sleep: under SLEEP_NEED_H a night over SLEEP_DAYS nights (adults need 7 h or more: AASM / SRS consensus,
      Watson et al. 2015), or bedtimes LATE_BED_H later than the year's usual;
    * fitness: the physiological model's (geometric mean of CP, LT1, MAP) sliding over FIT_DAYS, faster than the
      stall marker's STALL_PER_WEEK (models.plateau_review) - at any load, not only while it's held;
    * riding: under RIDE_SHARE of the hours the plan had over the last RIDE_DAYS (sessions skipped or cut short: an
      early behavioural sign of overreaching and of motivation running low). Against the plan, not your past
      weeks, so the lighter plan of a slump doesn't keep it going. Only where the plan state remembers those days.
    Two together are a slump; sleep counts only with the recovery sign (sleep alone forecast neither fitness falls
    nor unplanned breaks in SlumpCheck.windows), so a slump needs a sign of the body or of the riding. Each sign
    also has a near version, short of it (recovery LIFT_OFF SDs off, fitness not rising, riding under RIDE_NEAR of
    the plan; short sleep with the near recovery sign). NEEDED near signs together hold a slump: it lifts
    after LIFT_DAYS mornings in a row without them (2026-12-15: a single clear morning had lifted one while HRV
    and sleep were still down) or MAX_DAYS after its last morning with the signs, and LIFT_GREEN of the last 4
    mornings green. While it lasts: amber, EASY_DAYS easy from each morning, a day at most DAY_LOAD x CTL; tests
    and all-out efforts wait until TEST_HOLD_DAYS after its end. Then a gentler restart for RESTART_DAYS:
    RESTART_QUALITY quality session a week and that one RESTART_KIND (no VO2max, anaerobic or threshold work yet: ease
    in), intervals RESTART_STEP below your level. Through the slump and the restart the hours start from what you
    rode, not the plan's starting hours, and don't grow; the long ride at most RESTART_RIDE_SHARE of your longest
    recent day (VolumeRamp hold: "hold_days").
    That is the answer to being worn out. When you have been riding too little instead (SlumpCause), the week isn't
    a recovery week: mostly easy riding with the restart's one RESTART_KIND session from the start, the hours building
    back from BUILD_SHARE of your usual; tests still wait, and what the morning itself says (red, amber) still holds.
    Either way the hours never sink with each low week: not under FLOOR_SHARE of your usual.
    A watch, short of a slump: NEEDED near signs on WATCH_MIN of the last WATCH_DAYS mornings. The hours don't grow
    for WATCH_HOLD_DAYS (no longer long ride, no push week); sessions stay as planned. The thresholds are the
    codebase's, for every rider."""
    DAYS = 7
    BASE_DAYS, BASE_MIN = 90, 30
    OFF = 1.0
    LIFT_OFF = 0.5                    # near: this many SDs off (RecoveryTrend's STILL)
    SLEEP_DAYS, SLEEP_MIN = 14, 7
    SLEEP_NEED_H = 7.0
    YEAR = 365
    FIT_DAYS = 28
    STALL_PER_WEEK = 0.2              # % a week (PlateauReview.STALL_PER_WEEK)
    NEAR_PER_WEEK = 0.0               # near: fitness not rising
    FITNESS = ("cp", "lt1", "map")
    RIDE_DAYS, RIDE_MIN_DAYS = 14, 10     # riding: the plan's last RIDE_DAYS, at least RIDE_MIN_DAYS of them known
    RIDE_SHARE, RIDE_NEAR = 0.7, 0.85     # ... hours ridden under this share of the hours planned (near: RIDE_NEAR)
    RIDE_MIN_H = 3.0                      # ... of at least this many planned hours
    NEEDED = 2                        # signs together
    LOOKBACK = 42                     # mornings searched for the slump's last morning with the signs
    LIFT_DAYS = 3                     # mornings in a row without the near signs: lifted
    MAX_DAYS = 14                     # ... or this long after its last morning with the signs: on to the restart
    LIFT_GREEN = 3                    # of the last 4 mornings green: lifted
    EASY_DAYS = 7                     # a recovery week from each morning while it lasts
    TEST_HOLD_DAYS = 7
    RESTART_DAYS = 14                 # after it: the gentler restart
    RESTART_QUALITY = 1               # ... quality sessions a week
    RESTART_KIND = "tempo"            # ... and its kind
    RESTART_STEP = 1                  # ... interval levels below yours
    RESTART_RIDE_SHARE = 0.5          # ... the long ride at most this share of your longest recent day
    DAY_LOAD = 0.75                   # x CTL a day: over 5 riding days about half a steady week (7 x CTL)
    WATCH_DAYS, WATCH_MIN = 7, 5      # near signs on WATCH_MIN of the last WATCH_DAYS mornings: a watch
    WATCH_HOLD_DAYS = 7               # ... the hours don't grow for this long from each such morning

    def __init__(self, daily: pd.DataFrame, fitness: pd.Series | None = None, planned: pd.Series | None = None,
                 cause: SlumpCause | None = None):
        """planned: the hours the plan had on each past day (PlanState.planned_hours), the riding sign's; cause: what
        tells worn out from riding too little (default: from the days alone)"""
        self.d = daily
        self.cause = cause or SlumpCause(daily)
        self.fit = fitness
        self.planned = planned
        self.short = self.frame({"sleep": self.sleep()})["sleep"]
        signs = {"recovery": self.recovery(), "fitness": self.sliding(), "riding": self.riding_share() < self.RIDE_SHARE}
        near = {"recovery": self.recovery(self.LIFT_OFF), "fitness": self.sliding(self.NEAR_PER_WEEK),
                "riding": self.riding_share() < self.RIDE_NEAR}
        self.signs = self.with_sleep(self.frame(signs))
        self.near = self.with_sleep(self.frame(near))
        self.on = self.signs.sum(axis=1) >= self.NEEDED
        self.held = self.near.sum(axis=1) >= self.NEEDED     # not lifted yet (on: held too)
        self.watch = self.held.astype(int).rolling(self.WATCH_DAYS, min_periods=1).sum() >= self.WATCH_MIN

    def frame(self, signs: dict) -> pd.DataFrame:
        return pd.DataFrame({k: v.reindex(self.d.index).fillna(False).astype(bool) for k, v in signs.items()})

    def with_sleep(self, signs: pd.DataFrame) -> pd.DataFrame:
        """short sleep counts as a sign only on mornings with the recovery sign too (SlumpCheck.windows: sleep alone
        forecast neither fitness falls nor unplanned breaks)"""
        return signs.assign(sleep=self.short & signs["recovery"])[["recovery", "sleep", "fitness", "riding"]]

    @classmethod
    def fitness_of(cls, states: pd.DataFrame | None) -> pd.Series | None:
        """the model's fitness each day from its daily states (physio_states.parquet), or None"""
        if states is None or not all(c in states for c in cls.FITNESS):
            return None
        s = states.set_index("date") if "date" in states else states
        f = np.exp(np.log(s[list(cls.FITNESS)].astype(float).where(lambda x: x > 0)).mean(axis=1))
        f.index = pd.to_datetime(f.index)
        return f

    def column(self, col: str) -> pd.Series:
        return self.d[col].astype(float) if col in self.d else pd.Series(np.nan, self.d.index)

    def off_by(self, col: str) -> pd.Series:
        """the last DAYS mornings' mean against the BASE_DAYS before them, in SDs of those mornings"""
        return self.week_off(self.column(col))

    @classmethod
    def week_off(cls, x: pd.Series, days: int | None = None) -> pd.Series:
        """`x`'s mean over the last `days` mornings (DAYS) against the BASE_DAYS before them, in SDs of those"""
        days = days or cls.DAYS
        week = x.rolling(days, min_periods=days // 2 + 1).mean()
        before = x.shift(days).rolling(cls.BASE_DAYS, min_periods=cls.BASE_MIN)
        return (week - before.median()) / before.std().replace(0, np.nan)

    def recovery(self, off: float | None = None) -> pd.Series:
        off = self.OFF if off is None else off
        return (self.off_by("hrv") <= -off) | (self.off_by("rhr") >= off)

    def sleep_mean(self) -> pd.Series:
        return self.column("sleep_h").rolling(self.SLEEP_DAYS, min_periods=self.SLEEP_MIN).mean()

    def bed_late(self) -> pd.Series:
        """hours the last SLEEP_DAYS nights' median bedtime is later than the year's before them"""
        bed = bedtime_hours(self.column("bedtime_h"))
        recent = bed.rolling(self.SLEEP_DAYS, min_periods=self.SLEEP_MIN).median()
        return recent - bed.shift(self.SLEEP_DAYS).rolling(self.YEAR, min_periods=self.BASE_MIN).median()

    def sleep(self) -> pd.Series:
        return (self.sleep_mean() < self.SLEEP_NEED_H) | (self.bed_late() >= LATE_BED_H)

    def fit_per_week(self) -> pd.Series:
        """the model's fitness trend over the last FIT_DAYS, % a week (least squares through its log)"""
        if self.fit is None:
            return pd.Series(np.nan, self.d.index)
        y = np.log(self.fit.reindex(self.d.index))
        t = pd.Series(np.arange(len(y), dtype=float), y.index).where(y.notna())
        roll = dict(window=self.FIT_DAYS, min_periods=self.FIT_DAYS // 2)
        slope = y.rolling(**roll).cov(t) / t.rolling(**roll).var()
        return (np.exp(slope * 7) - 1) * 100

    def sliding(self, per_week: float | None = None) -> pd.Series:
        return self.fit_per_week() < -(self.STALL_PER_WEEK if per_week is None else per_week)

    def ridden_planned(self) -> tuple[pd.Series, pd.Series]:
        """hours ridden and hours planned over the last RIDE_DAYS, on the days the plan state remembers (NaN where
        it remembers fewer than RIDE_MIN_DAYS of them)"""
        if self.planned is None or not len(self.planned):
            nan = pd.Series(np.nan, self.d.index)
            return nan, nan
        plan = self.planned.reindex(self.d.index)
        rode = self.column("hours").fillna(0.0).where(plan.notna())
        roll = dict(window=self.RIDE_DAYS, min_periods=self.RIDE_MIN_DAYS)
        return rode.rolling(**roll).sum(), plan.rolling(**roll).sum()

    def riding_share(self) -> pd.Series:
        """hours ridden / hours planned over the last RIDE_DAYS (NaN under RIDE_MIN_H planned or unknown)"""
        rode, plan = self.ridden_planned()
        return rode / plan.where(plan >= self.RIDE_MIN_H)

    def bedtime_goal(self, today: pd.Timestamp) -> float | None:
        """the year's median bedtime on the nights you slept SLEEP_NEED_H or more (hours on the evening scale)"""
        y = self.d.loc[today - pd.Timedelta(days=self.YEAR):today]
        if "bedtime_h" not in y or "sleep_h" not in y:
            return None
        good = bedtime_hours(y["bedtime_h"].where(y["sleep_h"] >= self.SLEEP_NEED_H).dropna())
        return float(good.median()) if len(good) >= self.SLEEP_MIN else None

    @staticmethod
    def clock(h: float) -> str:
        m = int(round(h * 60)) % (24 * 60)
        return f"{m // 60:02d}:{m % 60:02d}"

    def texts(self, today: pd.Timestamp, near: bool = False) -> list[str]:
        """the signs on this morning in words (near: the near signs, the watch's)"""
        on, off = (self.near, self.LIFT_OFF) if near else (self.signs, self.OFF)
        out = []
        if on.at[today, "recovery"]:
            for col, name, sign, word in (("hrv", "HRV", -1, "below"), ("rhr", "resting HR", 1, "above")):
                z = self.off_by(col).get(today, np.nan)
                if np.isfinite(z) and sign * z >= off:
                    out.append(f"{name} {abs(z):.1f} SD {word} your level of the {self.BASE_DAYS} days before, "
                               f"over the last {self.DAYS} mornings")
        if on.at[today, "sleep"]:
            s, late = self.sleep_mean().get(today, np.nan), self.bed_late().get(today, np.nan)
            parts = ([f"{s:.1f} h a night over {self.SLEEP_DAYS} nights"] if s < self.SLEEP_NEED_H else []) + \
                ([f"bedtimes {late * 60:.0f} min later than your usual"] if late >= LATE_BED_H else [])
            out.append("sleep: " + ", ".join(parts))
        if on.at[today, "fitness"]:
            word = "not rising" if near and self.fit_per_week().get(today) >= -self.STALL_PER_WEEK else "sliding"
            out.append(f"fitness {word} ({self.fit_per_week().get(today):+.1f} % a week over {self.FIT_DAYS} days)")
        if on.at[today, "riding"]:
            rode, plan = (x.get(today, np.nan) for x in self.ridden_planned())
            out.append(f"rode {rode:.1f} h of the {plan:.1f} h planned over the last {self.RIDE_DAYS} days")
        return out

    def sleep_note(self, today: pd.Timestamp) -> str | None:
        if today not in self.short.index or not self.short.at[today]:
            return None
        goal = self.bedtime_goal(today)
        return (f"Sleep is short ({self.sleep_mean().get(today, np.nan):.1f} h a night over {self.SLEEP_DAYS} nights): "
                f"recovery happens asleep. Aim for {self.SLEEP_NEED_H:.0f} h or more"
                + (f"; on your nights of {self.SLEEP_NEED_H:.0f} h+ you were in bed by {self.clock(goal)}" if goal else ""))

    def apply(self, today: pd.Timestamp, ready: dict) -> dict:
        """`ready` with the slump's answer: "slump" {on, lifted, watch, since, signs, test_hold_days, restart_days,
        hold_days}, reasons, easy_days, notes. Needs ready["mornings"] (sustained) to decide whether it has lifted."""
        if today not in self.on.index:
            return ready
        note = self.sleep_note(today)
        ready = {**ready, "notes": ready.get("notes", []) + ([note] if note else [])}
        recent = self.on.loc[today - pd.Timedelta(days=self.LOOKBACK - 1):today]
        if not recent.any():
            return self.watched(today, ready)
        last = recent.index[recent.to_numpy()][-1]
        held = self.held.loc[last:today].to_numpy()
        clear = len(held) - 1 - int(np.flatnonzero(held)[-1]) if held.any() else len(held)   # mornings in a row
        lifted = clear >= self.LIFT_DAYS or (today - last).days >= self.MAX_DAYS
        end = today - pd.Timedelta(days=clear) if clear >= self.LIFT_DAYS else \
            min(today, last + pd.Timedelta(days=self.MAX_DAYS))
        greens = sum(m["status"] == "green" for m in ready.get("mornings", [])[-4:])
        on = not lifted or ((today - last).days < self.DAYS and greens < self.LIFT_GREEN)
        run = self.on.loc[:last][::-1]
        since = run.index[(~run).to_numpy().argmax() - 1] if (~run).any() else run.index[-1]
        why = self.cause.judge(today, last, since, bool(self.signs.at[last, "recovery"]),
                               bool(self.near.at[last, "recovery"]))
        less = why["cause"] == SlumpCause.LESS
        if not on:
            hold = max((end - today).days + self.TEST_HOLD_DAYS + 1, 0)
            restart = (end - today).days + self.RESTART_DAYS + 1
            if restart <= 0:
                return self.watched(today, ready)
            words = [f"tests and all-out efforts wait until {(today + pd.Timedelta(days=hold)).date()}"] if hold else []
            words.append(f"until {(today + pd.Timedelta(days=restart)).date()} a gentle restart: "
                         f"{self.RESTART_QUALITY} {self.RESTART_KIND} session a week (no VO2max yet), a step below "
                         "your level, " + (f"your hours building back towards {self.usual_words(why)}" if less else
                                           "your hours as you have been riding them and a shorter long ride"))
            return {**ready, "slump": {**why, "on": False, "since": str(since.date()), "lifted": True, "watch": False,
                                       "signs": [], "test_hold_days": hold, "restart_days": restart,
                                       "hold_days": 0 if less else restart},
                    "notes": ready["notes"] + ["the slump has lifted: " + "; ".join(words)]}
        signs = (self.texts(today) if self.signs.loc[today].sum() >= self.NEEDED else self.texts(today, near=True)) \
            or ["easing, but not 3 of the last 4 mornings green yet"]
        slump = {**why, "on": True, "since": str(since.date()), "lifted": False, "watch": False, "signs": signs,
                 "test_hold_days": self.EASY_DAYS + self.TEST_HOLD_DAYS,
                 "restart_days": self.EASY_DAYS + self.RESTART_DAYS,
                 "hold_days": 0 if less else self.EASY_DAYS + self.RESTART_DAYS}
        if less:
            note = (f"a slump since {since.date()} (" + "; ".join(signs) + "), from riding too little rather than too "
                    f"much: {why['recent_hours']} h a week lately, {self.usual_words(why)} before. Your hours build "
                    f"back, mostly easy with {self.RESTART_QUALITY} {self.RESTART_KIND} session a week; no tests until it lifts and a "
                    "week after")
            return {**ready, "notes": ready["notes"] + [note], "slump": slump}
        why = (f"a slump since {since.date()} (" + "; ".join(signs) + "): a recovery week - easy riding only, "
               "no tests until it lifts and a week after")
        status = "red" if ready.get("status") == "red" else "amber"
        return {**ready, "status": status, "reasons": ready.get("reasons", []) + [why],
                "easy_days": max(ready.get("easy_days", 0), self.EASY_DAYS),
                "slump": slump}

    @staticmethod
    def usual_words(why: dict) -> str:
        return f"{why['usual_hours']} h" if why["usual_hours"] else "your usual"

    @staticmethod
    def resting(ready: dict | None) -> bool:
        """a slump is on and its answer is a recovery week (worn out), not riding more"""
        s = (ready or {}).get("slump") or {}
        return bool(s.get("on")) and s.get("cause") != SlumpCause.LESS

    def watched(self, today: pd.Timestamp, ready: dict) -> dict:
        """`ready` with the watch, if it's on this morning: the hours don't grow for WATCH_HOLD_DAYS, a note"""
        if not self.watch.get(today, False):
            return ready
        run = self.watch.loc[:today][::-1]
        since = run.index[(~run).to_numpy().argmax() - 1] if (~run).any() else run.index[-1]
        signs = self.texts(today, near=True) or [f"signs on {self.WATCH_MIN} of the last {self.WATCH_DAYS} mornings"]
        note = ("early signs of overreaching (" + "; ".join(signs) + "): your hours stay at what you have been "
                "riding this week - no longer long ride, no harder week. Sessions as planned")
        return {**ready, "notes": ready["notes"] + [note],
                "slump": {"on": False, "lifted": False, "watch": True, "since": str(since.date()), "signs": signs,
                          "test_hold_days": 0, "restart_days": 0, "hold_days": self.WATCH_HOLD_DAYS}}


class Plateau:
    """Fitness not rising while the load holds: the load has stopped working (PlateauReview's stall, read each
    morning). On a morning when CTL has held for HOLD_DAYS near its top (LoadTrend's hold: its lowest NEAR_HIGH of
    the last HIGH_DAYS' highest or above, moving less than LEVEL_PER_WEEK of itself a week) and the model's fitness
    rose less than Slump.STALL_PER_WEEK a week over Slump.FIT_DAYS, with no slump near. A slump, its restart or a
    watch answers instead (their signs say the body, not the stimulus, is the matter), and a slump after the
    plateau's first morning replaces its answer for good.
    The plan's answer, from the Monday after its first morning: a recovery week (the hold's gains land, the head
    clears; the season's own recovery week if one starts within 2 weeks), then FOCUS_DAYS of a new stimulus - the
    hard type you rode most through the hold swapped for one from the other end of the intensity range (SWAP) - and
    the long ride your own way (no targets: outdoors, a group ride, a new route; for the motivation). The next answer
    comes CYCLE_DAYS after one at the earliest, so a block has time to show."""
    HOLD_DAYS = 28
    FOCUS_DAYS = 28
    CYCLE_DAYS = 7 + 14 + FOCUS_DAYS      # to the Monday after, a recovery week (or 2 to the season's), the block
    SWAP = {"tempo": "vo2max", "sweetspot": "vo2max", "threshold": "vo2max", "vo2max": "threshold",
            "anaerobic": "threshold"}
    OWN_WAY = ("Ride it your own way: outdoors, a group ride, a new route - no targets, as long as it stays mostly "
               "easy. A plateau block: a change of scene helps the body and the head.")

    def __init__(self, slump: Slump, acts: pd.DataFrame | None = None):
        """slump: the morning's Slump (its days, fitness trend and held mornings); acts: your rides (their
        classifier label in "workout"), for the type you rode most through the hold"""
        self.slump = slump
        self.acts = acts
        ctl = slump.column("ctl")
        roll = dict(window=self.HOLD_DAYS, min_periods=self.HOLD_DAYS)
        top = ctl.rolling(LoadTrend.HIGH_DAYS, min_periods=1).max()
        move = (ctl - ctl.shift(self.HOLD_DAYS - 1)).abs() / (self.HOLD_DAYS - 1) * 7
        held = (ctl.rolling(**roll).min() >= LoadTrend.NEAR_HIGH * top) & \
            (move <= LoadTrend.LEVEL_PER_WEEK * ctl.rolling(**roll).mean())
        stalled = slump.fit_per_week() < Slump.STALL_PER_WEEK
        self.on = (held & stalled & ~slump.held).fillna(False).astype(bool)

    def starts(self) -> pd.DatetimeIndex:
        """the first morning of each answer: a run's first, then every CYCLE_DAYS while it goes on, none within
        CYCLE_DAYS of the one before (a few runs: a loop over them, not the days)"""
        on = self.on.to_numpy()
        edge = np.diff(np.r_[0, on.astype(np.int8), 0])
        a, b = np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)
        out, last = [], -self.CYCLE_DAYS
        for i, j in zip(a, b):
            for k in range(max(i, last + self.CYCLE_DAYS), j, self.CYCLE_DAYS):
                out.append(k)
                last = k
        return self.on.index[out]

    def stale(self, since: pd.Timestamp) -> str | None:
        """the hard type you rode most through the hold before `since` (of SWAP's), or None"""
        a = self.acts
        if a is None or not len(a) or "workout" not in a or "date" not in a:
            return None
        days = pd.to_datetime(a["date"])
        kind = a["workout"][(days > since - pd.Timedelta(days=self.HOLD_DAYS)) & (days <= since)]
        n = kind[kind.isin(list(self.SWAP))].value_counts()
        return str(n.index[0]) if len(n) else None

    def apply(self, today: pd.Timestamp, ready: dict) -> dict:
        """`ready` with the plateau's answer while it lasts: "plateau" {since, recovery_week (its Monday), stale,
        fresh, fit_per_week}, a note"""
        if ready.get("slump") or today not in self.on.index:
            return ready
        s = self.starts()
        s = s[s <= today]
        if not len(s):
            return ready
        since = s[-1]
        monday = since + pd.Timedelta(days=7 - since.weekday())
        if today >= monday + pd.Timedelta(days=14 + self.FOCUS_DAYS) or self.slump.on.loc[since:today].any():
            return ready                                     # over, or a slump since: its answer replaced this one
        stale = self.stale(since)
        fresh = self.SWAP.get(stale)
        pace = float(self.slump.fit_per_week().get(since, np.nan))
        swap = f", {LABELS.get(stale, stale)} swapped for {LABELS.get(fresh, fresh)}" if fresh else ""
        note = (f"a plateau: your load has held {self.HOLD_DAYS // 7} weeks and your fitness isn't rising "
                f"({pace:+.1f} % a week) - a recovery week from {monday.date()}, then {self.FOCUS_DAYS // 7} weeks of "
                f"something new{swap}, and the long rides your own way")
        return {**ready, "notes": ready.get("notes", []) + [note],
                "plateau": {"since": str(since.date()), "recovery_week": str(monday.date()), "stale": stale,
                            "fresh": fresh, "fit_per_week": round(pace, 2)}}
