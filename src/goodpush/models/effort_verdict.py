"""How a known all-out effort went (the ride page's card): its power against the physio model's for that day, and its
peak heart rate against your usual for that kind of effort. Two questions, because each alone misleads: heart rate that
won't come up with low power goes with fatigue (functional overreaching lowers it a little: Bosquet et al. 2008, Br J
Sports Med 42:709) but also with an effort that wasn't all-out; low power at a usual peak doesn't.

Only efforts known to be all-out count: the FTP test's 20 min, the ramp test, all-out steps (planning.workouts), read
from the ride's laps - never a workout, where a low heart rate only says you weren't at your limit. One stopped early
counts at the length you rode. Observational, one effort at a time: a hint, not a diagnosis. The plan uses it
only to tell why a slump (planning.readiness.SlumpCause).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..io.fit import FIT_EPOCH_OFFSET
from ..metrics.effort_hr import EffortHeartRate
from .ramp import LAP_STEP, RampTest

COLUMNS = ("maximal_planned_s", "maximal_s", "maximal_w", "maximal_hr")


class MaximalEffort:
    """One all-out effort: planned_s (its step's length; RAMP for a ramp test), the seconds ridden, their mean power (a
    ramp: its top) and the peak heart rate (NaN without a trustworthy one)."""
    RAMP = 0                       # planned_s of a ramp test
    SLACK_S = 5                    # the lap's edges, and a full-length effort may be this short
    HELD_SHARE = 0.7               # over once power stays under this share of its best early on
    SMOOTH_S = {60: 10}            # "stays": over this long (else 30 s)
    HR_AFTER_S = {60: 45}          # the peak may come this long after the end (else 20 s): heart rate lags
    HR_COVERAGE = 0.9              # of the effort's seconds with a heart rate, at least
    MISSED = ("missed", "skipped")

    def __init__(self, planned_s: int, seconds: int, watts: float, hr: float):
        self.planned_s, self.seconds = int(planned_s), int(seconds)
        self.watts, self.hr = float(watts), float(hr)

    @classmethod
    def from_ride(cls, laps: list[dict], start: float, workout, power: np.ndarray,
                  hr: np.ndarray) -> MaximalEffort | None:
        """from the ride's FIT laps, its unix `start`, the planned workout and its 1-s streams; None when the step
        wasn't ridden. The lap can run on after you stopped: the effort ends where the power did."""
        from ..planning.workouts import ALL_OUT_NAME
        plan = workout.expanded() if workout is not None else []
        mine = next((i for i, s in enumerate(plan) if s.name.startswith(ALL_OUT_NAME)), None)
        lap = next((x for i, x in enumerate(laps) if x.get(LAP_STEP, i) == mine), None) if mine is not None else None
        if lap is None:
            return None
        planned = int(round(plan[mine].minutes * 60))
        a = max(int(lap.get(2, 0) + FIT_EPOCH_OFFSET - start) - cls.SLACK_S, 0)
        b = a + int(lap.get(8, 0) / 1000) + 2 * cls.SLACK_S
        p = np.nan_to_num(np.asarray(power, float)[a:b])
        span = cls.span(p, planned)
        if span is None:
            return None
        i, j = span
        after = a + j + cls.HR_AFTER_S.get(planned, 20)
        return cls(planned, j - i, p[i:j].mean(), cls.peak_hr(np.asarray(hr, float)[a + i:after], j - i))

    @classmethod
    def span(cls, p: np.ndarray, planned: int) -> tuple[int, int] | None:
        """[first, last) second of the effort in its lap's power `p`"""
        k = cls.SMOOTH_S.get(planned, 30)
        if p.size < 2 * k:
            return None
        c = np.r_[0.0, np.cumsum(p)]
        ahead = (c[k:] - c[:-k]) / k                                  # the mean of the k seconds from each second
        level = cls.HELD_SHARE * ahead[:max(planned // 2, k)].max()    # early on: a later effort in the lap isn't it
        if level <= 0:
            return None
        i = int(np.argmax(p >= level))
        over = np.flatnonzero(ahead[i:] < level)
        over = over[over > np.argmax(ahead[i:] >= level)]             # once it got going
        end = i + int(over[0]) + k if over.size else p.size
        j = i + int(np.flatnonzero(p[i:end] >= level)[-1]) + 1
        return i, min(j, i + planned) if j - i <= planned + 2 * cls.SLACK_S else i + planned

    @classmethod
    def peak_hr(cls, hr: np.ndarray, seconds: int) -> float:
        """the highest 5-s mean heart rate; NaN with too many of the effort's seconds without a reading"""
        ok = np.isfinite(hr) & (hr > 30)
        if seconds < 1 or ok[:seconds].mean() < cls.HR_COVERAGE:
            return np.nan
        return float(pd.Series(np.where(ok, hr, np.nan)).rolling(5, min_periods=3).mean().max())

    @classmethod
    def add_to(cls, proj, acts: pd.DataFrame, progress=print) -> pd.DataFrame:
        """the all-out efforts you rode from the plan into `acts` (COLUMNS), after the ramp tests' columns."""
        from ..io import streamstore
        from ..io.fit import FitError, MESG_LAP, read_messages
        from ..planning import PlanState
        st = PlanState.load(proj.processed / "plan_state.json")
        planned = cls.planned_rides(st)
        acts = acts.drop(columns=[c for c in COLUMNS if c in acts]).assign(**{c: np.nan for c in COLUMNS})
        sid = acts["id"].astype(str).str.replace(r"\.0$", "", regex=True)
        ramp = sid.isin(RampTest.planned_rides(st)).to_numpy() & RampTest.column(acts, "ramp_top_w").notna().to_numpy()
        if ramp.any():
            acts.loc[ramp, list(COLUMNS)] = np.c_[np.full(ramp.sum(), float(cls.RAMP)), acts.loc[ramp, "ramp_min"] * 60,
                                                  acts.loc[ramp, ["ramp_top_w", "ramp_max_hr"]]]
        rows = np.flatnonzero(sid.isin(planned).to_numpy() & ~ramp)
        streams = streamstore.read_many(proj.processed, list(sid.iloc[rows]), "ride") if rows.size else {}
        for i in rows:                                       # one every week or two
            z, f = streams.get(sid.iloc[i]), proj.path("strava") / str(acts.iloc[i].get("filename") or "")
            if not z or not f.is_file():
                continue
            try:
                laps = read_messages(f, [MESG_LAP]).get(MESG_LAP, [])
            except (FitError, OSError):
                continue
            e = cls.from_ride(laps, float(z["start"]), st.workout(planned[sid.iloc[i]]), z["power"], z["heart_rate"])
            if e is not None:
                acts.loc[acts.index[i], list(COLUMNS)] = [e.planned_s, e.seconds, e.watts, e.hr]
        progress(f"known all-out efforts: {int(acts['maximal_w'].notna().sum())} from the plan")
        return acts

    @classmethod
    def planned_rides(cls, st) -> dict[str, str]:
        """ride id -> plan day of every ride of a session with an all-out step (PlanState `st`)"""
        from ..planning.workouts import ALL_OUT_NAME
        return {str(rid): k for k, p in st["planned"].items()
                if (p.get("type") == "test" or str(p.get("title") or "").startswith(ALL_OUT_NAME))
                and p.get("status") not in cls.MISSED
                and (rid := p.get("ride") or (p.get("compliance") or {}).get("ride"))}


class EffortVerdict:
    """The verdict on each known all-out effort (COLUMNS of `acts`), like against like: ramps with ramps, a length with
    that length. Each gap - log power over the model's, peak heart rate less your maximum then - is judged against
    what your earlier efforts of the kind showed: your own offset ~ N(the kind's default, *_BETWEEN), each effort
    N(offset, *_WITHIN) around it. So a first effort meets a wide range, one of many your own narrow one. LOW: under
    the lowest 1 in 10. The spreads are the codebase's, for every rider.

    A peak near your maximum needs no history; to call one low takes MIN_EARLIER of the kind, else heart rate has no
    say. Efforts far below the model (MIN_SHARE: not tried, or another lap) get no verdict."""
    LOW = -1.28                                       # SDs: 1 in 10
    POWER_BETWEEN, POWER_WITHIN = 0.05, 0.04          # log power
    HR_BETWEEN, HR_WITHIN = 4.0, 4.0                  # bpm
    HR_DEFAULT = -5.0                                 # peak less maximum heart rate, all-out for minutes ...
    HR_DEFAULTS = {60: -10.0, 180: -7.0}              # ... and shorter: heart rate has no time to get there
    MIN_EARLIER = 2
    MIN_SHARE = 0.75
    MIN_HR_S = 150                                    # stopped sooner (of a longer effort): heart rate had no time
    SPIKE_BPM = 8.0                                   # above your maximum: a sensor's spike
    STATE_DAYS = 7                                    # the model's day this near the ride's, at most
    NAMES = {0: "ramp test", 60: "1-min effort", 180: "3-min effort", 300: "5-min effort", 1200: "20-min test"}
    WORDS = {("ok", "ok"): ("As expected", "Power and heart rate both came up: no sign of lasting fatigue here."),
             ("ok", ""): ("As expected", "Your power was there."),
             ("ok", "low"): ("As expected", "Your power was there, so a lower heart rate than usual is nothing to "
                                            "worry about: it often comes with fitness, cool air or good hydration."),
             ("low", "low"): ("Below expected", "Power and heart rate both stayed down. That can be fatigue, or an "
                                                "effort that wasn't quite all-out. How did it feel?"),
             ("low", "ok"): ("Below expected", "Your heart rate came up as usual but the power didn't: less fitness "
                                               "than the model thinks, heat, illness or tiredness can all do that."),
             ("low", ""): ("Below expected", "Heart rate can't say why yet.")}
    # stopped early, power fine for the time ridden, heart rate not at its usual peak
    STOPPED = ("Stopped early", "The power was normal for the time you rode, but nothing shows you were at your limit "
                                "when you stopped, so this one says little about your form.")

    def __init__(self, states: pd.DataFrame | None, acts: pd.DataFrame, max_hr: float | None):
        """states: the physio model's daily states; max_hr: your maximum heart rate (used where rides don't show it)"""
        self.efforts = self.table(states, acts, max_hr)

    @classmethod
    def table(cls, states, acts: pd.DataFrame, max_hr: float | None) -> pd.DataFrame:
        """the efforts, oldest first: id, date, planned_s, s, w, hr, expected (W), power (log share), max_hr, gap"""
        if states is None or not len(states) or not set(COLUMNS) <= set(acts):
            return pd.DataFrame()
        a = acts[acts["maximal_w"].gt(0) & acts["maximal_s"].gt(0)]
        if "power_ignored" in a:
            a = a[a["power_ignored"].fillna("").astype(str).eq("")]
        if a.empty:
            return pd.DataFrame()
        e = pd.DataFrame({"id": a["id"].astype(str).str.replace(r"\.0$", "", regex=True),
                          "date": pd.to_datetime(a["date"]).dt.normalize(),
                          **{c.removeprefix("maximal_"): a[c].astype(float) for c in COLUMNS},
                          "ftp": a["ftp"].astype(float)})
        s = states.dropna(subset=["cp"])
        at = s.index.get_indexer(e["date"], method="nearest", tolerance=pd.Timedelta(days=cls.STATE_DAYS))
        e = e.assign(expected=np.where(at >= 0, cls.expected(e, s.iloc[np.maximum(at, 0)]), np.nan),
                     max_hr=(EffortHeartRate.max_hr_then(acts, max_hr).reindex(e.index) if max_hr else np.nan))
        e["power"] = np.log(e["w"] / e["expected"])
        gap = e["hr"] - e["max_hr"]
        short = (e["s"] < cls.MIN_HR_S) & (e["planned_s"] > cls.MIN_HR_S)
        e["gap"] = gap.where((gap <= cls.SPIKE_BPM) & ~short)
        return e[e["power"] >= np.log(cls.MIN_SHARE)].sort_values("date", kind="stable").reset_index(drop=True)

    @staticmethod
    def expected(e: pd.DataFrame, s: pd.DataFrame) -> np.ndarray:
        """the model's all-out power that day, with that day's fatigue (W): the curve at the length ridden; a ramp's top
        where its work above CP has used up W': CP + sqrt(2 W' x its rise in W/s) (Morton 1994, Ergonomics 37:1507)"""
        from ..physio import PowerCurve
        from ..planning.workouts import RAMP_STEPS
        cp, wp, pmax, fade = (s[c].to_numpy(float) for c in ("cp", "w_prime", "pmax", "fade"))
        rise = (RAMP_STEPS[1] - RAMP_STEPS[0]) * e["ftp"].to_numpy(float) / 120
        curve = np.asarray(PowerCurve.power(e["s"].to_numpy(float), cp, wp, pmax, fade))
        form = s["form"].fillna(1.0).to_numpy(float) if "form" in s else 1.0
        return np.where(e["planned_s"].eq(MaximalEffort.RAMP), cp + np.sqrt(2 * wp * rise), curve) * form

    @staticmethod
    def off(value: float, earlier: np.ndarray, default: float, between: float, within: float) -> float:
        """how far `value` lies from what `earlier` efforts lead to expect, in SDs"""
        weight = earlier.size / within ** 2
        var = 1 / (1 / between ** 2 + weight)
        mean = var * (default / between ** 2 + (earlier.mean() * weight if earlier.size else 0.0))
        return float((value - mean) / np.sqrt(var + within ** 2))

    def of(self, ride: str) -> dict | None:
        """the ride page's verdict on ride id `ride`; None when it has no effort to judge"""
        if self.efforts.empty or not self.efforts["id"].eq(ride).any():
            return None
        x = self.efforts[self.efforts["id"].eq(ride)].iloc[0]
        kind = int(x["planned_s"])
        before = self.efforts[self.efforts["planned_s"].eq(kind) & (self.efforts["date"] < x["date"])]
        power = "low" if self.off(x["power"], before["power"].to_numpy(float), 0.0,
                                  self.POWER_BETWEEN, self.POWER_WITHIN) < self.LOW else "ok"
        gaps = before["gap"].dropna().to_numpy(float)
        hr = self.heart_rate(x["gap"], gaps, self.HR_DEFAULTS.get(kind, self.HR_DEFAULT))
        head, why = self.WORDS[power, hr]
        early = kind != MaximalEffort.RAMP and x["s"] < kind - MaximalEffort.SLACK_S
        if early and power == "ok" and hr != "ok":
            head, why = self.STOPPED
        return {"name": self.NAMES.get(kind, "all-out effort"), "ramp": kind == MaximalEffort.RAMP, "power": power,
                "hr": hr, "head": head, "why": why, "s": round(x["s"]), "planned_s": kind, "stopped_early": bool(early),
                "w": round(x["w"]), "expected_w": round(x["expected"]), "pct": round(100 * float(np.exp(x["power"]))),
                "peak_hr": None if np.isnan(x["hr"]) else round(x["hr"]),
                "max_hr": None if np.isnan(x["max_hr"]) else round(x["max_hr"]),
                "earlier": [{"id": r.id, "date": str(r.date.date()), "s": round(r.s), "w": round(r.w),
                             "pct": round(100 * float(np.exp(r.power))), "hr": None if np.isnan(r.hr) else round(r.hr)}
                            for r in before.iloc[::-1].head(6).itertuples()]}

    def all_clear(self) -> list[pd.Timestamp]:
        """the days of efforts with power and heart rate both there: evidence against being worn out"""
        if self.efforts.empty:
            return []
        verdicts = [self.of(i) for i in self.efforts["id"]]                  # (a handful a year)
        return [d for d, v in zip(self.efforts["date"], verdicts) if v["power"] == v["hr"] == "ok"]

    @classmethod
    def heart_rate(cls, gap: float, earlier: np.ndarray, default: float) -> str:
        """"ok" (near your maximum, or your usual for the kind), "low", or "" when it can't be told"""
        if np.isnan(gap):
            return ""
        if gap >= default:
            return "ok"
        if earlier.size < cls.MIN_EARLIER:
            return ""
        return "low" if cls.off(gap, earlier, default, cls.HR_BETWEEN, cls.HR_WITHIN) < cls.LOW else "ok"
