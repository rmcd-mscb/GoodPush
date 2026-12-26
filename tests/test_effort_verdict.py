"""How a known all-out effort went (models.effort_verdict): where it is in the ride, and the verdict on power and peak
heart rate for made-up riders of different sizes and maximum heart rates."""
import numpy as np
import pandas as pd
import pytest

from goodpush.io.fit import FIT_EPOCH_OFFSET
from goodpush.models.effort_verdict import EffortVerdict, MaximalEffort
from goodpush.planning.workouts import ALL_OUT_NAME, WorkoutLibrary as WL

DAY = pd.Timestamp("2026-03-02")
START = 1_790_000_000.0
RIDERS = [(160.0, 9000.0, 600.0, 172.0), (240.0, 16000.0, 950.0, 190.0), (380.0, 24000.0, 1400.0, 205.0)]


def ridden(w, seconds: int, watts: float, easy: float = 110.0):
    """laps, power, heart rate and the effort's first second of `w`, its all-out step held `seconds` then ridden easy"""
    plan = w.expanded()
    n = np.array([round(s.minutes * 60) for s in plan])
    t0 = np.r_[0, np.cumsum(n)[:-1]]
    i = next(i for i, s in enumerate(plan) if s.name.startswith(ALL_OUT_NAME))
    p, a = np.full(int(n.sum()), easy), int(t0[i])
    p[a:a + seconds] = watts
    hr = np.full(p.size, 120.0)
    hr[a:a + seconds] = np.linspace(120, 185, seconds)
    hr[a + seconds:a + seconds + 10] = 185.0                               # it doesn't drop the moment you stop
    laps = [{2: int(START + s - FIT_EPOCH_OFFSET), 8: int(m * 1000), 71: j} for j, (s, m) in enumerate(zip(t0, n))]
    return laps, p, hr, a


@pytest.mark.parametrize("w, planned", [(WL.ftp_test(DAY), 1200),
                                        (WL.max_effort(WL.intervals(DAY, "vo2max", 3), 300), 300),
                                        (WL.max_effort(WL.intervals(DAY, "vo2max", 3), 60), 60)])
@pytest.mark.parametrize("share", [1.0, 0.7, 0.45])
def test_an_effort_ends_where_the_power_did(w, planned, share):
    """the lap runs on after a rider stops: the easy rest of it is no part of the effort"""
    laps, p, hr, _ = ridden(w, round(planned * share), 300.0)
    e = MaximalEffort.from_ride(laps, START, w, p, hr)
    assert e.planned_s == planned and abs(e.seconds - planned * share) <= 2
    assert e.watts == pytest.approx(300.0, rel=0.01) and e.hr == pytest.approx(185, abs=2)


def test_a_harder_effort_later_in_the_lap_and_gaps_in_heart_rate():
    w = WL.ftp_test(DAY)
    laps, p, hr, a = ridden(w, 600, 240.0)
    p[a + 900:a + 990] = 340.0                                             # another go, after five easy minutes
    e = MaximalEffort.from_ride(laps, START, w, p, hr)
    assert abs(e.seconds - 600) <= 2 and e.watts == pytest.approx(240.0, rel=0.01)
    hr[a + 100:a + 300] = np.nan                                           # the strap dropped out
    assert np.isnan(MaximalEffort.from_ride(laps, START, w, p, hr).hr)
    assert MaximalEffort.from_ride(laps, START, w, np.zeros_like(p), hr) is None
    assert MaximalEffort.from_ride([x for x in laps if x[71] != 8], START, w, p, hr) is None
    assert MaximalEffort.from_ride(laps, START, WL.easy(DAY, "endurance", 60), p, hr) is None


def verdict(efforts: list[tuple], rider: tuple = RIDERS[1]) -> dict | None:
    """the last effort's verdict; efforts: (planned_s, seconds, share of the model's power, bpm under maximum)"""
    cp, wp, pmax, top = rider
    days = pd.date_range(DAY, periods=30 * len(efforts))
    states = pd.DataFrame({"cp": cp, "w_prime": wp, "pmax": pmax, "fade": 0.08, "form": 0.98}, index=days)
    n = len(efforts)
    acts = pd.DataFrame({"id": [str(i) for i in range(n)], "date": days[::30][:n], "ftp": cp * 0.95, "max_hr": top,
                         "maximal_planned_s": [float(e[0]) for e in efforts],
                         "maximal_s": [float(e[1]) for e in efforts],
                         "maximal_w": 1.0, "maximal_hr": [top - e[3] for e in efforts], "power_ignored": ""})
    e = acts.rename(columns=lambda c: c.removeprefix("maximal_"))
    acts["maximal_w"] = EffortVerdict.expected(e, states.iloc[::30][:n]) * [x[2] for x in efforts]
    return EffortVerdict(states, acts, top).of(str(n - 1))


@pytest.mark.parametrize("rider", RIDERS)
@pytest.mark.parametrize("kind", [0, 60, 180, 300, 1200])
def test_the_four_answers_for_any_rider(rider, kind):
    s = kind or 1300
    usual = [(kind, s, 1.0, 9), (kind, s, 1.0, 10), (kind, s, 1.0, 9), (kind, s, 1.0, 10)]
    seen = {(p, h): verdict(usual + [(kind, s, w, g)], rider) for p, w in (("ok", 1.0), ("low", 0.85))
            for h, g in (("ok", 10), ("low", 21))}
    assert all((v["power"], v["hr"]) == k for k, v in seen.items())
    assert "fatigue" in seen["low", "low"]["why"] and "quite all-out" in seen["low", "low"]["why"]
    assert "nothing to worry" in seen["ok", "low"]["why"] and seen["ok", "ok"]["head"] == "As expected"


def test_heart_rate_has_no_say_without_enough_to_compare():
    assert verdict([(300, 300, 1.0, 1)])["hr"] == "ok"                          # near the maximum: needs no history
    assert verdict([(300, 300, 0.85, 20)])["hr"] == ""                          # low, but against what?
    assert verdict([(0, 1300, 1.0, 5), (0, 1300, 1.0, 5), (300, 300, 0.85, 20)])["hr"] == ""    # ramps don't count
    assert verdict([(300, 300, 1.0, 5), (300, 300, 1.0, 5), (300, 300, 0.85, 20)])["hr"] == "low"
    assert verdict([(300, 300, 1.0, 5), (300, 300, 1.0, 5), (300, 90, 1.0, 40)])["hr"] == ""      # stopped at 1:30
    assert verdict([(300, 300, 1.0, -15)])["hr"] == ""                          # a sensor's spike


def test_a_rider_s_own_usual_is_learned():
    """a rider whose ramps always end 14 under the maximum, at 92 % of the model's top: usual for them"""
    v = verdict([(0, 1300, 0.92, 14)] * 5)
    assert (v["power"], v["hr"]) == ("ok", "ok") and len(v["earlier"]) == 4


def test_stopped_early_and_not_an_effort_at_all():
    v = verdict([(1200, 600, 0.97, 9)])
    assert v["stopped_early"] and v["head"] == "Stopped early" and "says little" in v["why"]
    assert verdict([(300, 220, 1.02, 0)])["head"] == "As expected"               # to the limit, if not to the end
    assert verdict([(300, 300, 0.5, 40)]) is None                               # another lap, or never tried


def test_few_false_alarms_over_many_made_up_riders():
    """riders with their own offsets, drawn as the rule assumes: about 1 in 10 normal efforts read low on power, about
    1 in 100 on both; most truly flat ones (-15 % power) are caught"""
    rng = np.random.default_rng(3)
    V, n = EffortVerdict, 2000
    own = rng.normal(0, V.POWER_BETWEEN, n), rng.normal(V.HR_DEFAULT, V.HR_BETWEEN, n)
    p = own[0][:, None] + rng.normal(0, V.POWER_WITHIN, (n, 5))
    h = own[1][:, None] + rng.normal(0, V.HR_WITHIN, (n, 5))
    z = np.array([V.off(a[4], a[:4], 0.0, V.POWER_BETWEEN, V.POWER_WITHIN) for a in p])
    low = np.array([V.heart_rate(a[4], a[:4], V.HR_DEFAULT) == "low" for a in h])
    assert 0.07 < (z < V.LOW).mean() < 0.13 and ((z < V.LOW) & low).mean() < 0.02
    flat = np.array([V.off(a[4] + np.log(0.85), a[:4], 0.0, V.POWER_BETWEEN, V.POWER_WITHIN) for a in p])
    assert (flat < V.LOW).mean() > 0.9


def test_the_days_an_effort_was_all_there():
    acts_states = [(300, 300, 1.0, 1), (300, 300, 0.85, 1), (300, 300, 1.0, 40)]
    days = pd.date_range(DAY, periods=3, freq="30D")
    states = pd.DataFrame({"cp": 240.0, "w_prime": 16000.0, "pmax": 950.0, "fade": 0.08, "form": 1.0}, index=days)
    acts = pd.DataFrame([{"id": str(i), "date": d, "ftp": 230.0, "max_hr": 190.0, "maximal_planned_s": float(k),
                          "maximal_s": float(s), "maximal_w": share * 304.0, "maximal_hr": 190.0 - gap}
                         for i, (d, (k, s, share, gap)) in enumerate(zip(days, acts_states))])
    assert EffortVerdict(states, acts, 190.0).all_clear() == [days[0]]          # low power; no heart rate to go by


def test_no_model_or_columns_no_verdict():
    acts = pd.DataFrame({"id": ["1"], "date": [DAY]})
    assert EffortVerdict(None, acts, 190.0).of("1") is None
    assert EffortVerdict(pd.DataFrame({"cp": [200.0]}, index=[DAY]), acts, 190.0).of("1") is None
