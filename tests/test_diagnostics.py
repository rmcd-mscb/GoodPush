"""Settings > Diagnostics (app/diagnostics.py): the facts, what may be shared, the log viewer's limits, the app log,
and the page's wiring."""
import io
import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pandas as pd

from goodpush.app.diagnostics import AppLog, AppLogStream, Diagnostics
from goodpush.config import init_project, load_project
from goodpush.physio.model import VERSION

STATIC = Path(__file__).parents[1] / "src" / "goodpush" / "app" / "static"


def project(tmp_path: Path):
    init_project(tmp_path / "rider")
    return load_project(tmp_path / "rider")


def facts(report: dict) -> dict:
    return {g["id"]: {f["label"]: f for f in g["facts"]} for g in report["groups"]}


def test_the_report_has_versions_model_athletes_and_folders(tmp_path: Path):
    from goodpush import __version__
    proj = project(tmp_path)
    rep = Diagnostics(proj, {"name": "Updating plan", "running": False, "ok": True}, peers=2).report()
    f = facts(rep)
    assert f["app"]["GoodPush"]["value"] == __version__
    assert f["app"]["Last job"]["value"] == "Updating plan (finished)"
    assert f["model"]["Model version (this app runs)"]["value"] == f"v{VERSION}"
    assert f["model"]["Last fit"]["value"] == "none yet"            # a new rider: nothing fitted yet
    assert f["athletes"]["Athletes on this computer"]["value"] == "0"
    assert f["athletes"]["Paired computers"]["value"] == "2"
    assert f["data"]["Activities"]["value"] == "0"
    assert {x["folder"] for x in f["folders"].values()} == {"athlete", "logs", "app_logs", "machine"}
    assert all(x["private"] for x in f["folders"].values())
    assert {"numpy", "pandas", "truststore"} <= set(f["packages"])
    assert f["app"]["HTTPS certificates"]["value"].startswith("this computer's own")
    # the model page's fit, when there is one: its version and days, a stale one said so
    (proj.processed / "physio_diagnostics.json").write_text(json.dumps(
        {"version": VERSION - 1, "day": "2026-01-31", "draws_day": ""}), encoding="utf-8")
    m = facts(Diagnostics(proj).report())["model"]
    assert m["Model version (last fit)"]["value"].endswith("refits on the next update")
    assert m["Last fit's data up to"]["value"] == "2026-01-31"
    assert m["Climb review"]["value"].startswith("not yet")
    assert m["Known all-out efforts (with heart rate)"]["value"].startswith("not yet")
    pd.DataFrame({"date": pd.to_datetime(["2026-01-05", "2026-01-20", "2026-01-30"]), "maximal_planned_s": [0, 300, None],
                  "maximal_s": [1300, 300, None], "maximal_w": [280.0, 310.0, None], "maximal_hr": [185.0, None, None]}
                 ).to_parquet(proj.processed / "activities.parquet")
    m = facts(Diagnostics(proj).report())["model"]
    assert m["Known all-out efforts (with heart rate)"]["value"] == "2 (1), last 2026-01-20"
    # the load trend and the climb review, once an update has made them
    proj.reports.mkdir(parents=True, exist_ok=True)
    (proj.reports / "results.json").write_text(json.dumps(
        {"load_stretches": [{"kind": "climb"}, {"kind": "plateau"}, {"kind": "fall"}, {"kind": "climb"}],
         "climb_review": {"climbs": [{}, {}], "tests": [{"q": 0.05}, {"q": 0.4}, {"q": None}]},
         "fall_review": {"falls": [{"unplanned": 1.0}, {"unplanned": 0.0}, {}], "tests": [{"q": 0.5}]},
         "plateau_review": {"holds": [{"verdict": "rising"}, {"verdict": "sliding"}, {"verdict": "unknown"}]}}),
        encoding="utf-8")
    m = facts(Diagnostics(proj).report())["model"]
    assert m["Load trend (climbs / holds / falls)"]["value"] == "2 / 1 / 1"
    assert m["Climb review"]["value"] == "2 climbs, 3 comparisons, 1 findings"
    assert m["Fall review"]["value"] == "3 falls (1 unplanned), 1 comparisons, 0 findings"
    assert m["Plateau review (rising / holding / sliding)"]["value"] == "1 / 0 / 1 of 3 holds"
    assert m["Slump (a decline over weeks)"]["value"] == "no plan yet"
    (proj.reports / "plan").mkdir()
    plan = {"generated": "2026-12-11T07:00", "readiness": {"status": "amber", "slump": {
        "on": True, "lifted": False, "since": "2026-12-05", "signs": ["HRV ...", "sleep ..."], "test_hold_days": 14,
        "restart_days": 21, "hold_days": 21}}}
    (proj.reports / "plan" / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    m = facts(Diagnostics(proj).report())["model"]
    assert m["Slump (a decline over weeks)"]["value"] == ("on since 2026-12-05, 2 signs; tests and all-out efforts "
                                                         "wait 14 days, gentle restart 21 days, hours held 21 days")
    plan["readiness"]["slump"] |= {"cause": "riding_less", "ask": False, "answer": "busy"}
    (proj.reports / "plan" / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    m = facts(Diagnostics(proj).report())["model"]
    assert "2 signs, riding too little (your answer); tests" in m["Slump (a decline over weeks)"]["value"]
    plan["readiness"]["slump"] = {"on": False, "lifted": False, "watch": True, "since": "2026-11-30",
                                  "signs": ["HRV ...", "sleep ..."], "hold_days": 7}
    (proj.reports / "plan" / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    m = facts(Diagnostics(proj).report())["model"]
    assert m["Slump (a decline over weeks)"]["value"] == "watch since 2026-11-30, 2 signs; hours held 7 days"
    assert m["Plateau (fitness not rising at a held load)"]["value"] == "none (plan of 2026-12-11)"
    plan["readiness"]["plateau"] = {"since": "2026-12-02", "recovery_week": "2026-12-07", "stale": "threshold",
                                    "fresh": "vo2max", "fit_per_week": -0.12}
    (proj.reports / "plan" / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    m = facts(Diagnostics(proj).report())["model"]
    assert m["Plateau (fitness not rising at a held load)"]["value"] == ("since 2026-12-02 (fitness -0.1 % a week); "
                                                                       "recovery week from 2026-12-07, then "
                                                                       "threshold -> vo2max")


def test_what_may_be_shared_leaves_out_folders_and_names(tmp_path: Path):
    proj = project(tmp_path)
    d = Diagnostics(proj, port=8765)
    text = d.shareable_text()
    assert "GoodPush" in text and f"v{VERSION}" in text
    assert str(tmp_path) not in text and str(Path.home()) not in text     # no folder of this computer
    assert "Shown now" not in text and "Port" not in text
    assert d.shareable()["Folders"] == {}                                # its group stays, empty


def test_a_broken_group_shows_its_error_and_the_rest_still_shows(tmp_path: Path, monkeypatch):
    proj = project(tmp_path)
    monkeypatch.setattr(Diagnostics, "sources", lambda self: 1 / 0)
    f = facts(Diagnostics(proj).report())
    assert "ZeroDivisionError" in f["sources"]["Couldn't read"]["value"]
    assert "GoodPush" in f["app"]


def test_the_log_viewer_reads_listed_logs_only_and_their_end(tmp_path: Path, monkeypatch):
    proj = project(tmp_path)
    (proj.logs / "physio_2026-01-01_0800.log").write_text("\n".join(f"line {i}" for i in range(1000)), encoding="utf-8")
    (proj.root / "secret.txt").write_text("no", encoding="utf-8")
    d = Diagnostics(proj)
    assert [x["name"] for x in d.logs()] == ["physio_2026-01-01_0800.log"]
    t = d.tail("run", "physio_2026-01-01_0800.log", 10)
    assert t["text"].splitlines() == [f"line {i}" for i in range(990, 1000)] and t["cut"]
    for where, name in (("run", "../secret.txt"), ("run", "secret.txt"), ("app", "physio_2026-01-01_0800.log")):
        try:
            d.tail(where, name)
            raise AssertionError(f"{name} served")
        except KeyError:
            pass
    monkeypatch.setattr(Diagnostics, "LOG_BYTES", 100)                 # a long log: its end only, no cut line
    t = d.tail("run", "physio_2026-01-01_0800.log", 5000)
    assert t["text"].splitlines()[-1] == "line 999" and len(t["text"]) <= 100


def test_the_app_log_stamps_lines_keeps_the_run_before_and_starts_again_when_full(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(AppLog, "folder", staticmethod(lambda: tmp_path))
    (tmp_path / AppLog.NAME).write_text("the run before\n", encoding="utf-8")
    monkeypatch.setattr(AppLog, "file", AppLog.open_new())
    monkeypatch.setattr(AppLog, "at_line_start", True)
    try:
        out = AppLogStream(io.StringIO())
        out.write("job started: x\npart")
        out.write("ly\n")
        assert out.stream.getvalue() == "job started: x\npartly\n"          # the terminal sees it as it was
        AppLog.file.flush()
        lines = (tmp_path / AppLog.NAME).read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2 and lines[0].endswith(" job started: x") and lines[1].endswith(" partly")
        assert lines[1][2] == ":" and not lines[1].startswith("partly")
        assert (tmp_path / AppLog.PREVIOUS).read_text(encoding="utf-8") == "the run before\n"
        assert AppLogStream(None).write("installed app: no terminal\n")    # stdout is None there
        monkeypatch.setattr(AppLog, "MAX_BYTES", 10)
        out.write("this line is longer than ten bytes\n")
        AppLog.file.flush()
        now = (tmp_path / AppLog.NAME).read_text(encoding="utf-8")       # started again from the top, in place
        assert "was full" in now and "longer than ten" not in now
        assert (tmp_path / AppLog.PREVIOUS).read_text(encoding="utf-8") == "the run before\n"   # still kept
    finally:
        if AppLog.file is not None:
            AppLog.file.close()


class BrokenFile:
    """a log file that can't be written (the disk full, the file gone)"""
    closed = False

    def write(self, text):
        raise OSError("no space left on device")

    def close(self):
        self.closed = True


def test_an_app_log_that_cant_be_written_never_fails_a_print(monkeypatch):
    """an error writing app.log must not reach print() (a job printing would fail): the log stops for this run,
    and the terminal keeps the output."""
    monkeypatch.setattr(AppLog, "file", BrokenFile())
    out = AppLogStream(io.StringIO())
    out.write("job started: x\n")
    assert out.stream.getvalue() == "job started: x\n" and AppLog.file is None
    out.write("job finished: x\n")                                   # and later prints go on as before
    assert out.stream.getvalue().endswith("job finished: x\n")


def test_the_folder_size_is_added_up_at_most_every_ten_minutes(tmp_path: Path, monkeypatch):
    (tmp_path / "a.bin").write_bytes(b"x" * 2048)
    monkeypatch.setattr(Diagnostics, "sizes", {})
    assert Diagnostics.size(tmp_path) == "2.0 KB"
    (tmp_path / "b.bin").write_bytes(b"x" * 2048)
    assert Diagnostics.size(tmp_path) == "2.0 KB"                    # within SIZE_KEEP_S: the size from before
    monkeypatch.setattr(Diagnostics, "SIZE_KEEP_S", -1)
    assert Diagnostics.size(tmp_path) == "4.0 KB"


def post(base: str, body: dict) -> dict:
    req = urllib.request.Request(f"{base}/api/action", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "X-GoodPush": "1"})
    try:
        with urllib.request.urlopen(req) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return json.loads(e.read())


def test_the_server_serves_diagnostics_and_logs_and_reveals_only_known_places(tmp_path: Path, monkeypatch):
    from goodpush.app.server import make_handler
    from goodpush.io.strava import StravaUpload
    proj = project(tmp_path)
    (proj.logs / "ride_launch.log").write_text("ride window opened\n", encoding="utf-8")
    shown = []
    monkeypatch.setattr(StravaUpload, "reveal", staticmethod(shown.append))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(proj, None, lan=False, warm=False))
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    try:
        with urllib.request.urlopen(f"{base}/api/diagnostics") as r:
            rep = json.loads(r.read())
        assert {g["id"] for g in rep["groups"]} >= {"app", "model", "athletes", "data", "sources", "folders"}
        assert "## App" in rep["shareable_text"]
        with urllib.request.urlopen(f"{base}/api/log?where=run&name=ride_launch.log&lines=50") as r:
            assert json.loads(r.read())["text"] == "ride window opened"
        try:
            urllib.request.urlopen(f"{base}/api/log?where=run&name=..%2Fgoodpush.toml")
            raise AssertionError("another file served")
        except urllib.error.HTTPError as e:
            assert e.code == 404
        assert post(base, {"action": "reveal", "folder": "logs"}) == {"ok": True}
        assert post(base, {"action": "reveal", "where": "run", "name": "ride_launch.log"}) == {"ok": True}
        assert shown == [proj.logs, proj.logs / "ride_launch.log"]
        assert "error" in post(base, {"action": "reveal", "folder": "/etc"})
        assert "error" in post(base, {"action": "reveal", "where": "run", "name": "../goodpush.toml"})
        assert len(shown) == 2
    finally:
        srv.shutdown()


def test_the_page_has_the_section_and_its_card_loads_when_opened():
    settings = (STATIC / "js" / "pages" / "settings.js").read_text(encoding="utf-8")
    card = (STATIC / "js" / "diagnostics.js").read_text(encoding="utf-8")
    assert 'this.section("diagnostics", "Diagnostics"' in settings and 'diagnostics.wire($("#set-diagnostics"))' in settings
    assert '"/api/diagnostics"' in card and "/api/log?" in card and '"toggle"' in card
    assert "Copy for a bug report" in card and "shareable_text" in card
    help_ = (STATIC / "js" / "pages" / "help.js").read_text(encoding="utf-8")
    assert "#settings/diagnostics" in help_


def test_the_entry_points_start_the_app_log():
    src = Path(sys.modules["goodpush.app.diagnostics"].__file__).parents[1]
    assert "AppLog.start()" in (src / "launcher.py").read_text(encoding="utf-8")
    assert "AppLog.start()" in (src / "cli.py").read_text(encoding="utf-8")


def test_sources_say_whether_rides_come_from_intervals_icu_and_how_the_last_update_went(tmp_path: Path, monkeypatch):
    from goodpush.app.tomledit import set_values
    from goodpush.sync import write_secret
    from goodpush.sync.intervals_icu import IcuPull, IntervalsIcu
    monkeypatch.setenv("GOODPUSH_SECRETS", str(tmp_path / "secrets"))
    proj = project(tmp_path)
    assert facts(Diagnostics(proj).report())["sources"]["intervals.icu rides and mornings"]["value"] == "off"
    write_secret(IntervalsIcu.KEY_FILE, {"key": "k" * 20})
    set_values(proj.root / "goodpush.toml", "intervals_icu", {"pull": True})
    proj = load_project(proj.root)
    assert facts(Diagnostics(proj).report())["sources"]["intervals.icu rides and mornings"]["value"] == "on, not updated yet"
    write_secret(IcuPull.PULL_FILE, {"at": "2026-11-22T08:00:00", "total": 300, "files": 2, "days": 3,
                                     "strava_only": 4, "stopped": "slow down"})
    s = facts(Diagnostics(proj).report())["sources"]
    assert s["intervals.icu rides and mornings"]["value"] == "on, last update 2026-11-22 08:00, stopped early"
    assert s["intervals.icu activities"]["value"].startswith("300 in all")
    assert s["intervals.icu: from Strava (not passed on)"]["value"] == "4"
    assert s["intervals.icu last stop"]["value"] == "slow down"
