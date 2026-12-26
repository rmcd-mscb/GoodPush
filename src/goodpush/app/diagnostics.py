"""Settings > Diagnostics: what a rider or a developer looks at first when something is off. The app's and the
model's versions, the athletes on this computer, how much data there is, the sources, the folders and the logs
(AppLog's, and each run's in Project.logs), with the last lines of any of them.

Each fact says whether it may leave the computer: `private` ones (folders, names, sign-in dates) stay out of
`shareable()`, the starting point for an athlete's diagnostic export later. A new feature adds its facts here.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import threading
import time
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path

from ..folders import Folders


@dataclass
class Fact:
    """one line of Diagnostics: `value` as shown; `private`: never in shareable(); `folder`: a key of
    Diagnostics.folders() the page can show in Finder / Explorer."""
    label: str
    value: str
    private: bool = False
    folder: str = ""


class AppLog:
    """the app's own output (a job's start and end, what failed and its traceback) also into app.log in this
    computer's folder, not the athlete's: it covers every athlete the app showed. The installed app has no terminal,
    so without it that output was lost. Each line gets its time; the log of the run before is kept
    (app.previous.log), and a log past MAX_BYTES starts again from the top, in place (no rename: on Windows a file
    another program has open can't be renamed, and the run before stays kept). Writing it never fails a print: when
    the file can't be written, the output goes on to the terminal only. Only the entry points start it
    (launcher.main, `goodpush app`), never a test or a library import."""
    NAME = "app.log"
    PREVIOUS = "app.previous.log"
    MAX_BYTES = 5_000_000
    lock = threading.Lock()
    file = None
    at_line_start = True

    @staticmethod
    def folder() -> Path:
        return Folders.machine() / "logs"

    @classmethod
    def start(cls) -> Path | None:
        """stdout and stderr also into app.log from now on (once per process); None if it can't be written."""
        with cls.lock:
            if cls.file is not None:
                return cls.folder() / cls.NAME
            try:
                cls.folder().mkdir(parents=True, exist_ok=True)
                cls.file = cls.open_new()
            except OSError as e:
                print(f"goodpush: no app log ({e})", file=sys.stderr)
                return None
        sys.stdout, sys.stderr = AppLogStream(sys.stdout), AppLogStream(sys.stderr)
        print(f"goodpush {cls.version()} started; log: {cls.folder() / cls.NAME}")
        return cls.folder() / cls.NAME

    @classmethod
    def open_new(cls):
        """the last run's log becomes app.previous.log, and a new app.log is opened."""
        p = cls.folder() / cls.NAME
        if p.exists():
            os.replace(p, cls.folder() / cls.PREVIOUS)
        return open(p, "w", encoding="utf-8", buffering=1)

    @classmethod
    def write(cls, text: str) -> None:
        with cls.lock:
            if cls.file is None or cls.file.closed:
                return
            stamp = time.strftime("%H:%M:%S ")
            parts = text.split("\n")
            out = []
            for i, part in enumerate(parts):
                if part and cls.at_line_start:
                    part = stamp + part
                out.append(part)
                cls.at_line_start = i < len(parts) - 1 or (not part and cls.at_line_start)
            try:
                cls.file.write("\n".join(out))
                if cls.file.tell() > cls.MAX_BYTES:
                    cls.file.seek(0)
                    cls.file.truncate()
                    cls.file.write(f"{stamp}(app.log was full: this run's earlier lines are gone)\n")
                    cls.at_line_start = True
            except (OSError, ValueError):            # the disk full, the file gone: the terminal still has it
                cls.drop()

    @classmethod
    def drop(cls) -> None:
        """no more app.log for this run (called with the lock held)."""
        try:
            cls.file.close()
        except (OSError, ValueError):
            pass
        cls.file = None

    @staticmethod
    def version() -> str:
        from .. import __version__
        return __version__


class AppLogStream:
    """stdout or stderr as before (the terminal, or nothing for the installed app), and AppLog."""

    def __init__(self, stream):
        self.stream = stream if stream is not None else open(os.devnull, "w", encoding="utf-8")

    def write(self, text: str) -> int:
        AppLog.write(text)
        return self.stream.write(text)

    def flush(self) -> None:
        self.stream.flush()

    def __getattr__(self, name):                 # isatty, encoding, ...: the stream's
        return getattr(self.stream, name)


class Diagnostics:
    """the facts and logs for one athlete's project, as the app runs now."""
    PACKAGES = ("numpy", "pandas", "scipy", "jax", "numba", "pyarrow", "h5py", "garminconnect", "PySide6", "truststore")
    LOG_BYTES = 512_000            # a log's last half megabyte at most
    LOG_LINES = 400                # lines shown by default
    MAX_LINES = 5000
    RUN_LOGS = 40                  # the newest run logs listed
    STARTED = time.time()          # this process (the app run)

    def __init__(self, proj, jobs: dict | None = None, peers: int = 0, port: int = 0, lan: bool = False,
                 code_stale: bool = False):
        self.proj, self.jobs, self.peers, self.port, self.lan = proj, jobs or {}, peers, port, lan
        self.code_stale = code_stale

    @classmethod
    def of_app(cls, proj, jobs, hub, port: int, lan: bool) -> Diagnostics:
        """for the app's server: its jobs (server.Jobs), paired computers (server.PeerHub), port and code."""
        from .server import code_stale
        return cls(proj, jobs.status(), peers=len(hub.status().get("computers") or []), port=port, lan=lan,
                   code_stale=code_stale())

    # --- the facts ------------------------------------------------------------------------------------------
    def groups(self) -> list[dict]:
        out = []
        for gid, title, make in (("app", "App", self.app), ("model", "Model and analysis", self.model),
                                 ("athletes", "Athletes", self.athletes), ("data", "Data", self.data),
                                 ("sources", "Sources", self.sources), ("folders", "Folders", self.folder_facts),
                                 ("packages", "Libraries", self.packages)):
            try:
                facts = make()
            except Exception as e:  # noqa: BLE001 - one broken group mustn't hide the rest
                facts = [Fact("Couldn't read", f"{type(e).__name__}: {e}")]
            out.append({"id": gid, "title": title, "facts": [asdict(f) for f in facts]})
        return out

    def report(self) -> dict:
        return {"groups": self.groups(), "logs": self.logs(), "folders": {k: str(v) for k, v in self.folders().items()},
                "made": time.strftime("%Y-%m-%d %H:%M:%S")}

    def shareable(self) -> dict:
        """the facts that may leave this computer (no folders, names or sign-in details): what a rider can paste
        into a bug report now, and the start of the athlete diagnostic export."""
        return {g["title"]: {f["label"]: f["value"] for f in g["facts"] if not f["private"]} for g in self.groups()}

    def shareable_text(self) -> str:
        lines = []
        for title, facts in self.shareable().items():
            lines.append(f"## {title}")
            lines += [f"- {k}: {v}" for k, v in facts.items()]
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def app(self) -> list[Fact]:
        from .. import __version__
        installed = bool(getattr(sys, "frozen", False))
        mac = platform.mac_ver()[0]
        system = f"macOS {mac}" if mac else f"{platform.system()} {platform.release()}"
        job = self.jobs.get("name")
        state = ("running" if self.jobs.get("running") else "finished" if self.jobs.get("ok")
                 else "failed" if self.jobs.get("ok") is False else "")
        return [Fact("GoodPush", __version__),
                Fact("Running as", "the installed app" if installed else "from source (a development install)"),
                Fact("Updated since it started", "yes: restart it to run the new version" if self.code_stale else "no"),
                *self.update_facts(),
                Fact("Started", time.strftime("%Y-%m-%d %H:%M", time.localtime(self.STARTED))),
                Fact("Computer", f"{system} ({platform.machine()})"),
                Fact("Python", platform.python_version()),
                Fact("HTTPS certificates", self.tls()),
                Fact("Port", f"{self.port}" + (" (also on your network: --lan)" if self.lan else ""), private=True),
                Fact("Last job", f"{job} ({state})" if job else "none since it started")]

    @staticmethod
    def tls() -> str:
        """what the services' HTTPS is checked against (sync.TLS): a "certificate verify failed" starts here"""
        import truststore

        from ..sync import TLS
        return ("this computer's own (truststore)" if isinstance(TLS, truststore.SSLContext)
                else "Python's own (may be missing in the installed app)")

    def update_facts(self) -> list[Fact]:
        """the update check (UpdateCheck): the latest version it saw and when it last asked."""
        from .updates import UpdateCheck
        u = UpdateCheck().status(self.proj.cfg)
        if not u["on"]:
            return [Fact("Update check", "off ([updates] check)")]
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(u["checked"])) if u["checked"] else "not yet"
        latest = (u["latest"] + (" (newer: download it)" if u["newer"] else " (you have it)")) if u["latest"] else "unknown"
        return [Fact("Latest version", latest), Fact("Update check", f"on, last asked {when}")]

    def model(self) -> list[Fact]:
        from ..models.physio import PhysioDiagnostics, PhysioRun
        from ..physio.model import VERSION
        processed = self.proj.processed
        fit = self.read_json(processed / PhysioDiagnostics.FILE)
        res = self.read_json(self.proj.reports / "results.json")
        on_disk = PhysioRun.version_on_disk()
        facts = [Fact("Model version (this app runs)", f"v{VERSION}"),
                 Fact("Model version (code on disk)", f"v{on_disk}" + ("" if on_disk == VERSION else ": restart the app"))]
        if fit:
            v = fit.get("version")
            facts += [Fact("Model version (last fit)", f"v{v}" + ("" if v == VERSION else ": refits on the next update")),
                      Fact("Last fit's data up to", str(fit.get("day") or "–")),
                      Fact("Ranges (5–95 %) from", str(fit.get("draws_day") or "none yet: a full run on the Model page"))]
        else:
            facts.append(Fact("Last fit", "none yet"))
        facts += [Fact("Last analysis", str(res.get("generated") or "never")[:16].replace("T", " ")),
                  Fact("Last plan update", self.when(processed / "plan_state.json"))]
        st, cr = res.get("load_stretches"), res.get("climb_review")
        if st is not None:
            n = {k: sum(s.get("kind") == k for s in st) for k in ("climb", "plateau", "fall")}
            facts.append(Fact("Load trend (climbs / holds / falls)", f"{n['climb']} / {n['plateau']} / {n['fall']}"))
        if cr is not None:
            from ..models.climb_review import ClimbReview
            tests, q = cr.get("tests") or [], ClimbReview.Q_FINDING
            facts.append(Fact("Climb review", f"{len(cr.get('climbs') or [])} climbs, {len(tests)} comparisons, "
                                              f"{sum((t.get('q') or 1) < q for t in tests)} findings"))
        else:
            facts.append(Fact("Climb review", "not yet: runs with the next update"))
        fr = res.get("fall_review")
        if fr is not None:
            from ..models.climb_review import ClimbReview
            falls, tests = fr.get("falls") or [], fr.get("tests") or []
            facts.append(Fact("Fall review", f"{len(falls)} falls ({sum(bool(f.get('unplanned')) for f in falls)} "
                                             f"unplanned), {len(tests)} comparisons, "
                                             f"{sum((t.get('q') or 1) < ClimbReview.Q_FINDING for t in tests)} findings"))
        pr = res.get("plateau_review")
        if pr is not None:
            holds = pr.get("holds") or []
            v = {k: sum(h.get("verdict") == k for h in holds) for k in ("rising", "holding", "sliding")}
            facts.append(Fact("Plateau review (rising / holding / sliding)",
                              f"{v['rising']} / {v['holding']} / {v['sliding']} of {len(holds)} holds"))
        facts.append(Fact("Known all-out efforts (with heart rate)", self.all_out_efforts()))
        facts.append(Fact("Slump (a decline over weeks)", self.slump()))
        facts.append(Fact("Plateau (fitness not rising at a held load)", self.plateau()))
        return facts

    def all_out_efforts(self) -> str:
        """how many tests, ramps and all-out steps the last analysis found (models.effort_verdict), and the latest"""
        import pandas as pd

        from ..models.effort_verdict import COLUMNS
        try:
            e = pd.read_parquet(self.proj.processed / "activities.parquet", columns=["date", *COLUMNS])
        except (OSError, ValueError, KeyError):              # no analysis yet, or one from before they were read
            return "not yet: runs with the next update"
        e = e[e["maximal_w"].notna()]
        last = f", last {e['date'].max():%Y-%m-%d}" if len(e) else ""
        return f"{len(e)} ({int(e['maximal_hr'].notna().sum())})" + last

    def slump(self) -> str:
        """the last plan's slump (planning.readiness.Slump): on or lifted, its signs, how long tests wait and the
        gentle restart lasts"""
        plan = self.read_json(self.proj.reports / "plan" / "plan.json")
        if not plan:
            return "no plan yet"
        s = (plan.get("readiness") or {}).get("slump")
        if not s:
            return f"none (plan of {str(plan.get('generated') or '')[:10]})"
        n = len(s.get("signs") or [])
        signs = f"{n} sign{'s' if n != 1 else ''}"
        if s.get("watch"):
            return f"watch since {s['since']}, {signs}; hours held {s.get('hold_days', 0)} days"
        cause = {"worn_out": ", worn out", "riding_less": ", riding too little"}.get(s.get("cause"), "")
        cause += " (your answer)" if s.get("answer") else " (asked)" if s.get("ask") else ""
        state = f"lifted, since {s['since']}" if s.get("lifted") else f"on since {s['since']}, {signs}"
        return (f"{state}{cause}; tests and all-out efforts wait {s.get('test_hold_days', 0)} days, "
                f"gentle restart {s.get('restart_days', 0)} days, hours held {s.get('hold_days', 0)} days")

    def plateau(self) -> str:
        """the last plan's plateau answer (planning.readiness.Plateau): since when, its recovery week, the swap"""
        plan = self.read_json(self.proj.reports / "plan" / "plan.json")
        if not plan:
            return "no plan yet"
        p = (plan.get("readiness") or {}).get("plateau")
        if not p:
            return f"none (plan of {str(plan.get('generated') or '')[:10]})"
        swap = f"{p['stale']} -> {p['fresh']}" if p.get("fresh") else "no swap (no hard type through the hold)"
        return (f"since {p['since']} (fitness {p.get('fit_per_week', 0):+.1f} % a week); recovery week from "
                f"{p['recovery_week']}, then {swap}")

    def athletes(self) -> list[Fact]:
        from ..athletes import Athletes
        reg = Athletes()
        current = reg.name_of(self.proj.root) or ""
        return [Fact("Athletes on this computer", str(len(reg.folders))),
                Fact("Shown now", current or "the app's own folder (not registered)", private=True),
                Fact("Default", reg.default or "–", private=True),
                Fact("Paired computers", str(self.peers))]

    def data(self) -> list[Fact]:
        from ..io import store
        processed = self.proj.processed
        acts, daily = store.load(processed, "activities"), store.load(processed, "daily")
        facts = [Fact("Activities", str(0 if acts is None else len(acts)))]
        if acts is not None and len(acts) and "date" in acts:
            d = acts["date"].astype(str).str[:10]
            facts.append(Fact("First / last activity", f"{d.min()} / {d.max()}"))
        facts.append(Fact("Days of data", str(0 if daily is None else len(daily))))
        facts.append(Fact("Athlete folder size", self.size(self.proj.root)))
        return facts + self.backup_facts()

    def backup_facts(self) -> list[Fact]:
        """this computer's last backup of the athlete, and the backup they were restored from (backup.Backup)"""
        from ..backup import Backup
        rec = Backup.notes(self.proj.root)
        b, r = rec.get("backup"), rec.get("restored")
        facts = [Fact("Last backup", f"{b.get('at')}, {b.get('mb')} MB, {b.get('files')} files, "
                                     + ("sign-ins sealed" if b.get("sign_ins") else "without sign-ins")
                      if b else "none from this computer")]
        if b:
            facts.append(Fact("Last backup file", str(b.get("file") or "–"), private=True))
        if r:
            facts += [Fact("Restored here", f"{r.get('at')}, from a backup made {r.get('made')} by GoodPush "
                                            f"{r.get('goodpush')}"),
                      Fact("Restored from computer", str(r.get("machine") or "–"), private=True)]
        return facts

    def sources(self) -> list[Fact]:
        from ..sync import DataSource, garmin_api, incyclist
        from ..sync.google_health import GoogleHealth
        from ..sync.intervals_icu import IcuPull, IntervalsIcu
        g, i, gh = garmin_api.key_info(), IntervalsIcu.info(), GoogleHealth.info()
        last = (g.get("last_sync") or {}).get("at")
        inc = incyclist.status(self.proj.cfg)
        auto = (self.proj.cfg.get("garmin") or {}).get("auto_sync_hours") or 0
        return [Fact("Garmin", ("key set" + (f", last check {str(last)[:16].replace('T', ' ')}" if last else ", not checked yet"))
                     if g.get("configured") else "no key"),
                Fact("Bring in from", DataSource.label(self.proj.cfg) if DataSource.choice(self.proj.cfg)
                     else "nothing connected"),
                Fact("Garmin check by itself", f"every {auto} h" if auto else "off"),
                Fact("intervals.icu", "key set" if i.get("configured") else "no key"),
                *self.icu_pull(IcuPull.on(self.proj.cfg), i.get("last_pull") or {}),
                Fact("Fitbit (Google Health)", "connected" if gh.get("connected") else "not connected"),
                Fact("Incyclist", "writing the plan" if inc.get("sync") else "found, off" if inc.get("found") else "not found")]

    def icu_pull(self, on: bool, last: dict) -> list[Fact]:
        """bringing rides and mornings in from intervals.icu: on or off, and how the last update went"""
        if not on:
            return [Fact("intervals.icu rides and mornings", "off")]
        if not last:
            return [Fact("intervals.icu rides and mornings", "on, not updated yet")]
        at = str(last.get("at") or "")[:16].replace("T", " ")
        facts = [Fact("intervals.icu rides and mornings",
                      f"on, last update {at}" + (", stopped early" if last.get("stopped") else "")),
                 Fact("intervals.icu activities", f"{last.get('total', 0)} in all, {last.get('files', 0)} new file(s) "
                      f"last time, {last.get('days', 0)} day(s) of sleep / HRV")]
        if last.get("strava_only"):
            facts.append(Fact("intervals.icu: from Strava (not passed on)", str(last["strava_only"])))
        if last.get("stopped"):
            facts.append(Fact("intervals.icu last stop", str(last["stopped"])))
        return facts

    def folders(self) -> dict[str, Path]:
        """the folders the page names and can open: key -> path."""
        return {"athlete": self.proj.root, "logs": self.proj.logs, "app_logs": AppLog.folder(),
                "machine": Folders.machine()}

    def folder_facts(self) -> list[Fact]:
        names = {"athlete": "Athlete folder", "logs": "Run logs (this athlete, this computer)",
                 "app_logs": "App log", "machine": "This computer's goodpush folder (sign-ins, athletes)"}
        return [Fact(names[k], str(p), private=True, folder=k) for k, p in self.folders().items()]

    def packages(self) -> list[Fact]:
        out = []
        for name in self.PACKAGES:
            try:
                out.append(Fact(name, metadata.version(name)))
            except metadata.PackageNotFoundError:
                out.append(Fact(name, "not installed"))
        return out

    # --- the logs -------------------------------------------------------------------------------------------
    def logs(self) -> list[dict]:
        """the app log (now and the run before) and the newest run logs, newest first within each."""
        out = []
        app = AppLog.folder()
        for n in (AppLog.NAME, AppLog.PREVIOUS):
            if (app / n).is_file():
                out.append(self.log_entry("app", app / n))
        runs = sorted((p for p in self.proj.logs.glob("*.log") if p.is_file()), key=lambda p: p.stat().st_mtime,
                      reverse=True)
        out += [self.log_entry("run", p) for p in runs[:self.RUN_LOGS]]
        return out

    @staticmethod
    def log_entry(where: str, p: Path) -> dict:
        st = p.stat()
        return {"where": where, "name": p.name, "size": st.st_size,
                "modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime))}

    def log_path(self, where: str, name: str) -> Path:
        """a listed log only (no other file, no path): KeyError otherwise."""
        for e in self.logs():
            if e["where"] == where and e["name"] == name:
                return (AppLog.folder() if where == "app" else self.proj.logs) / name
        raise KeyError(f"no log {name!r}")

    def tail(self, where: str, name: str, lines: int = LOG_LINES) -> dict:
        """a log's last `lines` lines (from its last LOG_BYTES)."""
        p = self.log_path(where, name)
        lines = max(1, min(int(lines), self.MAX_LINES))
        size = p.stat().st_size
        with open(p, "rb") as f:
            f.seek(max(0, size - self.LOG_BYTES))
            text = f.read().decode("utf-8", errors="replace")
        rows = text.splitlines()
        if size > self.LOG_BYTES:
            rows = rows[1:]                       # the first one is cut
        return {"where": where, "name": name, "path": str(p), "size": size, "text": "\n".join(rows[-lines:]),
                "cut": len(rows) > lines or size > self.LOG_BYTES}

    # --- helpers --------------------------------------------------------------------------------------------
    @staticmethod
    def read_json(p: Path) -> dict:
        try:
            return json.loads(p.read_text(encoding="utf-8")) or {}
        except (OSError, ValueError):
            return {}

    @staticmethod
    def when(p: Path) -> str:
        try:
            return time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime))
        except OSError:
            return "never"

    SIZE_KEEP_S = 600              # a folder's size is added up at most every 10 minutes (years of exports: slow)
    sizes: dict[str, tuple[float, int]] = {}    # folder -> (when added up, bytes)

    @classmethod
    def size(cls, root: Path) -> str:
        key, now = str(root), time.time()
        when, total = cls.sizes.get(key, (0.0, 0))
        if now - when > cls.SIZE_KEEP_S:
            total = cls.added_up(root)
            cls.sizes[key] = (now, total)
        for unit in ("bytes", "KB", "MB", "GB"):
            if total < 1024 or unit == "GB":
                return f"{total:.0f} {unit}" if unit == "bytes" else f"{total:.1f} {unit}"
            total /= 1024
        return ""

    @staticmethod
    def added_up(root: Path) -> int:
        total = 0
        for dirpath, _, files in os.walk(root):
            for n in files:
                try:
                    total += os.stat(os.path.join(dirpath, n)).st_size
                except OSError:
                    pass
        return total
