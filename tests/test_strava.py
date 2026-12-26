"""Strava's API client: dropped connections, a sync that breaks off, and the browser sign-in (sync.strava)."""
import http.client
import io
import socket
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest

from goodpush.sync import read_secret, strava as S

RESET = ConnectionResetError(10054, "closed by the remote host")
UNSENT = urllib.error.URLError(RESET)


class Reply(io.BytesIO):
    headers = {"X-RateLimit-Usage": "1,1"}


class CutOff(Reply):
    """a reply whose connection closes halfway"""
    def read(self, *a):
        raise http.client.IncompleteRead(b"[1", 10)

    def close(self):                                                 # the test gives the same one twice
        pass


class FlakyNet:
    """urlopen giving the next of `answers` (errors are raised); `waits` = the pauses between tries."""

    def __init__(self, monkeypatch):
        self.answers: list = []
        self.waits: list[float] = []
        monkeypatch.setattr(urllib.request, "urlopen", self.urlopen)
        monkeypatch.setattr(S.time, "sleep", self.waits.append)

    def urlopen(self, req, **k):
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a


@pytest.fixture
def net(monkeypatch) -> FlakyNet:
    return FlakyNet(monkeypatch)


@pytest.mark.parametrize("drop", [UNSENT, RESET, TimeoutError("timed out"), CutOff(),
                                  http.client.RemoteDisconnected("no response")])
def test_a_dropped_get_is_tried_again(net, drop):
    net.answers = [drop, drop, Reply(b"[1]")]
    assert S._request(S.API + "/x")[0] == [1]
    assert net.waits == [1, 2] and not net.answers


def test_a_post_goes_again_only_if_strava_never_had_it(net):
    net.answers = [UNSENT, Reply(b"{}")]
    assert S._request(S.TOKEN_URL, {"a": 1})[0] == {}
    net.answers = [RESET, Reply(b"{}")]
    with pytest.raises(RuntimeError, match="Couldn't reach Strava"):
        S._request(S.TOKEN_URL, {"a": 1})
    assert len(net.answers) == 1


def test_it_gives_up_after_the_retries(net):
    net.answers = [UNSENT] * (S.RETRIES + 1)
    with pytest.raises(RuntimeError, match="Couldn't reach Strava.*closed by the remote host"):
        S._request(S.API + "/x")
    assert len(net.waits) == S.RETRIES and not net.answers


@pytest.mark.parametrize("code, error", [(429, S.RateLimited), (500, RuntimeError)])
def test_an_answer_from_strava_is_not_retried(net, code, error):
    net.answers = [urllib.error.HTTPError(S.API, code, "no", {}, io.BytesIO(b"no")), Reply(b"[1]")]
    with pytest.raises(error):
        S._request(S.API + "/x")
    assert not net.waits and len(net.answers) == 1


class DropsAt:
    """Stands in for S.Client: two activities; Strava is out of reach at activity `drop` (0 = never)."""

    def __init__(self, drop: int):
        self.drop, self.fetched = drop, []

    def get(self, path, **params):
        if path == "/athlete/activities":
            return [{"id": i, "start_date": f"2026-10-0{i}T08:00:00Z"} for i in (1, 2)] if params["page"] == 1 else []
        i = int(path.split("/")[2])
        if i == self.drop:
            raise RuntimeError("Couldn't reach Strava")
        self.fetched.append(i)
        return {"id": i, "start_date": f"2026-10-0{i}T08:00:00Z", "name": "Ride", "sport_type": "Ride", "manual": True}


@pytest.mark.parametrize("drop, kept", [(1, []), (2, ["1"])])
def test_a_sync_that_breaks_off_keeps_its_rides_and_goes_on_next_time(tmp_path: Path, drop, kept):
    table = tmp_path / S.API_SUBDIR / S.API_TABLE
    with pytest.raises(RuntimeError, match="reach Strava"):
        S.sync(tmp_path, client=DropsAt(drop), since="2026-09-01", progress=lambda *a: None)
    assert list(pd.read_csv(table, dtype=str)["id"]) == kept
    back = DropsAt(0)
    assert S.sync(tmp_path, client=back, progress=lambda *a: None) == 2 - len(kept)
    assert [str(i) for i in back.fetched] == ["1", "2"][len(kept):]
    assert list(pd.read_csv(table, dtype=str)["id"]) == ["1", "2"]


class Browser:
    """Stands in for webbrowser: makes the stray connections a real one may, then brings Strava's `answer`."""

    def __init__(self, answer: str):
        self.answer, self.page = answer, b""

    def open(self, url):
        back = parse_qs(urlparse(url).query)["redirect_uri"][0]
        at = (urlparse(back).hostname, urlparse(back).port)
        assert at[0] == "localhost"                                  # the callback domain set at Strava
        with socket.create_connection(at):                           # stays open, sends nothing
            socket.create_connection(at).close()
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(f"http://localhost:{at[1]}/favicon.ico", timeout=10)
            with urllib.request.urlopen(f"{back}?state=&{self.answer}", timeout=10) as r:
                self.page = r.read()


@pytest.fixture
def signing_in(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GOODPUSH_SECRETS", str(tmp_path))
    monkeypatch.setattr(S.Redirect, "TIMEOUT_S", 10)
    monkeypatch.setattr(S, "_request", lambda url, data=None, **k: (
        {"access_token": "t-" + data["code"], "refresh_token": "r", "expires_at": 9e12}, {}))
    return monkeypatch


def test_sign_in_waits_for_stravas_answer(signing_in):
    browser = Browser("code=abc&scope=read,activity:read_all")
    signing_in.setattr(S, "webbrowser", browser)
    S.authorize("1", "a" * 40)
    assert b"connected" in browser.page
    assert read_secret(S.SECRET_FILE)["access_token"] == "t-abc"


def test_sign_in_refused_says_so(signing_in):
    browser = Browser("error=access_denied")
    signing_in.setattr(S, "webbrowser", browser)
    with pytest.raises(RuntimeError, match="access_denied"):
        S.authorize("1", "a" * 40)
    assert b"failed" in browser.page and not read_secret(S.SECRET_FILE)
