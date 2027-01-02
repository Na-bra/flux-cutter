"""Tests for the window's Python side.

These replace tests/test_ui_app.py, which drove Tk widgets. They cost
nothing to run and need no display, because the bridge holds every decision
and the page only renders what it is told -- which is the point of keeping
the bridge thin.

They exist because three real bugs lived in the old window and were only
reachable by driving it: a filename that named the wrong video, a gallery
that accepted clicks during an export, and an export that started against
footage that had moved. Each of those has a test here.

A synthetic ScanResult stands in for a real scan, so these are
milliseconds rather than the ten seconds a scan of the sample clip takes.
"""

import json
import threading
from pathlib import Path

import numpy as np
import time

import pytest
from PIL import Image

from app.faces.detector import BoundingBox, FaceDetection
from app.faces.grouper import FaceIdentityGroup, FaceObservation
from app.video import cuts
from app.ui.worker import (
    ExportSettings,
    Person,
    ScanResult,
    ScanSettings,
    quality_for,
)

pytest.importorskip("webview")

import webview  # noqa: E402

from app.ui import web  # noqa: E402


# ------------------------------------------------------------------ doubles


def make_person(index: int, timestamps=(10.0, 10.5, 11.0)) -> Person:
    observations = [
        FaceObservation(
            embedding=np.ones(512, dtype=np.float32) / np.sqrt(512),
            detection=FaceDetection(
                box=BoundingBox(x_min=0, y_min=0, x_max=80, y_max=80),
                confidence=0.9,
            ),
            face_crop=np.zeros((80, 80, 3), dtype=np.uint8),
            source_timestamp=timestamp,
        )
        for timestamp in timestamps
    ]
    return Person(
        index=index,
        thumbnail=Image.new("RGB", (32, 32)),
        detection_count=len(observations),
        first_seen=min(timestamps),
        last_seen=max(timestamps),
        group=FaceIdentityGroup(group_id=index, observations=observations),
    )


def make_scan_result(video_path: str = "/videos/documentary.mp4", source=None) -> ScanResult:
    return ScanResult(
        source=source,
        video_path=Path(video_path),
        video_duration=120.0,
        sample_interval=0.5,
        people=[make_person(0), make_person(1), make_person(2)],
        frame_count=240,
        detection_count=9,
        min_detections=6,
        # Carried by the scan, as any made since v1.17.0 is: without them
        # choosing a card starts the one-off read of the footage that the
        # longest-pack figure needs, which is its own set of tests.
        shots=fake_shots(),
    )


class FakeWindow:
    """Records what the bridge would have told the page to do."""

    def __init__(self, dialog=None, confirm=True):
        self.calls = []
        self.dialogs = []
        self._dialog = dialog
        self._confirm = confirm

    def evaluate_js(self, script):
        self.calls.append(script)

    def create_file_dialog(self, *args, **kwargs):
        self.dialogs.append(args[0] if args else None)
        return self._dialog

    def create_confirmation_dialog(self, title, message):
        return self._confirm

    def emitted(self, function):
        """The payload passed to `function`, or None if it was never called."""
        for call in self.calls:
            if call.startswith(function + "("):
                body = call[len(function) + 1 : -1]
                return json.loads(body) if body else {}
        return None


class HeldJob:
    """A job that runs until the test lets go of it, or cancels it.

    Real rather than a stand-in. The queue runs its jobs on a thread of its
    own, so a job that is "running" only because an attribute says so would
    prove nothing about what runs in what order, or about what the window
    refuses while something is running.
    """

    def __init__(
        self,
        bridge,
        kind="export",
        title="Export reel",
        detail="reel.mp4",
        needs=(),
        waits=False,
    ):
        self.ran = threading.Event()
        self.let_go = threading.Event()
        self.cancelled = False
        _held.append(self)
        self.job = bridge._queue.add(
            self._run, kind=kind, title=title, detail=detail, needs=needs
        )
        # `waits` for one queued behind another, which must not have run.
        if not waits:
            assert self.ran.wait(5), "the queue never ran the held job"

    def _run(self, cancel: threading.Event) -> None:
        self.ran.set()
        while not self.let_go.is_set():
            if cancel.is_set():
                # What a worker does with a cancellation: stops, and does
                # not raise past the queue.
                self.cancelled = True
                return
            time.sleep(0.005)

    def release(self) -> None:
        self.let_go.set()


_held: list[HeldJob] = []


def run_export(bridge, output, settings=None, segments=None, pack=False, shots=None):
    """Runs the export worker over what the window holds now.

    A queued job is handed the scan, the people and the cuts rather than
    reading them when it runs, so a test that drives the worker has to hand
    them over too -- the same way `start_export` does.
    """
    bridge._export_worker(
        bridge._scan_result,
        list(bridge._selected),
        Path(output),
        settings or ExportSettings(),
        bridge._cut_segments() if segments is None else segments,
        pack,
        shots,
    )


def run_folder_export(bridge, output, settings=None, plans=None, pack=False):
    """`run_export` for a set of videos: the set and the cast person too."""
    bridge._folder_export_worker(
        bridge._folder,
        bridge._cast_selected,
        Path(output),
        settings or ExportSettings(),
        cuts.plans_from_cuts(bridge._cuts) if plans is None else plans,
        pack,
        [bridge._shots_for(result) for result in bridge._folder.videos],
    )


@pytest.fixture
def bridge():
    made = web.Bridge()
    made.window = FakeWindow()
    yield made
    # Nothing a test held on to outlives it.
    for job in _held:
        job.release()
    _held.clear()
    made.shutdown()
    made._queue.wait(5)


# -------------------------------------------------------------- the gallery


def test_a_scan_becomes_one_card_per_person(bridge):
    payload = bridge._scan_payload(make_scan_result())

    assert len(payload["people"]) == 3
    assert [p["index"] for p in payload["people"]] == [0, 1, 2]


def test_thumbnails_travel_as_data_uris(bridge):
    """The page cannot read a PIL object, and there is no file to serve."""
    payload = bridge._scan_payload(make_scan_result())

    for person in payload["people"]:
        assert person["thumbnail"].startswith("data:image/jpeg;base64,")
        assert len(person["thumbnail"]) > 100


def test_a_face_thumbnail_loses_its_black_bars_but_a_dark_face_does_not():
    """`generate_thumbnail` letterboxes a crop into a square. The gallery fills
    a frame with each face, so the bars showed as empty black beside it."""
    bars = Image.new("RGB", (192, 192), (0, 0, 0))
    bars.paste(Image.new("RGB", (100, 192), (120, 90, 80)), (46, 0))
    assert web._without_bars(bars).size == (100, 192)

    dark_face = Image.new("RGB", (192, 192), (6, 4, 3))
    assert web._without_bars(dark_face).size == (192, 192)

    nearly_empty = Image.new("RGB", (192, 192), (0, 0, 0))
    nearly_empty.putpixel((90, 90), (200, 200, 200))
    assert web._without_bars(nearly_empty).size == (192, 192)


def test_selecting_a_face_previews_the_cut(bridge):
    bridge._scan_result = make_scan_result()

    answer = bridge.select_person(1, "reel.mp4")

    assert answer["accepted"] is True
    assert answer["indexes"] == [1]
    assert answer["cuts"] >= 1
    assert ":" in answer["reel"]
    assert "cuts" in answer["summary"]


def test_the_gallery_takes_clicks_while_a_job_runs(bridge):
    """It did not, before there was a queue: the running export read the
    selection as it went, so a click described a reel it was not cutting.
    Now a job is handed its own people when it is queued, and choosing
    somebody else is how the next export gets queued at all."""
    bridge._scan_result = make_scan_result()
    HeldJob(bridge)

    answer = bridge.select_person(1, "reel.mp4")

    assert answer["accepted"] is True
    assert answer["indexes"] == [1]


def test_selecting_someone_who_is_not_there_is_refused(bridge):
    bridge._scan_result = make_scan_result()

    assert bridge.select_person(99, "reel.mp4") == {"accepted": False}


# ------------------------------------------------------------- the filename


def test_the_filename_names_the_scanned_video_not_the_path_box(bridge):
    """The box can have been edited since the scan.

    Export always cuts the scanned footage, so reading the box named the
    file after footage it does not contain.
    """
    bridge._scan_result = make_scan_result("/videos/documentary.mp4")

    answer = bridge.select_person(0, "reel.mp4")

    assert answer["filename"] == "documentary-person-1.mp4"


def test_an_untouched_filename_follows_the_selection(bridge):
    bridge._scan_result = make_scan_result()

    first = bridge.select_person(0, "reel.mp4")["filename"]
    both = bridge.select_person(2, first)["filename"]

    assert first == "documentary-person-1.mp4"
    assert both == "documentary-person-1+3.mp4"


def test_a_hand_typed_filename_survives_changing_the_selection(bridge):
    bridge._scan_result = make_scan_result()
    bridge.select_person(0, "reel.mp4")

    answer = bridge.select_person(1, "my own name.mp4")

    assert answer["filename"] is None


# ------------------------------------------------------------ where it goes


def test_output_path_joins_the_folder_and_the_name():
    assert web.output_path("/tmp/reels", "one.mp4") == Path("/tmp/reels/one.mp4")


def test_output_path_supplies_a_missing_extension():
    assert web.output_path("/tmp/reels", "one") == Path("/tmp/reels/one.mp4")


def test_output_path_falls_back_when_both_are_blank():
    assert web.output_path("  ", "  ") == web.DEFAULT_OUTPUT_DIR / web.DEFAULT_FILENAME


# ------------------------------------------------------- footage that moved


class MovedSource:
    """A scan's footage handle whose file is no longer reachable."""

    def __init__(self, path="/videos/documentary.mp4", relocate_error=None):
        self.path = Path(path)
        self.relocated_to = None
        self._relocate_error = relocate_error

    def is_available(self):
        return False

    def relocate(self, path):
        if self._relocate_error is not None:
            raise self._relocate_error
        self.relocated_to = path
        self.path = Path(path)

    def close(self):
        pass


def test_a_scan_with_no_source_is_left_alone(bridge):
    bridge._scan_result = make_scan_result(source=None)

    assert bridge._ensure_source_available() is True


def test_export_proceeds_when_the_footage_is_still_there(bridge, tmp_path):
    video = tmp_path / "documentary.mp4"
    video.write_bytes(b"not really a video")

    class Present(MovedSource):
        def is_available(self):
            return True

    bridge._scan_result = make_scan_result(source=Present(str(video)))

    assert bridge._ensure_source_available() is True


def test_declining_to_locate_a_moved_video_stops_the_export(bridge):
    bridge.window = FakeWindow(confirm=False)
    bridge._scan_result = make_scan_result(source=MovedSource())

    assert bridge._ensure_source_available() is False


def test_cancelling_the_file_dialog_stops_the_export(bridge):
    bridge.window = FakeWindow(dialog=None, confirm=True)
    bridge._scan_result = make_scan_result(source=MovedSource())

    assert bridge._ensure_source_available() is False


def test_locating_a_moved_video_lets_the_export_run(bridge, tmp_path):
    found = tmp_path / "documentary.mp4"
    found.write_bytes(b"not really a video")
    source = MovedSource()
    bridge.window = FakeWindow(dialog=(str(found),), confirm=True)
    bridge._scan_result = make_scan_result(source=source)

    assert bridge._ensure_source_available() is True
    assert source.relocated_to == str(found)
    assert bridge.window.emitted("onRelocated")["path"] == str(found)


def test_pointing_at_the_wrong_video_is_refused(bridge, tmp_path):
    from app.video.source import SourceMismatch

    other = tmp_path / "something-else.mp4"
    other.write_bytes(b"different")
    source = MovedSource(relocate_error=SourceMismatch("that is a different file"))
    bridge.window = FakeWindow(dialog=(str(other),), confirm=True)
    bridge._scan_result = make_scan_result(source=source)

    assert bridge._ensure_source_available() is False
    assert bridge.window.emitted("onFailed")["title"] == "Not the same video"


# ------------------------------------------------------------------ scanning


def test_a_scan_needs_a_video_that_exists(bridge):
    answer = bridge.start_scan("/videos/not-here.mp4", "live", 0.5)

    assert answer["started"] is False
    assert "Choose a video" in answer["reason"]


def test_a_second_scan_waits_its_turn_rather_than_being_refused(bridge, tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"not really a video")
    held = HeldJob(bridge)

    answer = bridge.start_scan(str(video), "live", 0.5)

    assert answer["started"] is True
    assert answer["waiting"] == 1
    assert [job["running"] for job in answer["queue"]] == [True, False]
    assert answer["queue"][1]["detail"] == "clip.mp4"
    # Nothing of the second job has run: the first still has the queue.
    assert held.job.running


def test_export_is_refused_before_anyone_is_chosen(bridge):
    answer = bridge.start_export("/tmp", "reel.mp4", "libx264", "High")

    assert answer["started"] is False
    assert "Choose a person" in answer["reason"]


# --------------------------------------------------------------- the modes


def test_choosing_a_mode_reports_what_it_needs(bridge):
    answer = bridge.set_mode("animation")

    assert bridge._mode == "animation"
    assert answer["status"].startswith("Animation mode.")


def test_an_unknown_mode_is_ignored(bridge):
    """The page is treated as untrusted; a bad value must not change state."""
    before = bridge._mode

    answer = bridge.set_mode("claymation")

    assert bridge._mode == before
    assert answer["status"].startswith("Live Action mode.")


def test_the_window_opens_in_live_action(bridge):
    assert bridge.initial_state()["mode"] == "live"


# ------------------------------------------------------------- the page itself


def test_the_page_ships_with_the_checkout():
    assert (Path(web.__file__).with_name("window.html")).is_file()


def test_the_page_is_readable_and_wired_to_the_bridge():
    """Every function the bridge calls has to exist on the page.

    A renamed callback would otherwise fail silently at runtime -- the
    bridge swallows evaluate_js errors on purpose, because a window that
    closed mid-scan should not raise.
    """
    page = web._page()

    for callback in (
        "onScanProgress",
        "onScanned",
        "onScanCancelled",
        "onExportProgress",
        "onExported",
        "onExportCancelled",
        "onDownload",
        "onRelocated",
        "onFailed",
        "onStatus",
    ):
        assert f"window.{callback} =" in page, f"the page never defines {callback}"


def test_the_page_s_javascript_parses(tmp_path):
    """A syntax error in the page is a window that draws nothing and says
    nothing about why: pywebview loads the HTML and nobody is watching the
    web view's console. Node is not a dependency of the app, so where it is
    not installed this is skipped rather than failed.
    """
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")

    page = web._page()
    opened = page.index("<script>") + len("<script>")
    script = tmp_path / "window.js"
    script.write_text(page[opened : page.rindex("</script>")], encoding="utf-8")

    checked = subprocess.run(
        [node, "--check", str(script)], capture_output=True, text=True
    )

    assert checked.returncode == 0, checked.stderr


def run_page(driver, tmp_path):
    """Loads the page's script under Node with a stub DOM, and runs `driver`.

    Not a browser and not trying to be one: the stub is enough for the few
    functions that only build a string and set `innerHTML`. It exists
    because the queue's rows are the whole visible side of the queue and
    the nightly run cannot open the window to look at them.

    Returns what the driver printed, parsed, or skips where Node is not
    installed.
    """
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")

    page = web._page()
    opened = page.index("<script>") + len("<script>")
    script = tmp_path / "window.js"
    script.write_text(
        STUB_DOM + page[opened : page.rindex("</script>")] + driver, encoding="utf-8"
    )

    ran = subprocess.run([node, str(script)], capture_output=True, text=True)
    assert ran.returncode == 0, ran.stderr
    return json.loads(ran.stdout)


STUB_DOM = """
const made = {};
const element = (id) => (made[id] = made[id] || {
  id, innerHTML: "", textContent: "", value: "", hidden: false, disabled: false,
  style: {}, dataset: {}, classList: { add() {}, remove() {} },
  addEventListener() {}, querySelectorAll: () => [], closest: () => null,
  selectedOptions: [],
});
globalThis.document = {
  getElementById: element,
  querySelectorAll: () => [],
  addEventListener() {},
  createElement: () => element("made"),
  body: element("body"),
};
globalThis.window = globalThis;
globalThis.addEventListener = () => {};
globalThis.IntersectionObserver = class { observe() {} unobserve() {} };
globalThis.drawn = () => made;
"""


def test_the_page_draws_a_row_for_the_running_job_and_each_one_waiting(tmp_path):
    """What the window shows while three exports are queued, rendered."""
    drawn = run_page(
        """
        drawQueue({ waiting: 2, queue: [
          { id: 7, kind: "export", title: "Export scene pack", detail: "jamie-pack.mp4",
            status: "Exporting jamie-pack.mp4…", running: true, stopping: false },
          { id: 8, kind: "export", title: "Export reel", detail: "sam.mp4",
            status: "Exporting sam.mp4…", running: false, stopping: false },
          { id: 9, kind: "scan", title: "Scan", detail: "episode2.mp4",
            status: "Scanning episode2.mp4…", running: false, stopping: false },
        ]});
        console.log(JSON.stringify({
          html: drawn().queue.innerHTML,
          hidden: drawn().queue.hidden,
          said: drawn().statusMsg.innerHTML,
          exportDisabled: drawn().exportBtn.disabled,
        }));
        """,
        tmp_path,
    )

    assert drawn["hidden"] is False
    assert "Running — 2 waiting" in drawn["html"]
    # The running job: its name, and a Cancel that names the job it stops.
    assert "Export scene pack" in drawn["html"] and "jamie-pack.mp4" in drawn["html"]
    assert 'data-cancel="7"' in drawn["html"]
    # The ones waiting: their place in the queue, and all three buttons.
    assert 'data-up="8"' in drawn["html"] and 'data-down="8"' in drawn["html"]
    assert 'data-drop="9"' in drawn["html"]
    assert drawn["html"].count("data-drop=") == 2
    assert "episode2.mp4" in drawn["html"]
    # The job that took the queue says what it is doing, once.
    assert "Exporting jamie-pack.mp4" in drawn["said"]
    # And Export is still pressable, which is how a fourth job is queued.
    assert drawn["exportDisabled"] is False


def test_the_page_hides_the_queue_once_the_last_job_is_done(tmp_path):
    drawn = run_page(
        """
        drawQueue({ waiting: 0, queue: [
          { id: 1, kind: "scan", title: "Scan", detail: "a.mp4", status: "Scanning a.mp4…",
            running: true, stopping: false },
        ]});
        const during = drawn().queue.hidden;
        drawQueue({ waiting: 0, queue: [] });
        console.log(JSON.stringify({
          during, after: drawn().queue.hidden, html: drawn().queue.innerHTML,
        }));
        """,
        tmp_path,
    )

    assert drawn["during"] is False
    assert drawn["after"] is True
    assert drawn["html"] == ""


def test_the_page_says_when_a_job_has_been_asked_to_stop(tmp_path):
    """A Cancel that looks ignored gets pressed again, and an export stops
    only after the cut it is in the middle of."""
    drawn = run_page(
        """
        drawQueue({ waiting: 0, queue: [
          { id: 3, kind: "export", title: "Export reel", detail: "sam.mp4",
            status: "Exporting sam.mp4…", running: true, stopping: true },
        ]});
        console.log(JSON.stringify({ html: drawn().queue.innerHTML }));
        """,
        tmp_path,
    )

    assert "Stopping…" in drawn["html"]
    assert "disabled" in drawn["html"]


def test_the_frozen_build_reads_the_page_from_the_bundle(tmp_path, monkeypatch):
    """PyInstaller unpacks data files somewhere else entirely."""
    bundled = tmp_path / "bundle"
    bundled.mkdir()
    (bundled / "window.html").write_text("<title>from the bundle</title>")
    monkeypatch.setattr(web.sys, "_MEIPASS", str(bundled), raising=False)

    assert web._page() == "<title>from the bundle</title>"


# ------------------------------------------------------- several at once


def test_a_second_card_joins_the_first_rather_than_replacing_it(bridge):
    """"Every scene either lead is in" is one reel, and a thing people ask
    for. Clicking used to displace the previous choice."""
    bridge._scan_result = make_scan_result()

    bridge.select_person(0, "reel.mp4")
    answer = bridge.select_person(2, "reel.mp4")

    assert answer["indexes"] == [0, 2]
    assert answer["name"] == "People #1 and #3"
    assert "People #1 and #3 selected" in answer["summary"]


def test_clicking_a_chosen_card_again_removes_it(bridge):
    bridge._scan_result = make_scan_result()
    bridge.select_person(0, "reel.mp4")
    bridge.select_person(2, "reel.mp4")

    answer = bridge.select_person(0, "reel.mp4")

    assert answer["indexes"] == [2]


def test_clearing_the_last_card_leaves_nothing_to_export(bridge):
    bridge._scan_result = make_scan_result()
    bridge.select_person(1, "reel.mp4")

    answer = bridge.select_person(1, "reel.mp4")

    assert answer["accepted"] is True
    assert answer["indexes"] == []
    assert bridge.start_export("/tmp", "reel.mp4", "libx264", "Standard") == {
        "started": False,
        "reason": "Choose a person first.",
    }


def test_the_selection_is_named_however_many_there_are(bridge):
    bridge._scan_result = make_scan_result()

    assert bridge.select_person(0, "")["name"] == "Person #1"
    assert bridge.select_person(1, "")["name"] == "People #1 and #2"
    assert bridge.select_person(2, "")["name"] == "People #1, #2 and #3"


def test_a_reel_of_two_people_is_at_least_as_long_as_either_alone(bridge):
    """The union of two appearance timelines cannot be shorter than one."""
    bridge._scan_result = make_scan_result()

    alone = bridge.select_person(0, "")
    bridge.select_person(0, "")
    other = bridge.select_person(2, "")
    together = bridge.select_person(0, "")

    assert together["indexes"] == [0, 2]
    assert together["detections"] == alone["detections"] + other["detections"]
    assert together["reel"] >= max(alone["reel"], other["reel"])


# --------------------------------------------------------- the filmstrip


def test_a_selection_carries_a_token_for_its_preview(bridge):
    bridge._scan_result = make_scan_result()

    first = bridge.select_person(0, "")
    second = bridge.select_person(1, "")

    assert second["token"] > first["token"]


def test_a_late_filmstrip_for_an_old_selection_is_dropped(bridge, monkeypatch):
    """Six seeks can land after the user has clicked again, and drawing
    them would show frames from a reel that is no longer selected."""
    emitted = []
    monkeypatch.setattr(bridge, "_emit", lambda name, payload=None: emitted.append(name))
    bridge._scan_result = make_scan_result()
    bridge._selected = [bridge._scan_result.people[0]]

    def clicked_again_while_seeking(result, chosen):
        bridge._preview_token += 1
        return [(1.0, Image.new("RGB", (4, 3)))]

    monkeypatch.setattr("app.ui.web.preview_frames", clicked_again_while_seeking)
    bridge._start_preview()

    time.sleep(0.2)
    assert "onPreview" not in emitted


def test_a_current_filmstrip_is_drawn(bridge, monkeypatch):
    sent = []
    monkeypatch.setattr(
        bridge, "_emit", lambda name, payload=None: sent.append((name, payload))
    )
    monkeypatch.setattr(
        "app.ui.web.preview_frames",
        lambda result, chosen: [(65.0, Image.new("RGB", (4, 3)))],
    )
    bridge._scan_result = make_scan_result()
    bridge._selected = [bridge._scan_result.people[0]]

    bridge._start_preview()

    for _ in range(50):
        if sent:
            break
        time.sleep(0.01)
    name, payload = sent[0]
    assert name == "onPreview"
    assert payload["token"] == bridge._preview_token
    assert payload["frames"][0]["at"] == "1:05"
    assert payload["frames"][0]["image"].startswith("data:image/jpeg;base64,")


def test_clearing_the_selection_asks_for_no_preview(bridge, monkeypatch):
    asked = []
    monkeypatch.setattr(
        "app.ui.web.preview_frames", lambda result, chosen: asked.append(chosen) or []
    )
    bridge._scan_result = make_scan_result()
    bridge.select_person(0, "")

    answer = bridge.select_person(0, "")

    assert answer["indexes"] == []
    assert "token" not in answer


# ------------------------------------------------------------- corrections


def test_merging_two_cards_redraws_the_gallery(bridge, monkeypatch):
    bridge._scan_result = make_scan_result()
    before = len(bridge._scan_result.people)
    bridge.select_person(0, "")
    bridge.select_person(1, "")

    answer = bridge.edit_people("merge")

    assert answer["applied"] is True
    assert len(answer["people"]) == before - 1
    assert "Merged #1, #2" in answer["note"]
    assert len(bridge._scan_result.people) == before - 1


def test_an_edit_clears_the_selection(bridge):
    """The cards are renumbered, so keeping the old indexes selected would
    leave the rail describing whoever now happens to sit at that number."""
    bridge._scan_result = make_scan_result()
    bridge.select_person(0, "")
    bridge.select_person(1, "")

    bridge.edit_people("merge")

    assert bridge._selected == []


def test_discarding_a_card_removes_it(bridge):
    bridge._scan_result = make_scan_result()
    before = len(bridge._scan_result.people)
    bridge.select_person(1, "")

    answer = bridge.edit_people("discard")

    assert answer["applied"] is True
    assert len(answer["people"]) == before - 1
    assert "Discarded #2" in answer["note"]


def test_an_edit_needs_a_selection(bridge):
    bridge._scan_result = make_scan_result()

    assert bridge.edit_people("merge") == {
        "applied": False,
        "reason": "Choose a person first.",
    }


def test_an_impossible_edit_says_why_and_changes_nothing(bridge):
    bridge._scan_result = make_scan_result()
    before = len(bridge._scan_result.people)
    bridge.select_person(0, "")

    answer = bridge.edit_people("merge")

    assert answer["applied"] is False
    assert "two people" in answer["reason"]
    assert len(bridge._scan_result.people) == before


def test_the_gallery_refuses_edits_while_a_job_on_its_video_runs(bridge):
    result = make_scan_result()
    bridge._scan_result = result
    bridge.select_person(0, "")
    bridge.select_person(1, "")
    HeldJob(bridge, needs=(result,))

    answer = bridge.edit_people("merge")

    assert answer["applied"] is False
    assert "documentary.mp4" in answer["reason"]


def test_a_job_on_another_video_does_not_hold_up_an_edit(bridge, monkeypatch):
    """#71: one tab can be corrected while another video is exported."""
    monkeypatch.setattr(web, "apply_edit", lambda result, *a, **k: result)
    bridge._scan_result = make_scan_result()
    bridge.select_person(0, "")
    bridge.select_person(1, "")
    HeldJob(bridge, needs=(make_scan_result("/videos/other.mp4"),))

    assert bridge.edit_people("merge")["applied"] is True


def test_a_scan_of_a_folder_holds_up_every_edit(bridge):
    """A folder can hold this very video, and its scan writes the kept scan
    a correction here writes too."""
    bridge._scan_result = make_scan_result()
    bridge.select_person(0, "")
    bridge.select_person(1, "")
    HeldJob(bridge, kind="scan", title="Scan folder", detail="season-1")

    assert bridge.edit_people("merge")["applied"] is False


# ------------------------------------------------------- starting an export


def test_pressing_export_builds_settings_the_worker_accepts(bridge, monkeypatch):
    """The window's headline action, and it was broken from the day the web
    view replaced Tk: the bridge passed `encoder=` to a dataclass whose
    field is `video_encoder`, so every export raised TypeError before it
    started. Every test that touched start_export stopped at an earlier
    guard -- no video, no person, no footage -- so nothing ever reached the
    line that mattered.
    """
    started = []
    monkeypatch.setattr(bridge, "_start", lambda target, *args, **about: started.append(args))
    monkeypatch.setattr(bridge, "_ensure_source_available", lambda: True)
    bridge._scan_result = make_scan_result()
    bridge.select_person(0, "")

    answer = bridge.start_export("/tmp/reels", "out.mp4", "libx264", "Standard")

    assert answer["started"] is True
    result, people, path, settings, segments, pack, shots = started[0]
    assert segments, "the reel's cuts go to the worker, not a re-plan"

    # Handed over when the job is queued, not read when it runs.
    assert result is bridge._scan_result
    assert [p.index for p in people] == [0]
    assert pack is False and shots is None
    assert path == Path("/tmp/reels/out.mp4")
    assert settings.video_encoder == "libx264"
    assert isinstance(settings.quality, int)


def test_the_chosen_quality_level_reaches_the_encoder(bridge, monkeypatch):
    """The two encoders' scales run in opposite directions, so a level that
    did not translate would silently encode at the wrong quality."""
    started = []
    monkeypatch.setattr(bridge, "_start", lambda target, *args, **about: started.append(args))
    monkeypatch.setattr(bridge, "_ensure_source_available", lambda: True)
    bridge._scan_result = make_scan_result()
    bridge.select_person(0, "")

    bridge.start_export("/tmp", "a.mp4", "libx264", "Maximum")
    bridge.start_export("/tmp", "b.mp4", "h264_videotoolbox", "Maximum")

    libx264_quality = started[0][3].quality
    videotoolbox_quality = started[1][3].quality
    assert libx264_quality == quality_for("libx264", "Maximum")
    assert videotoolbox_quality == quality_for("h264_videotoolbox", "Maximum")
    assert libx264_quality != videotoolbox_quality


# ------------------------------------------------------------------ naming


def test_naming_a_card_keeps_it_selected(bridge):
    """Renaming changes no membership, so being deselected by naming
    somebody would mean re-picking them to export."""
    bridge._scan_result = make_scan_result()
    bridge.select_person(1, "")

    answer = bridge.edit_people("rename", [], "Jamie")

    assert answer["applied"] is True
    assert [p.index for p in bridge._selected] == [1]
    assert answer["note"] == "#2 is now Jamie."


def test_a_name_reaches_the_page(bridge):
    bridge._scan_result = make_scan_result()
    bridge.select_person(0, "")

    answer = bridge.edit_people("rename", [], "Jamie Lee")

    assert answer["people"][0]["name"] == "Jamie Lee"
    assert answer["people"][0]["label"] == "Jamie Lee"
    assert answer["people"][1]["label"] == "Person #2"


def test_a_named_person_names_the_file(bridge):
    bridge._scan_result = make_scan_result()
    bridge.select_person(0, "")
    bridge.edit_people("rename", [], "Jamie Lee")

    answer = bridge.select_person(0, "")
    answer = bridge.select_person(0, "reel.mp4")

    assert answer["filename"] == "documentary-jamie-lee.mp4"


def test_an_unnamed_selection_keeps_the_compact_filename(bridge):
    bridge._scan_result = make_scan_result()

    bridge.select_person(0, "reel.mp4")
    answer = bridge.select_person(2, "reel.mp4")

    assert answer["filename"] == "documentary-person-1+3.mp4"


def test_a_mixed_selection_names_who_it_can(bridge):
    bridge._scan_result = make_scan_result()
    bridge.select_person(0, "")
    bridge.edit_people("rename", [], "Jamie")
    bridge.select_person(0, "")

    bridge.select_person(0, "reel.mp4")
    answer = bridge.select_person(2, "reel.mp4")

    assert answer["filename"] == "documentary-jamie+person-3.mp4"
    assert answer["name"] == "Jamie and Person #3"


def test_clearing_a_name_puts_the_number_back(bridge):
    bridge._scan_result = make_scan_result()
    bridge.select_person(0, "")
    bridge.edit_people("rename", [], "Jamie")

    answer = bridge.edit_people("rename", [], "  ")

    assert answer["people"][0]["name"] is None
    assert answer["people"][0]["label"] == "Person #1"
    assert answer["note"] == "Cleared the name on #1."


def test_a_name_that_could_not_be_a_filename_is_refused(bridge):
    bridge._scan_result = make_scan_result()
    bridge.select_person(0, "")

    answer = bridge.edit_people("rename", [], "Jamie/Lee")

    assert answer["applied"] is False
    assert "cannot contain" in answer["reason"]


# ------------------------------------------------------------- the dialogs


def test_the_file_dialogs_use_the_current_pywebview_api(bridge):
    """pywebview 6 deprecated the OPEN_DIALOG and FOLDER_DIALOG integers in
    favour of the FileDialog enum, warning on every use and promising to
    remove them. The enum's members carry the same values, so this pins the
    call rather than the number it happens to equal."""
    window = FakeWindow(dialog=["/videos/episode.mp4"])
    bridge.window = window

    bridge.choose_video()
    bridge.choose_folder()

    assert window.dialogs == [webview.FileDialog.OPEN, webview.FileDialog.FOLDER]
    for asked in window.dialogs:
        assert isinstance(asked, webview.FileDialog)


def test_choosing_a_video_reports_the_path(bridge):
    bridge.window = FakeWindow(dialog=["/videos/episode.mp4"])

    assert bridge.choose_video() == {"paths": ["/videos/episode.mp4"], "path": "/videos/episode.mp4"}


def test_cancelling_a_dialog_chooses_nothing(bridge):
    bridge.window = FakeWindow(dialog=None)

    assert bridge.choose_video() == {"paths": [], "path": None}
    assert bridge.choose_folder() == {"path": None}


# ------------------------------------------- the paths only the window walks
#
# Every method below was reachable from the page and executed by no test.
# That is exactly how `start_export` came to pass `encoder=` to a dataclass
# whose field is `video_encoder` and raise TypeError on every export for
# three releases: the tests that named it all stopped at a guard above the
# line that mattered. These drive the bodies.


def test_pressing_scan_builds_settings_the_worker_accepts(bridge, tmp_path, monkeypatch):
    """The window's other headline button, and its body had never run."""
    started = []
    monkeypatch.setattr(bridge, "_start", lambda target, *args, **about: started.append((target, args)))
    video = tmp_path / "episode.mp4"
    video.write_bytes(b"pretend footage")

    answer = bridge.start_scan(str(video), "live", 0.25)

    assert answer["started"] is True
    target, (path, settings) = started[0]
    assert target == bridge._scan_worker
    assert path == video
    assert settings.sample_interval == 0.25
    assert settings.mode == "live"
    # Not the window's until the scan arrives: the tab on screen keeps the
    # settings its own cards came from, since an edit is written back to
    # the kept scan they key (#71).
    assert bridge._scan_settings is None
    assert [tab["name"] for tab in answer["tabs"]] == ["episode.mp4"]


def test_a_scan_remembers_the_mode_it_was_given(bridge, tmp_path, monkeypatch):
    monkeypatch.setattr(bridge, "_start", lambda *args, **about: None)
    video = tmp_path / "episode.mp4"
    video.write_bytes(b"x")

    bridge.start_scan(str(video), "animation", 1.0)

    assert bridge._mode == "animation"


def test_an_animation_scan_uses_animation_s_own_thresholds(bridge, tmp_path, monkeypatch):
    """It once ran with live action's: a similarity floor of 0.35 against
    animation's 0.75, which found 2 people in the animation sample instead
    of 6. And the edits made on it are saved under these settings' key."""
    started = []
    monkeypatch.setattr(bridge, "_start", lambda target, *args, **about: started.append(args))
    video = tmp_path / "episode.mp4"
    video.write_bytes(b"x")

    bridge.start_scan(str(video), "animation", 0.5)

    (_, settings), = started
    assert settings == web.ScanSettings.for_mode("animation", sample_interval=0.5)
    assert settings.similarity_threshold != web.ScanSettings().similarity_threshold
    bridge._scan_settings = None
    assert bridge._settings_for_scan() == settings


def test_a_mode_the_app_does_not_have_is_ignored(bridge, tmp_path, monkeypatch):
    """The page sends it, so it is not trusted."""
    monkeypatch.setattr(bridge, "_start", lambda *args, **about: None)
    video = tmp_path / "episode.mp4"
    video.write_bytes(b"x")

    bridge.start_scan(str(video), "interpretive-dance", 1.0)

    assert bridge._mode == web.DEFAULT_MODE


def test_the_scan_worker_reports_the_gallery(bridge, monkeypatch):
    window = FakeWindow()
    bridge.window = window
    result = make_scan_result()
    monkeypatch.setattr("app.ui.web.scan", lambda *args, **kwargs: result)

    bridge._scan_worker(Path("/videos/episode.mp4"), ScanSettings())

    assert window.emitted("onScanned") is not None
    assert bridge._scan_result is result
    assert bridge._selected == []


def test_a_cancelled_scan_says_so_rather_than_failing(bridge, monkeypatch):
    window = FakeWindow()
    bridge.window = window

    def cancelled(*args, **kwargs):
        raise web.Cancelled()

    monkeypatch.setattr("app.ui.web.scan", cancelled)

    bridge._scan_worker(Path("/videos/episode.mp4"), ScanSettings())

    assert window.emitted("onScanCancelled") is not None
    assert window.emitted("onFailed") is None


def test_a_broken_scan_reports_why(bridge, monkeypatch):
    window = FakeWindow()
    bridge.window = window

    def broken(*args, **kwargs):
        raise RuntimeError("the model would not load")

    monkeypatch.setattr("app.ui.web.scan", broken)

    bridge._scan_worker(Path("/videos/episode.mp4"), ScanSettings())

    assert window.emitted("onFailed") is not None
    assert "the model would not load" in window.calls[-1]


def test_the_export_worker_makes_the_folder_and_reports_the_file(
    bridge, tmp_path, monkeypatch
):
    window = FakeWindow()
    bridge.window = window
    bridge._scan_result = make_scan_result()
    bridge.select_person(0, "")
    monkeypatch.setattr("app.ui.web.export", lambda *args, **kwargs: None)
    destination = tmp_path / "reels" / "out.mp4"

    run_export(bridge, destination)

    assert destination.parent.is_dir()
    assert window.emitted("onExported") is not None


def test_a_cancelled_export_says_so(bridge, tmp_path, monkeypatch):
    window = FakeWindow()
    bridge.window = window
    bridge._scan_result = make_scan_result()
    bridge.select_person(0, "")

    def cancelled(*args, **kwargs):
        raise web.Cancelled()

    monkeypatch.setattr("app.ui.web.export", cancelled)

    run_export(bridge, tmp_path / "out.mp4")

    assert window.emitted("onExportCancelled") is not None
    assert window.emitted("onExported") is None


def test_a_broken_export_reports_why(bridge, tmp_path, monkeypatch):
    window = FakeWindow()
    bridge.window = window
    bridge._scan_result = make_scan_result()
    bridge.select_person(0, "")

    def broken(*args, **kwargs):
        raise RuntimeError("the encoder is not available")

    monkeypatch.setattr("app.ui.web.export", broken)

    run_export(bridge, tmp_path / "out.mp4")

    assert window.emitted("onFailed") is not None
    assert "the encoder is not available" in window.calls[-1]


def test_the_split_picker_describes_the_tracks_it_offers(bridge, monkeypatch):
    from PIL import Image as PILImage

    bridge._scan_result = make_scan_result()
    monkeypatch.setattr(
        "app.ui.web.track_previews",
        lambda result, person: [
            (0, 12.0, PILImage.new("RGB", (4, 3))),
            (3, 65.0, PILImage.new("RGB", (4, 3))),
        ],
    )

    answer = bridge.tracks_of(1)

    assert answer["index"] == 1
    assert [t["track"] for t in answer["tracks"]] == [0, 3]
    assert [t["at"] for t in answer["tracks"]] == ["0:12", "1:05"]
    assert answer["tracks"][0]["image"].startswith("data:image/jpeg;base64,")


def test_the_split_picker_offers_nothing_for_a_card_that_is_not_there(bridge):
    bridge._scan_result = make_scan_result()

    assert bridge.tracks_of(99) == {"tracks": []}


def test_the_split_picker_is_quiet_while_a_job_runs(bridge):
    """A split is an edit, and edits wait for the jobs on their video, so
    there is nothing to pick from."""
    result = make_scan_result()
    bridge._scan_result = result
    HeldJob(bridge, needs=(result,))

    assert bridge.tracks_of(0) == {"tracks": []}


class ClosingSource:
    """Stands in for the held footage descriptor, and says when it is let go."""

    def __init__(self):
        self.closed = 0
        self.path = Path("/videos/documentary.mp4")
        self.size = 1

    def close(self):
        self.closed += 1

    def is_available(self):
        return True


def test_closing_the_window_stops_work_and_releases_the_footage(bridge):
    """Bound to the window's closed event, so it runs on the way out and
    has to let go of the descriptor the scan is holding."""
    source = ClosingSource()
    bridge._scan_result = make_scan_result(source=source)

    assert bridge.shutdown() == {"ok": True}
    assert bridge._cancel.is_set()
    assert source.closed == 1


def test_closing_a_window_that_never_scanned_is_fine(bridge):
    assert bridge.shutdown() == {"ok": True}


def test_cancelling_asks_the_running_job_to_stop(bridge):
    """Cancel beside the progress bar, and this is all it does -- the worker
    notices at its next checkpoint."""
    held = HeldJob(bridge)

    answer = bridge.cancel()

    assert answer["cancelling"] is True
    assert held.job.cancel.is_set()
    assert bridge._queue.wait(5)
    assert held.cancelled


def test_cancelling_with_nothing_running_cancels_nothing(bridge):
    assert bridge.cancel()["cancelling"] is False


def test_a_cancellation_does_not_carry_over_to_the_job_behind_it(bridge):
    """Each job has its own flag, so cancelling the one running leaves the
    next one to run in full. Before the queue there was one flag, cleared
    when a job started, and only ever one job to clear it for."""
    first = HeldJob(bridge, detail="one.mp4")
    second = HeldJob(bridge, detail="two.mp4", waits=True)

    bridge.cancel()
    assert second.ran.wait(5), "the second job never started"
    second.release()

    assert first.cancelled
    assert not second.job.cancel.is_set()
    assert bridge._queue.wait(5)
    assert not second.cancelled


# -------------------------------------------------------------------- queue
#
# Several jobs lined up, driven the way the window drives them: Export
# pressed three times, then rows cancelled, taken out and moved. The encode
# itself is faked -- these write a few bytes where the reel would go, which
# is enough to say which files were written and in what order -- and
# tests/test_jobs.py proves the queue's own order, removal and reordering
# without a bridge at all.


class FakeEncode:
    """The encoder, faked: a few bytes where each reel would go.

    It holds the first export open until the test lets go, so the ones
    behind it are seen to wait rather than to have already run.
    """

    def __init__(self, hold="first.mp4"):
        self.written = []
        # The video each reel was cut from, in the order they were cut.
        self.cut_from = []
        self.hold = hold
        self.running = threading.Event()
        self.let_go = threading.Event()

    def __call__(self, result, people, output, **kwargs):
        if output.name == self.hold:
            self.running.set()
            assert self.let_go.wait(5), "the held export was never let go"
        self.written.append(output.name)
        self.cut_from.append(result.video_path.name)
        output.write_bytes(b"a reel")

    def release(self) -> None:
        self.let_go.set()


def queued_exports(bridge, monkeypatch, tmp_path, names, encode):
    """Presses Export once per name, with `encode` standing in for the cut."""
    picked(bridge, monkeypatch)
    monkeypatch.setattr(bridge, "_ensure_source_available", lambda: True)
    monkeypatch.setattr(web, "export", encode)
    for name in names:
        answer = bridge.start_export(str(tmp_path), name, "libx264", "Standard")
        assert answer["started"] is True, answer.get("reason")
    return bridge


def test_three_exports_run_one_after_another_and_each_writes_its_file(
    bridge, monkeypatch, tmp_path
):
    """The whole point of the queue: three reels asked for in a row, while
    the first is still being cut, instead of one at a time."""
    encode = FakeEncode()
    queued_exports(
        bridge, monkeypatch, tmp_path, ["first.mp4", "second.mp4", "third.mp4"], encode
    )
    assert encode.running.wait(5), "the first export never started"

    # Queued, not run: the first still has the queue, and nothing else has
    # opened the footage.
    listed = bridge._queue_payload()
    # Each names the video it cuts as well as the file it writes (#71).
    assert [job["detail"] for job in listed["queue"]] == [
        "first.mp4, from episode.mp4",
        "second.mp4, from episode.mp4",
        "third.mp4, from episode.mp4",
    ]
    assert listed["waiting"] == 2
    assert encode.written == []

    encode.release()
    assert bridge._queue.wait(5)

    assert encode.written == ["first.mp4", "second.mp4", "third.mp4"]
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "first.mp4",
        "second.mp4",
        "third.mp4",
    ]
    assert bridge._queue_payload() == {"queue": [], "waiting": 0}


def test_cancelling_the_export_that_is_running_leaves_no_file_and_runs_the_next(
    bridge, monkeypatch, tmp_path
):
    """Cancel on the running row. The file it was writing goes with it, and
    the job behind it starts rather than being cancelled too."""
    written = []
    names = ["first.mp4", "second.mp4", "third.mp4"]
    reached = {name: threading.Event() for name in names}

    def encode(result, people, output, *, cancel, **kwargs):
        reached[output.name].set()
        if output.name == "second.mp4":
            # What a real export does when it is stopped mid-cut: it raises
            # and takes its half-written file with it (app/video/export.py).
            while not cancel.is_set():
                time.sleep(0.005)
            raise web.Cancelled()
        written.append(output.name)
        output.write_bytes(b"a reel")

    queued_exports(bridge, monkeypatch, tmp_path, names, encode)
    assert reached["second.mp4"].wait(5), "the second export never started"

    assert bridge.cancel()["cancelling"] is True
    assert bridge._queue.wait(5)

    assert written == ["first.mp4", "third.mp4"]
    assert not (tmp_path / "second.mp4").exists()
    assert bridge.window.emitted("onExportCancelled")["path"] == str(
        tmp_path / "second.mp4"
    )


def test_an_export_taken_out_of_the_queue_never_runs(bridge, monkeypatch, tmp_path):
    encode = FakeEncode()
    queued_exports(bridge, monkeypatch, tmp_path, ["first.mp4", "second.mp4"], encode)
    assert encode.running.wait(5)
    second = bridge._queue.waiting()[0].id

    answer = bridge.remove_job(second)
    encode.release()
    assert bridge._queue.wait(5)

    assert answer["removed"] is True
    assert [job["detail"] for job in answer["queue"]] == ["first.mp4, from episode.mp4"]
    assert encode.written == ["first.mp4"]
    assert not (tmp_path / "second.mp4").exists()


def test_the_running_job_is_not_taken_out_of_the_queue(bridge):
    """It is cancelled instead, and the answer says so: taking it out would
    leave the encode running with nothing on screen listing it."""
    held = HeldJob(bridge)

    answer = bridge.remove_job(held.job.id)

    assert answer["removed"] is False
    assert "Cancel it instead" in answer["reason"]
    assert [job["running"] for job in answer["queue"]] == [True]


def test_removing_a_job_that_has_already_finished_says_nothing(bridge):
    """The x pressed as the job left the queue. The list redrawn without it
    says everything there is to say."""
    answer = bridge.remove_job(404)

    assert answer["removed"] is False
    assert answer["reason"] is None


def test_a_waiting_job_moved_up_runs_sooner(bridge, monkeypatch, tmp_path):
    """The pack wanted tonight, ahead of the one queued before it."""
    encode = FakeEncode()
    queued_exports(
        bridge, monkeypatch, tmp_path, ["first.mp4", "second.mp4", "third.mp4"], encode
    )
    assert encode.running.wait(5)
    third = bridge._queue.waiting()[-1].id

    moved = bridge.move_job(third, -1)
    encode.release()
    assert bridge._queue.wait(5)

    assert moved["moved"] is True
    assert [job["detail"] for job in moved["queue"]] == [
        "first.mp4, from episode.mp4",
        "third.mp4, from episode.mp4",
        "second.mp4, from episode.mp4",
    ]
    assert encode.written == ["first.mp4", "third.mp4", "second.mp4"]


def test_a_job_is_not_moved_past_the_ends_of_the_queue(bridge):
    held = HeldJob(bridge, detail="running.mp4")
    waiting = HeldJob(bridge, detail="waiting.mp4", waits=True)

    assert bridge.move_job(waiting.job.id, -1)["moved"] is False
    assert bridge.move_job(waiting.job.id, 1)["moved"] is False
    assert bridge.move_job(held.job.id, 1)["moved"] is False
    assert [job["detail"] for job in bridge._queue_payload()["queue"]] == [
        "running.mp4",
        "waiting.mp4",
    ]


def test_the_queue_says_what_each_job_is_so_the_page_can_draw_it(bridge):
    """One row per job: what it is, the one line of detail under it, and
    whether it is the one running."""
    HeldJob(bridge, kind="export", title="Export scene pack", detail="jamie-pack.mp4")

    listed = bridge._queue_payload()["queue"]

    assert listed[0]["kind"] == "export"
    assert listed[0]["title"] == "Export scene pack"
    assert listed[0]["detail"] == "jamie-pack.mp4"
    assert listed[0]["running"] is True and listed[0]["stopping"] is False
    assert listed[0]["id"]


def test_a_job_asked_to_stop_says_so_until_it_has(bridge):
    """An export finishes the cut it is in the middle of first, and a Cancel
    that looks ignored gets pressed again."""
    HeldJob(bridge)

    bridge.cancel()

    assert bridge._queue_payload()["queue"][0]["stopping"] is True


def test_the_same_scan_is_not_queued_twice(bridge, monkeypatch, tmp_path):
    """Pressing Scan twice is the obvious way to ask for it, and the second
    read would find exactly what the first is finding, hours later."""
    monkeypatch.setattr(web, "scan", lambda *a, **k: make_scan_result())
    monkeypatch.setattr(bridge, "_start_preview", lambda: None)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"not really a video")
    HeldJob(bridge)
    assert bridge.start_scan(str(video), "live", 0.5)["started"] is True

    again = bridge.start_scan(str(video), "live", 0.5)

    assert again["started"] is False
    assert "already in the queue" in again["reason"]
    assert [job["detail"] for job in again["queue"]].count("clip.mp4") == 1


def test_a_video_already_on_its_way_to_a_tab_is_not_scanned_twice(
    bridge, monkeypatch, tmp_path
):
    """One tab per video (#71), so a second scan of it queued behind the
    first would only undo the first when it arrived. Said, rather than
    queued."""
    monkeypatch.setattr(bridge, "_start_preview", lambda: None)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"not really a video")
    HeldJob(bridge)
    assert bridge.start_scan(str(video), "live", 0.5)["started"] is True

    again = bridge.start_scan(str(video), "live", 1.0)

    assert again["started"] is False
    assert "clip.mp4 is already being scanned" in again["reason"]


def test_a_video_scanned_again_at_another_interval_is_queued_once_its_first_is_done(
    bridge, monkeypatch, tmp_path
):
    """Not forever: a scan at another interval finds different people, and
    replaces its tab when it arrives."""
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"not really a video")
    monkeypatch.setattr(web, "scan", lambda *a, **k: make_scan_result(str(video)))
    HeldJob(bridge)
    bridge.start_scan(str(video), "live", 0.5)
    bridge._scan_worker(video, ScanSettings())
    bridge._tab_for(video).job = None

    assert bridge.start_scan(str(video), "live", 1.0)["started"] is True


def test_two_exports_to_one_file_are_refused(bridge, monkeypatch, tmp_path):
    """The second would overwrite the first without a word -- an encode that
    ran for half an hour, gone -- so the name has to be changed first."""
    encode = FakeEncode(hold="out.mp4")
    queued_exports(bridge, monkeypatch, tmp_path, ["out.mp4"], encode)
    # Running, not still waiting for the queue's thread to take it up: on a
    # busy machine it could be either, and the count below says which.
    assert encode.running.wait(5), "the first export never started"

    refused = bridge.start_export(str(tmp_path), "out.mp4", "libx264", "Standard")

    assert refused["started"] is False
    assert "out.mp4" in refused["reason"] and "name" in refused["reason"]
    assert refused["waiting"] == 0

    encode.release()
    assert bridge._queue.wait(5)
    assert encode.written == ["out.mp4"]


def test_the_page_draws_the_queue_and_can_act_on_every_row():
    """A queue nobody can see is a window that looks hung, and a row that
    cannot be acted on is a job that has to be sat through."""
    page = web._page()

    assert 'id="queue"' in page
    assert "window.onQueue" in page
    # Cancel the one running; move a waiting one either way, or take it out.
    assert "pywebview.api.cancel(" in page
    assert "pywebview.api.move_job(" in page
    assert "pywebview.api.remove_job(" in page
    assert "data-up=" in page and "data-down=" in page and "data-drop=" in page
    # Export is no longer disabled while a job runs: that is how the second
    # reel is asked for while the first is being cut.
    locked = page.split("const LOCKED")[1].split("\n")[0]
    assert "exportBtn" not in locked


def test_the_footage_a_queued_export_will_cut_is_not_closed_under_it(
    bridge, monkeypatch, tmp_path
):
    """Closing a video's tab lets go of its footage, as a new scan replacing
    it once did there and then. With a queue that footage can still be what
    a queued export is going to cut, so the close waits for the last job
    needing it."""
    source = ClosingSource()
    first = make_scan_result(source=source)
    encode = FakeEncode(hold="out.mp4")
    monkeypatch.setattr(bridge, "_start_preview", lambda: None)
    monkeypatch.setattr(bridge, "_ensure_source_available", lambda: True)
    monkeypatch.setattr(web, "export", encode)
    monkeypatch.setattr(web, "scan", lambda *a, **k: make_scan_result("/videos/next.mp4"))
    bridge._scan_result = first
    bridge.select_person(0, "")
    bridge.start_export(str(tmp_path), "out.mp4", "libx264", "Standard")
    assert encode.running.wait(5)

    # A scan of another video finishes while the export is still running,
    # and the first video's tab is closed.
    bridge._scan_worker(Path("/videos/next.mp4"), ScanSettings())
    assert source.closed == 0, "a scan arriving in another tab closed this one"
    bridge.close_tab("/videos/documentary.mp4")

    assert bridge._scan_result is not first
    assert source.closed == 0, "the footage the queued export cuts was closed"

    encode.release()
    assert bridge._queue.wait(5)
    assert source.closed == 1


# ------------------------------------------------------------------- folder


def folder_person(index: int, vector, name=None, detections=10) -> Person:
    vector = np.asarray(vector, dtype=np.float32)
    vector = vector / np.linalg.norm(vector)
    observations = [
        FaceObservation(
            embedding=vector,
            detection=FaceDetection(
                box=BoundingBox(x_min=0, y_min=0, x_max=80, y_max=80), confidence=0.9
            ),
            face_crop=np.zeros((80, 80, 3), dtype=np.uint8),
            source_timestamp=10.0 + step,
            # As every real face has: the people library keeps faces by
            # the model that made them.
            embedding_space="arcface-w600k-r50",
        )
        for step in range(3)
    ]
    return Person(
        index=index,
        thumbnail=Image.new("RGB", (32, 32)),
        detection_count=detections,
        first_seen=10.0,
        last_seen=12.0,
        group=FaceIdentityGroup(
            group_id=index, observations=observations, representative_embedding=vector
        ),
        name=name,
    )


def make_folder():
    from app.ui.folder import FolderScan

    def video(name, *people):
        return ScanResult(
            video_path=Path("/season-1") / name,
            video_duration=120.0,
            sample_interval=0.5,
            people=list(people),
            # As any scan made since v1.17.0 carries them, so a pack and the
            # longest one that could be made need no read of the footage.
            shots=fake_shots(),
        )

    return FolderScan(
        videos=[
            # The lead in both; in e2 their card is split, so e2's second
            # card is a question rather than a link.
            video("e1.mp4", folder_person(0, [1, 0, 0], detections=40), folder_person(1, [0, 1, 0])),
            video(
                "e2.mp4",
                folder_person(0, [1, 0, 0], detections=30),
                folder_person(1, [0.6, 0, 0.8], detections=5),
            ),
        ],
        settings=ScanSettings.for_mode("live"),
    )


@pytest.fixture
def with_folder(bridge):
    bridge.window = FakeWindow()
    bridge._folder = make_folder()
    bridge._rebuild_cast()
    return bridge


def test_a_folder_scan_needs_a_folder(bridge, tmp_path):
    video = tmp_path / "e1.mp4"
    video.write_bytes(b"x")

    assert bridge.start_folder_scan(str(video), "live", 0.5)["started"] is False
    assert bridge.start_folder_scan("", "live", 0.5)["started"] is False


def test_pressing_scan_on_a_folder_uses_the_mode_s_own_settings(bridge, tmp_path, monkeypatch):
    started = []
    monkeypatch.setattr(bridge, "_start", lambda target, *args, **about: started.append((target, args)))

    assert bridge.start_folder_scan(str(tmp_path), "animation", 1.0)["started"] is True

    target, (path, settings) = started[0]
    assert target == bridge._folder_worker
    assert path == tmp_path
    assert settings == ScanSettings.for_mode("animation", sample_interval=1.0)


def test_a_scanned_folder_is_drawn_as_its_cast(bridge, tmp_path, monkeypatch):
    bridge.window = FakeWindow()
    monkeypatch.setattr(web, "scan_folder", lambda *args, **kwargs: make_folder())

    bridge._folder_worker(tmp_path, ScanSettings.for_mode("live"))

    drawn = bridge.window.emitted("onFolderScanned")
    assert drawn["videoCount"] == 2
    assert drawn["videos"] == ["e1.mp4", "e2.mp4"]
    lead = drawn["people"][0]
    assert lead["detections"] == 70
    assert lead["videos"] == 2
    assert [face["video"] for face in lead["faces"]] == ["e1.mp4", "e2.mp4"]
    assert lead["thumbnail"].startswith("data:image/jpeg;base64,")
    assert len(drawn["questions"]) == 1
    question = drawn["questions"][0]
    assert {question["first"]["video"], question["second"]["video"]} == {"e1.mp4", "e2.mp4"}


def test_saying_yes_joins_the_two_cards_into_one_person(with_folder):
    before = len(with_folder._cast)

    answered = with_folder.answer_question(0, True)

    assert answered["applied"] is True
    assert len(answered["people"]) == before - 1
    assert answered["questions"] == []
    assert answered["people"][0]["detections"] == 75


def test_saying_no_keeps_them_apart_and_stops_asking(with_folder):
    answered = with_folder.answer_question(0, False)

    assert answered["applied"] is True
    assert answered["questions"] == []
    assert len(answered["people"]) == 3


def test_a_stale_question_is_refused_rather_than_misapplied(with_folder):
    with_folder.answer_question(0, True)
    assert with_folder.answer_question(0, True)["applied"] is False


def test_choosing_a_person_describes_their_reel_across_the_folder(with_folder, monkeypatch):
    monkeypatch.setattr(with_folder, "_start_cast_preview", lambda: None)

    chosen = with_folder.select_cast_person(0, "")

    assert chosen["accepted"] is True
    assert chosen["videos"] == 2
    assert chosen["cuts"] >= 2
    assert chosen["filename"] == "season-1-person-1.mp4"
    assert "from 2 videos" in chosen["summary"]


def test_clicking_the_chosen_person_again_clears_the_choice(with_folder, monkeypatch):
    monkeypatch.setattr(with_folder, "_start_cast_preview", lambda: None)
    with_folder.select_cast_person(0, "")

    assert with_folder.select_cast_person(0, "")["indexes"] == []
    assert with_folder._cast_selected is None


def test_the_choice_follows_the_person_when_an_answer_reorders_the_cast(with_folder, monkeypatch):
    monkeypatch.setattr(with_folder, "_start_cast_preview", lambda: None)
    with_folder.select_cast_person(0, "")
    lead = {(v, c.index) for v, c in with_folder._cast_selected.appearances}

    answered = with_folder.answer_question(0, True)

    now = {(v, c.index) for v, c in with_folder._cast_selected.appearances}
    assert lead < now
    assert answered["selected"] == [with_folder._cast_selected.index]


def test_naming_a_person_names_them_in_every_video(with_folder, monkeypatch):
    monkeypatch.setattr(with_folder, "_start_cast_preview", lambda: None)
    named_with = []

    def fake_name(folder, person, name):
        named_with.append((person.index, name))
        from app.ui.folder import FolderScan

        videos = []
        for result in folder.videos:
            people = [
                Person(**{**p.__dict__, "name": name})
                if any(c is p for _, c in person.appearances)
                else p
                for p in result.people
            ]
            videos.append(ScanResult(**{**result.__dict__, "people": people}))
        return FolderScan(videos=videos, settings=folder.settings)

    monkeypatch.setattr(web, "name_cast_person", fake_name)
    with_folder.select_cast_person(0, "")

    named = with_folder.name_cast_person("Lead")

    assert named_with == [(0, "Lead")]
    assert named["note"] == "Named them Lead in 2 videos."
    assert named["people"][0]["label"] == "Lead"


def test_naming_needs_a_chosen_person(with_folder):
    assert with_folder.name_cast_person("Lead")["applied"] is False


def test_a_folder_export_needs_a_chosen_person(with_folder):
    assert with_folder.start_folder_export("/tmp", "reel.mp4", "libx264", "High")["started"] is False


def test_a_folder_export_reports_what_was_left_out(with_folder, monkeypatch, tmp_path):
    monkeypatch.setattr(with_folder, "_start_cast_preview", lambda: None)
    with_folder.select_cast_person(0, "")
    monkeypatch.setattr(
        web,
        "export_cast",
        lambda folder, person, output, **kwargs: (None, [(Path("/season-1/e2.mp4"), "it is 25.000fps")]),
    )

    run_folder_export(with_folder, tmp_path / "lead.mp4")

    exported = with_folder.window.emitted("onExported")
    assert exported["path"] == str(tmp_path / "lead.mp4")
    assert exported["leftOut"] == [{"video": "e2.mp4", "reason": "it is 25.000fps"}]


def test_the_cast_is_not_edited_while_a_job_runs(with_folder):
    """Choosing somebody is allowed -- that is how a second reel is queued
    -- but anything that changes who the people are waits."""
    HeldJob(with_folder)

    assert with_folder.select_cast_person(0, "")["accepted"] is True
    assert with_folder.answer_question(0, True)["applied"] is False
    assert with_folder.name_cast_person("Lead")["applied"] is False
    assert with_folder.edit_cast("merge")["applied"] is False


def test_the_page_and_the_bridge_agree_on_every_call_and_event():
    """The page calls Python by name and Python calls the page by name, and
    neither side fails loudly when the other does not have it: a missing
    bridge method is a button that does nothing, and an event with no
    handler is a scan that never finishes on screen."""
    import re

    page = Path(web.__file__).with_name("window.html").read_text(encoding="utf-8")
    bridge_source = Path(web.__file__).read_text(encoding="utf-8")

    called = set(re.findall(r"pywebview\.api\.(\w+)", page))
    assert called, "found no calls; the pattern is stale"
    assert {name for name in called if not callable(getattr(web.Bridge, name, None))} == set()

    emitted = set(re.findall(r'_emit\(\s*"(\w+)"', bridge_source)) | {"onStatus"}
    handled = set(re.findall(r"window\.(on\w+)\s*=", page))
    assert emitted - handled == set()


def test_scanning_another_video_does_not_keep_the_last_video_s_file_name(bridge, monkeypatch):
    """The window forgot its own suggestion when a new scan finished, so the
    old one looked typed by hand and was kept: a reel of the second video
    saved under the first video's name. Found by exporting from the window."""
    bridge.window = FakeWindow()
    monkeypatch.setattr(bridge, "_start_preview", lambda: None)

    monkeypatch.setattr(web, "scan", lambda *a, **k: make_scan_result("/videos/first.mp4"))
    bridge._scan_worker(Path("/videos/first.mp4"), ScanSettings())
    box = bridge.select_person(0, "")["filename"]
    assert box == "first-person-1.mp4"

    monkeypatch.setattr(web, "scan", lambda *a, **k: make_scan_result("/videos/second.mp4"))
    bridge._scan_worker(Path("/videos/second.mp4"), ScanSettings())
    # The second video's own tab, opened with the first one's name still in
    # the box: it is a suggestion, so it does not follow it there.
    opened = bridge.open_tab("/videos/second.mp4", box)

    assert opened["filename"] == "reel.mp4"
    assert bridge.select_person(0, opened["filename"])["filename"] == "second-person-1.mp4"
    # And back on the first, the name it was left with.
    assert bridge.open_tab("/videos/first.mp4", "second-person-1.mp4")["filename"] == box


def test_a_folder_after_a_video_does_not_keep_the_video_s_file_name(bridge, monkeypatch, tmp_path):
    bridge.window = FakeWindow()
    monkeypatch.setattr(bridge, "_start_preview", lambda: None)
    monkeypatch.setattr(bridge, "_start_cast_preview", lambda: None)
    monkeypatch.setattr(web, "scan", lambda *a, **k: make_scan_result("/videos/first.mp4"))
    bridge._scan_worker(Path("/videos/first.mp4"), ScanSettings())
    box = bridge.select_person(0, "")["filename"]

    monkeypatch.setattr(web, "scan_folder", lambda *a, **k: make_folder())
    bridge._folder_worker(tmp_path, ScanSettings.for_mode("live"))

    assert bridge.select_cast_person(0, box)["filename"] == "season-1-person-1.mp4"


def test_choosing_a_person_says_what_was_left_out_as_already_shown(with_folder, monkeypatch):
    from app.video.repeats import Repeat

    monkeypatch.setattr(with_folder, "_start_cast_preview", lambda: None)
    # e2's opening repeats e1's, where the lead is at 10-12s in both.
    with_folder._folder.repeats = {(1, 0): [Repeat(0.0, 60.0, 0.0, 120)]}

    chosen = with_folder.select_cast_person(0, "")

    assert chosen["repeated"] is not None
    assert chosen["videos"] == 1


def test_an_answered_question_is_not_asked_again_after_reopening(bridge, monkeypatch, tmp_path):
    """Answers lasted only as long as the window. Now the folder remembers."""
    from app.ui.folder import FolderScan

    folder = tmp_path / "season-1"
    folder.mkdir()
    made = make_folder()
    videos = []
    for result in made.videos:
        path = folder / result.video_path.name
        path.write_bytes(path.name.encode())
        videos.append(ScanResult(**{**result.__dict__, "video_path": path}))
    on_disk = FolderScan(videos=videos, settings=made.settings)

    bridge.window = FakeWindow()
    monkeypatch.setattr(web, "scan_folder", lambda *a, **k: on_disk)
    bridge._folder_worker(folder, ScanSettings.for_mode("live"))
    assert len(bridge.window.emitted("onFolderScanned")["questions"]) == 1
    bridge.answer_question(0, False)

    reopened = web.Bridge()
    reopened.window = FakeWindow()
    reopened._folder_worker(folder, ScanSettings.for_mode("live"))

    assert reopened.window.emitted("onFolderScanned")["questions"] == []


# ------------------------------------- several videos chosen at once (#73)


@pytest.fixture
def two_videos(tmp_path):
    """Two videos in two folders, as the file dialog hands them over."""
    paths = []
    for folder, name in (("show-a", "e3.mp4"), ("show-b", "e7.mp4")):
        (tmp_path / folder).mkdir()
        paths.append(tmp_path / folder / name)
        paths[-1].write_bytes(b"x")
    return paths


def test_the_dialog_takes_one_video_or_several(bridge, two_videos):
    asked = {}

    class Dialog(FakeWindow):
        def create_file_dialog(self, *args, **kwargs):
            asked.update(kwargs)
            return [str(path) for path in two_videos]

    bridge.window = Dialog()
    chosen = bridge.choose_video()

    assert asked["allow_multiple"] is True
    assert chosen["paths"] == [str(path) for path in two_videos]
    assert chosen["path"] == str(two_videos[0])


def test_a_cancelled_dialog_chooses_nothing(bridge):
    bridge.window = FakeWindow(dialog=None)

    assert bridge.choose_video() == {"paths": [], "path": None}


def test_scanning_several_videos_queues_one_scan_each_into_a_tab_each(bridge, two_videos):
    HeldJob(bridge)

    answer = bridge.start_scans([str(path) for path in two_videos], "animation", 1.0)

    assert answer["started"] is True and answer["queued"] == 2
    assert [job["detail"] for job in answer["queue"]] == ["reel.mp4", "e3.mp4", "e7.mp4"]
    assert [(t["name"], t["state"], t["type"]) for t in answer["tabs"]] == [
        ("e3.mp4", "waiting", "Animation"),
        ("e7.mp4", "waiting", "Animation"),
    ]
    # The first is the one on screen: nothing else was.
    assert [t["active"] for t in answer["tabs"]] == [True, False]


def test_each_video_is_scanned_as_the_type_asked_for(bridge, two_videos, monkeypatch):
    started = []
    monkeypatch.setattr(
        bridge, "_start", lambda target, *args, **about: started.append(args) or None
    )

    bridge.start_scans([str(path) for path in two_videos], "animation", 1.0)

    assert [settings.mode for _, settings in started] == ["animation", "animation"]
    assert [settings.sample_interval for _, settings in started] == [1.0, 1.0]


def test_a_video_already_on_its_way_is_passed_over_and_the_rest_queued(bridge, two_videos):
    HeldJob(bridge)
    bridge.start_scans([str(two_videos[0])], "live", 0.5)

    answer = bridge.start_scans([str(path) for path in two_videos], "live", 1.0)

    assert answer["started"] is True and answer["queued"] == 1
    assert answer["note"] == "e3.mp4 is already being scanned. Queued the other one."
    assert [job["detail"] for job in answer["queue"]] == ["reel.mp4", "e3.mp4", "e7.mp4"]


def test_nothing_to_scan_says_why(bridge, two_videos):
    HeldJob(bridge)
    bridge.start_scans([str(path) for path in two_videos], "live", 0.5)

    again = bridge.start_scans([str(path) for path in two_videos], "live", 0.5)

    assert again["started"] is False
    assert again["reason"] == "e3.mp4 is already in the queue. e7.mp4 is already in the queue."
    assert bridge.start_scans([], "live", 0.5)["reason"] == "Choose a video first."


def test_videos_with_work_on_them_are_asked_about_once(bridge, two_videos, monkeypatch):
    monkeypatch.setattr(bridge, "_start_preview", lambda: None)
    for path in two_videos:
        monkeypatch.setattr(web, "scan", lambda *a, _path=path, **k: make_scan_result(str(_path)))
        bridge._scan_worker(path, ScanSettings())
        bridge.open_tab(str(path))
        bridge.select_person(0, "")
    asked = []

    class Asking(FakeWindow):
        def create_confirmation_dialog(self, title, message):
            asked.append((title, message))
            return False

    bridge.window = Asking()

    declined = bridge.start_scans([str(path) for path in two_videos], "live", 1.0)

    assert declined["started"] is False and declined["reason"] is None
    assert len(asked) == 1
    assert asked[0][0] == "Scan 2 videos again?"
    assert "e3.mp4, e7.mp4" in asked[0][1]


def test_scan_says_which_types_are_ready(bridge, monkeypatch):
    class Missing:
        usable = False

        def describe(self):
            return "Needs the animation face model (downloaded on first scan)"

    class Ready:
        usable = True

    monkeypatch.setattr(web, "availability", lambda mode: Missing() if mode == "animation" else Ready())

    types = {t["id"]: t for t in bridge.scan_types()["types"]}

    assert types["live"]["ready"] is True and types["live"]["needs"] is None
    assert types["animation"]["ready"] is False
    assert "downloaded on first scan" in types["animation"]["needs"]
    assert types["animation"]["label"] == "Animation"


# ----------------------------------- the order a folder's reel is joined in


@pytest.fixture
def season(bridge, tmp_path, monkeypatch):
    """A folder of two episodes, scanned: e3 then e7, in name order."""
    from app.ui import folder as folder_module

    folder = tmp_path / "season"
    folder.mkdir()
    for name in ("e3.mp4", "e7.mp4"):
        (folder / name).write_bytes(b"x")
    monkeypatch.setattr(folder_module, "scan", lambda path, **kwargs: one_scan(path))
    monkeypatch.setattr(folder_module, "find_folder_repeats", lambda *a, **k: {})
    monkeypatch.setattr(bridge, "_start_cast_preview", lambda: None)
    bridge._folder_worker(folder, ScanSettings.for_mode("live"))
    bridge.paths = [folder / "e3.mp4", folder / "e7.mp4"]
    return bridge


def one_scan(path: Path) -> ScanResult:
    """A scan of a real path, with the same lead in every video."""
    return ScanResult(
        video_path=path,
        video_duration=120.0,
        sample_interval=0.5,
        people=[folder_person(0, [1, 0, 0], detections=40), folder_person(1, [0, 1, 0])],
        shots=fake_shots(),
    )


def test_a_scanned_folder_lists_its_videos_in_the_order_they_are_joined(season):
    scanned = season.window.emitted("onFolderScanned")

    assert [v["name"] for v in scanned["inSet"]] == ["e3.mp4", "e7.mp4"]
    assert [v["folder"] for v in scanned["inSet"]] == ["season", "season"]


def test_moving_a_video_down_the_folder_moves_it_down_the_reel(season):
    moved = season.move_folder_video(str(season.paths[0]), 1)

    assert moved["moved"] is True
    assert [v["name"] for v in moved["inSet"]] == ["e7.mp4", "e3.mp4"]
    # The set itself is in the new order, which is what an export cuts.
    assert moved["videos"] == ["e7.mp4", "e3.mp4"]
    assert [r.video_path.name for r in season._folder.videos] == ["e7.mp4", "e3.mp4"]
    assert "e3.mp4 is now video 2 of 2" in moved["note"]


def test_moving_a_video_up_the_folder(season):
    moved = season.move_folder_video(str(season.paths[1]), -1)

    assert [v["name"] for v in moved["inSet"]] == ["e7.mp4", "e3.mp4"]


def test_the_reel_is_cut_in_the_order_the_folder_is_in(season, monkeypatch, tmp_path):
    """The promise of the whole thing: changing the order changes the order
    the cut joins the videos in."""
    cut = []

    def fake_export(folder, person, output, plans=None, **kwargs):
        cut.append([folder.videos[video].video_path.name for video, _ in plans])
        return None, []

    monkeypatch.setattr(web, "export_cast", fake_export)
    monkeypatch.setattr(season, "_start", lambda target, *args, **about: target(*args))
    season.select_cast_person(0, "")
    season.start_folder_export(str(tmp_path), "first.mp4", "libx264", "High")

    season.move_folder_video(str(season.paths[0]), 1)
    season.start_folder_export(str(tmp_path), "second.mp4", "libx264", "High")

    assert cut == [["e3.mp4", "e7.mp4"], ["e7.mp4", "e3.mp4"]]


def test_whoever_is_chosen_stays_chosen_when_the_order_changes(season):
    chosen = season.select_cast_person(0, "")
    assert chosen["videos"] == 2

    moved = season.move_folder_video(str(season.paths[0]), 1)

    assert moved["selected"] == [0]
    # Still the same person across both videos, and still the same reel.
    assert moved["chosen"]["videos"] == 2
    assert moved["chosen"]["cuts"] == chosen["cuts"]
    assert moved["chosen"]["reel"] == chosen["reel"]
    # Nobody typed in the name box, so nothing is put in it.
    assert moved["chosen"]["filename"] is None


def test_an_answer_about_a_card_follows_its_video_when_the_order_changes(season):
    """An answer is about two cards, and a card is a video's position in
    the set: an answer left where it was would be about another video."""
    from app.faces.cast import CardRef

    season._answers.record(CardRef(0, 1), CardRef(1, 1), same=True)

    season.move_folder_video(str(season.paths[0]), 1)

    assert frozenset({CardRef(1, 1), CardRef(0, 1)}) in season._answers.same


def test_the_first_video_cannot_move_up_and_the_last_cannot_move_down(season):
    assert season.move_folder_video(str(season.paths[0]), -1)["moved"] is False
    assert season.move_folder_video(str(season.paths[1]), 1)["moved"] is False
    assert [r.video_path.name for r in season._folder.videos] == ["e3.mp4", "e7.mp4"]


def test_a_video_not_in_the_folder_cannot_be_moved(season, tmp_path):
    assert season.move_folder_video(str(tmp_path / "e9.mp4"), 1)["moved"] is False


def test_nothing_moves_before_a_folder_is_scanned(bridge, tmp_path):
    assert bridge.move_folder_video(str(tmp_path / "e3.mp4"), 1)["reason"] == "Scan a folder first."


def test_the_order_is_not_changed_while_a_job_runs(season):
    HeldJob(season)

    refused = season.move_folder_video(str(season.paths[0]), 1)

    assert refused["moved"] is False
    assert [r.video_path.name for r in season._folder.videos] == ["e3.mp4", "e7.mp4"]


def test_the_page_numbers_the_folder_s_videos_and_offers_arrows_at_both_ends(tmp_path):
    """What the list under the toolbar looks like, rendered: the number is
    the video's place in the reel, and the arrows are how it is changed."""
    drawn = run_page(
        """
        state.view = "folder";
        state.inSet = [
          { path: "/s/e3.mp4", name: "e3.mp4", folder: "season" },
          { path: "/s/e7.mp4", name: "e7.mp4", folder: "season" },
          { path: "/s/e9.mp4", name: "e9.mp4", folder: "season" },
        ];
        drawPicks();
        const seen = { html: drawn().picks.innerHTML, hidden: drawn().picks.hidden };
        state.view = "video";
        drawPicks();
        seen.hiddenInVideo = drawn().picks.hidden;
        console.log(JSON.stringify(seen));
        """,
        tmp_path,
    )
    html = drawn["html"]

    assert drawn["hidden"] is False and drawn["hiddenInVideo"] is True
    assert '<span class="order">1</span>' in html
    assert '<span class="order">3</span>' in html
    assert html.count('data-move="/s/e7.mp4"') == 2
    assert "Joined in this order" in html
    # A folder's videos are the folder's: nothing to take out of it here.
    assert "data-remove" not in html
    # The first cannot go earlier and the last cannot go later, so those
    # two buttons are drawn dead rather than pressed and refused.
    first = html[html.index('data-move="/s/e3.mp4" data-dir="-1"'):]
    assert "disabled" in first[: first.index("</button>")]
    last = html[html.index('data-move="/s/e9.mp4" data-dir="1"'):]
    assert "disabled" in last[: last.index("</button>")]
    middle = html[html.index('data-move="/s/e7.mp4" data-dir="-1"'):]
    assert "disabled" not in middle[: middle.index("</button>")]


def test_the_arrow_keys_move_the_focused_video(tmp_path):
    """Pressing an arrow key in the list did nothing but sound macOS's
    alert: only the buttons were wired. Each video is focusable, and the
    keys move whichever has the focus."""
    seen = run_page(
        """
        state.view = "folder";
        state.inSet = [
          { path: "/s/e3.mp4", name: "e3.mp4", folder: "season" },
          { path: "/s/e7.mp4", name: "e7.mp4", folder: "season" },
        ];
        const asked = [];
        globalThis.pywebview = { api: {
          move_folder_video: async (path, dir) => { asked.push([path, dir]); return { moved: true, note: "Moved." }; },
        } };
        const press = async (key, path, busyNow) => {
          state.busy = busyNow || null;
          let claimed = false;
          await onPicksKey({
            key,
            target: { closest: () => ({ dataset: { path } }) },
            preventDefault: () => { claimed = true; },
          });
          return claimed;
        };
        (async () => {
          const result = {
            down: await press("ArrowDown", "/s/e3.mp4"),
            right: await press("ArrowRight", "/s/e3.mp4"),
            up: await press("ArrowUp", "/s/e7.mp4"),
            upAtTop: await press("ArrowUp", "/s/e3.mp4"),
            whileBusy: await press("ArrowDown", "/s/e3.mp4", "scan"),
            letter: await press("a", "/s/e3.mp4"),
          };
          drawPicks();
          result.asked = asked;
          result.html = drawn().picks.innerHTML;
          console.log(JSON.stringify(result));
        })();
        """,
        tmp_path,
    )

    assert seen["asked"] == [["/s/e3.mp4", 1], ["/s/e3.mp4", 1], ["/s/e7.mp4", -1]]
    # Claimed, so no alert sound, even where nothing can move.
    assert seen["down"] and seen["right"] and seen["up"]
    assert seen["upAtTop"] and seen["whileBusy"]
    assert seen["letter"] is False
    assert 'tabindex="0"' in seen["html"] and 'data-path="/s/e7.mp4"' in seen["html"]


# ------------------------------------------------------ folder corrections


def test_two_people_chosen_make_one_reel_of_either(with_folder, monkeypatch):
    monkeypatch.setattr(with_folder, "_start_cast_preview", lambda: None)
    one = with_folder.select_cast_person(0, "")
    both = with_folder.select_cast_person(1, one["filename"])

    assert both["indexes"] == [0, 1]
    assert both["detections"] == one["detections"] + with_folder._cast[1].detection_count
    assert both["filename"] == "season-1-person-1+person-2.mp4"


def test_merging_two_people_keeps_them_as_one(with_folder, monkeypatch):
    monkeypatch.setattr(with_folder, "_start_cast_preview", lambda: None)
    before = len(with_folder._cast)
    with_folder.select_cast_person(0, "")
    with_folder.select_cast_person(1, "")

    merged = with_folder.edit_cast("merge")

    assert merged["applied"] is True
    assert len(merged["people"]) == before - 1
    # Still chosen, as the one person they now are.
    assert len(merged["selected"]) == 1


def test_merging_people_with_different_names_is_refused(with_folder, monkeypatch):
    monkeypatch.setattr(with_folder, "_start_cast_preview", lambda: None)
    from app.ui.folder import CastPerson

    with_folder._cast_chosen = [
        CastPerson(**{**with_folder._cast[0].__dict__, "name": "Lead"}),
        CastPerson(**{**with_folder._cast[1].__dict__, "name": "Friend"}),
    ]

    refused = with_folder.edit_cast("merge")

    assert refused["applied"] is False
    assert "different names" in refused["reason"]


def test_splitting_shows_one_face_per_card_and_separates_those_picked(with_folder, monkeypatch):
    monkeypatch.setattr(with_folder, "_start_cast_preview", lambda: None)
    lead = with_folder._cast[0]
    assert len(lead.appearances) == 2

    offered = with_folder.cards_of_cast(lead.index)
    assert [c["video"] for c in offered["cards"]] == ["e1.mp4", "e2.mp4"]

    with_folder.select_cast_person(lead.index, "")
    split = with_folder.edit_cast("split", [offered["cards"][1]["card"]])

    assert split["applied"] is True
    assert all(p["videos"] == 1 for p in split["people"] if p["detections"] in (40, 30))


def test_splitting_off_every_face_is_refused(with_folder, monkeypatch):
    monkeypatch.setattr(with_folder, "_start_cast_preview", lambda: None)
    lead = with_folder._cast[0]
    with_folder.select_cast_person(lead.index, "")
    every = [c["card"] for c in with_folder.cards_of_cast(lead.index)["cards"]]

    assert with_folder.edit_cast("split", every)["applied"] is False


def test_discarding_removes_the_person_from_every_video(with_folder, monkeypatch):
    monkeypatch.setattr(with_folder, "_start_cast_preview", lambda: None)
    calls = []

    def fake_edit(result, settings, operation, indexes, name=None):
        calls.append((result.video_path.name, operation, indexes))
        people = [p for p in result.people if p.index not in indexes]
        people = [Person(**{**p.__dict__, "index": i}) for i, p in enumerate(people)]
        return ScanResult(**{**result.__dict__, "people": people})

    from app.ui import folder as folder_module

    monkeypatch.setattr(folder_module, "apply_edit", fake_edit)
    with_folder.select_cast_person(0, "")

    discarded = with_folder.edit_cast("discard")

    assert discarded["applied"] is True
    assert calls == [("e1.mp4", "discard", [0]), ("e2.mp4", "discard", [0])]
    assert discarded["selected"] == []


# -------------------------------------------------- names from earlier videos


def _library_knows(name, vector):
    from app.faces import library

    group = folder_person(0, vector).group
    group.name = name
    library.remember("an-earlier-video", [group])


def test_a_scan_offers_names_from_earlier_videos(bridge):
    _library_knows("Jamie", [1, 0, 0])
    result = ScanResult(
        video_path=Path("/videos/s2e1.mp4"), video_duration=60.0, sample_interval=0.5,
        people=[folder_person(0, [0, 1, 0]), folder_person(1, [0.95, 0.05, 0])],
    )

    drawn = bridge._scan_payload(result)

    assert [p["suggestion"] for p in drawn["people"]] == [None, "Jamie"]
    assert drawn["people"][1]["name"] is None


def test_not_them_keeps_that_name_off_that_card(bridge):
    _library_knows("Jamie", [1, 0, 0])
    bridge._scan_result = ScanResult(
        video_path=Path("/videos/s2e1.mp4"), video_duration=60.0, sample_interval=0.5,
        people=[folder_person(0, [0.95, 0.05, 0])],
    )

    declined = bridge.decline_suggestion(0, "Jamie")

    assert declined["applied"] is True
    assert declined["people"][0]["suggestion"] is None


def test_a_scan_read_past_damage_says_where(bridge):
    import dataclasses

    result = dataclasses.replace(make_scan_result("/videos/e2.mp4"), damaged=[(6.83, 8.13)])

    payload = bridge._scan_payload(result)

    assert payload["damage"] == (
        "e2.mp4 is damaged at 0:06\u20130:08; that part couldn't be read, "
        "so it has no faces and a reel leaves it out."
    )
    assert bridge._scan_payload(make_scan_result())["damage"] is None


def test_the_folder_says_which_of_its_videos_are_damaged(with_folder):
    import dataclasses

    videos = with_folder._folder.videos
    videos[1] = dataclasses.replace(videos[1], damaged=[(6.83, 8.13)])

    drawn = with_folder._cast_payload()

    assert drawn["damaged"] == [
        "e2.mp4 is damaged at 0:06\u20130:08; that part couldn't be read, "
        "so it has no faces and a reel leaves it out."
    ]


def test_a_person_in_a_folder_is_offered_a_name_from_elsewhere(with_folder):
    _library_knows("Lead", [1, 0, 0])

    drawn = with_folder._cast_payload()

    lead = next(p for p in drawn["people"] if p["detections"] == 75 or p["videos"] == 2 and p["detections"] >= 70)
    assert lead["suggestion"] == "Lead"
    assert all(p["suggestion"] is None for p in drawn["people"] if p is not lead)


def test_not_them_in_a_folder_keeps_the_name_off_every_card_of_that_person(with_folder):
    _library_knows("Lead", [1, 0, 0])
    lead = with_folder._cast[0]

    declined = with_folder.decline_cast_suggestion(lead.index, "Lead")

    assert all(p["suggestion"] is None for p in declined["people"])


# A scan arriving, the way the queue delivers it: its cards are named from
# the library before anyone sees them (#77). Vectors as above; [1, 0, 0]
# and [0.95, 0.05, 0] score 0.999 against each other, past live action's
# 0.60.


def _arrives(bridge, monkeypatch, path, *people):
    made = ScanResult(
        video_path=Path(path), video_duration=60.0, sample_interval=0.5, people=list(people),
    )
    monkeypatch.setattr(web, "scan", lambda *a, **k: made)
    monkeypatch.setattr(bridge, "_start_preview", lambda: None)
    # There is no footage here to measure faces against; their size has
    # its own tests in test_ui_worker.py.
    monkeypatch.setattr(web, "small_cards", lambda *a: set())
    bridge._scan_worker(Path(path), ScanSettings())


def test_a_scan_names_someone_from_another_video_and_says_so(bridge, monkeypatch):
    _library_knows("Jamie", [1, 0, 0])

    _arrives(bridge, monkeypatch, "/videos/s2e1.mp4", folder_person(0, [0, 1, 0]), folder_person(1, [0.95, 0.05, 0]))

    shown = bridge.window.emitted("onScanned")
    assert [p["name"] for p in shown["people"]] == [None, "Jamie"]
    assert shown["named"] == ["Jamie"]


def test_their_other_card_is_offered_the_name(bridge, monkeypatch):
    """One person split over two cards: the best is named, the other asks."""
    _library_knows("Jamie", [1, 0, 0])

    _arrives(bridge, monkeypatch, "/videos/s2e1.mp4", folder_person(0, [1, 0, 0]), folder_person(1, [0.9, 0.3, 0]))

    shown = bridge.window.emitted("onScanned")
    assert [p["name"] for p in shown["people"]] == ["Jamie", None]
    assert shown["people"][1]["suggestion"] == "Jamie"


def test_a_scan_finishing_behind_another_tab_says_who_it_named(bridge, monkeypatch):
    _arrives(bridge, monkeypatch, "/videos/s2e1.mp4", folder_person(0, [0, 1, 0]))
    _library_knows("Jamie", [1, 0, 0])
    bridge._tabs.append(web._VideoTab(path=Path("/videos/s2e2.mp4"), state="waiting"))

    _arrives(bridge, monkeypatch, "/videos/s2e2.mp4", folder_person(0, [0.95, 0.05, 0]))

    said = [json.loads(c[len("onStatus("):-1])["text"] for c in bridge.window.calls if c.startswith("onStatus(")]
    assert any("Named Jamie, as in your other videos." in text for text in said)


def test_clearing_a_name_given_by_itself_keeps_it_off_that_card(bridge, monkeypatch):
    _library_knows("Jamie", [1, 0, 0])
    _arrives(bridge, monkeypatch, "/videos/s2e1.mp4", folder_person(0, [0.95, 0.05, 0]))
    bridge.select_person(0, "")
    bridge._queue.wait(5)  # the shot search choosing someone starts

    cleared = bridge.edit_people("rename", [], "")

    assert cleared["people"][0]["name"] is None
    assert cleared["people"][0]["suggestion"] is None
    again, named = bridge._name_known(bridge._scan_result, bridge._scan_settings)
    assert named == [] and again.people[0].name is None


def _seen_at(index, vector, at, name=None):
    """A card whose faces are its own: folder_person's all share one
    moment, so a merge, or a name saved card by card, could not tell two
    of them apart."""
    import dataclasses

    made = folder_person(index, vector, name=name)
    made.group.observations = [
        dataclasses.replace(seen, source_timestamp=at + step)
        for step, seen in enumerate(made.group.observations)
    ]
    return dataclasses.replace(made, first_seen=at, last_seen=at + 2)


def test_names_put_on_behind_another_tab_are_said_when_it_is_opened(bridge, monkeypatch):
    """The status line it was said in is soon the next scan's, so the tab
    says it once when opened, and under its cards for as long as it lasts."""
    _arrives(bridge, monkeypatch, "/videos/s2e1.mp4", folder_person(0, [0, 1, 0]))
    _library_knows("Jamie", [1, 0, 0])
    bridge._tabs.append(web._VideoTab(path=Path("/videos/s2e2.mp4"), state="waiting"))
    _arrives(bridge, monkeypatch, "/videos/s2e2.mp4", folder_person(0, [0.95, 0.05, 0]))

    said = [json.loads(c[len("onStatus("):-1]) for c in bridge.window.calls if c.startswith("onStatus(")]
    assert said[-1]["named"] is True
    opened = bridge.open_tab("/videos/s2e2.mp4")
    bridge.open_tab("/videos/s2e1.mp4")
    again = bridge.open_tab("/videos/s2e2.mp4")

    assert opened["named"] == ["Jamie"] and opened["video"]["autoNamed"] == ["Jamie"]
    assert again["named"] == [] and again["video"]["autoNamed"] == ["Jamie"]


def test_the_tab_shown_when_another_closes_is_named_as_opening_it_would_be(bridge, monkeypatch):
    _arrives(bridge, monkeypatch, "/videos/s2e1.mp4", folder_person(0, [0.95, 0.05, 0]))
    bridge._tabs.append(web._VideoTab(path=Path("/videos/s2e2.mp4"), state="waiting"))
    _arrives(bridge, monkeypatch, "/videos/s2e2.mp4", folder_person(0, [0, 1, 0]))
    bridge.open_tab("/videos/s2e2.mp4")
    _library_knows("Jamie", [1, 0, 0])

    closed = bridge.close_tab("/videos/s2e2.mp4")

    assert closed["path"] == "/videos/s2e1.mp4"
    assert closed["named"] == ["Jamie"]
    assert closed["video"]["people"][0]["name"] == "Jamie"


def test_a_name_cleared_stays_off_the_card_it_is_merged_into(bridge, monkeypatch):
    """Merging makes a new card, which the answers about the old ones used
    not to reach: Jamie went back on by himself."""
    _library_knows("Jamie", [1, 0, 0])
    _arrives(
        bridge, monkeypatch, "/videos/s2e1.mp4",
        _seen_at(0, [1, 0, 0], 10.0), _seen_at(1, [0.9, 0.3, 0], 20.0),
    )
    card_at = lambda at: next(p for p in bridge._scan_result.people if p.first_seen == at)
    assert card_at(10.0).name == "Jamie"

    bridge.select_person(card_at(10.0).index, "")
    bridge._queue.wait(5)
    bridge.edit_people("rename", [], "")
    bridge.decline_suggestion(card_at(20.0).index, "Jamie")
    bridge.select_person(card_at(20.0).index, "")
    merged = bridge.edit_people("merge")
    again, named = bridge._name_known(bridge._scan_result, bridge._scan_settings)

    assert merged["applied"] is True and len(merged["people"]) == 1
    assert merged["people"][0]["suggestion"] is None
    assert named == [] and again.people[0].name is None

    # Opened again tomorrow: only what the library kept is known.
    restarted = web.Bridge()
    try:
        tomorrow, named = restarted._name_known(bridge._scan_result, bridge._scan_settings)
        assert named == [] and tomorrow.people[0].name is None
        assert restarted._scan_payload(tomorrow)["people"][0]["suggestion"] is None
    finally:
        restarted.shutdown()
        restarted._queue.wait(5)


def test_a_named_card_is_not_offered_a_name(bridge):
    _library_knows("Jamie", [1, 0, 0])
    result = ScanResult(
        video_path=Path("/videos/s2e1.mp4"), video_duration=60.0, sample_interval=0.5,
        people=[folder_person(0, [0.95, 0.05, 0], name="Someone")],
    )
    result.people[0].group.name = "Someone"

    assert bridge._scan_payload(result)["people"][0]["suggestion"] is None


# -------------------------------------------------------------- the cut list
#
# Selecting a card has always said "14 cuts, about 4:31" and then asked the
# user to commit to all fourteen. These cover the third answer: the list
# itself, edited, and cut as edited.


# Four appearances far enough apart to stay four cuts, so dropping one
# leaves a reel rather than nothing.
APPEARANCES = [start + 0.5 * step for start in (10.0, 30.0, 50.0, 70.0) for step in range(5)]


def make_episode(*people) -> ScanResult:
    """A two-minute episode, with the shots a scan has carried since v1.17.0.

    A test about the older kind of kept scan patches `known_shots` to None
    over them.
    """
    return ScanResult(
        video_path=Path("/videos/episode.mp4"),
        video_duration=120.0,
        sample_interval=0.5,
        people=list(people),
        shots=fake_shots(),
    )


def picked(bridge, monkeypatch):
    monkeypatch.setattr(bridge, "_start_preview", lambda: None)
    bridge._scan_result = make_episode(
        make_person(0, APPEARANCES), make_person(1, APPEARANCES)
    )
    bridge.select_person(0, "")
    return bridge


def test_the_cut_list_is_the_reel_the_rail_just_described(bridge, monkeypatch):
    chosen = picked(bridge, monkeypatch).select_person(1, "")
    listed = bridge.cut_list()

    assert listed["planned"] == chosen["cuts"] == len(listed["cuts"])
    assert listed["kept"] == listed["planned"] and listed["dropped"] == 0
    assert listed["reel"] == chosen["reel"]
    assert listed["cuts"][0]["start"] < listed["cuts"][0]["end"]
    assert listed["edited"] is False


def test_dropping_a_cut_shortens_the_reel_without_losing_the_row(bridge, monkeypatch):
    picked(bridge, monkeypatch)
    before = bridge.cut_list()

    after = bridge.edit_cut(0, "drop")

    assert after["kept"] == before["kept"] - 1
    assert len(after["cuts"]) == len(before["cuts"])
    assert after["cuts"][0]["dropped"] is True
    assert after["reel"] != before["reel"] or before["planned"] == 1


def test_the_export_cuts_what_is_left_rather_than_planning_again(bridge, monkeypatch):
    """The whole point of the list: what was dropped does not come back
    because the encoder asked the same question of the same people."""
    picked(bridge, monkeypatch)
    started = []
    monkeypatch.setattr(bridge, "_start", lambda target, *args, **about: started.append(args))
    monkeypatch.setattr(bridge, "_ensure_source_available", lambda: True)
    planned = len(bridge._cuts)

    bridge.edit_cut(0, "drop")
    bridge.start_export("/tmp", "out.mp4", "libx264", "Standard")

    segments = started[0][4]
    assert len(segments) == planned - 1


def test_a_reel_with_every_cut_dropped_does_not_start(bridge, monkeypatch):
    picked(bridge, monkeypatch)
    monkeypatch.setattr(bridge, "_ensure_source_available", lambda: True)
    for index in range(len(bridge._cuts)):
        bridge.edit_cut(index, "drop")

    answer = bridge.start_export("/tmp", "out.mp4", "libx264", "Standard")

    assert answer["started"] is False
    assert "dropped" in answer["reason"]


def test_moving_an_end_moves_that_end_only(bridge, monkeypatch):
    picked(bridge, monkeypatch)
    before = bridge._cuts[0]

    bridge.edit_cut(0, "end+", "second")

    assert bridge._cuts[0].start == before.start
    assert bridge._cuts[0].end > before.end
    assert bridge.cut_list()["cuts"][0]["changed"] is True


def test_a_frame_is_a_smaller_step_than_a_second(bridge, monkeypatch):
    """A frame is the video's own frame, so the page sends "frame" and the
    bridge works out what that is worth."""
    picked(bridge, monkeypatch)
    monkeypatch.setattr(bridge, "_frame_of", lambda video: 1 / 24)
    start = bridge._cuts[0].end

    bridge.edit_cut(0, "end+", "frame")
    by_frame = bridge._cuts[0].end - start
    bridge.edit_cut(0, "end+", "second")
    by_second = bridge._cuts[0].end - start - by_frame

    assert 0 < by_frame < by_second


def test_putting_one_cut_back(bridge, monkeypatch):
    picked(bridge, monkeypatch)
    bridge.edit_cut(0, "end+", "second")
    bridge.edit_cut(0, "drop")

    restored = bridge.edit_cut(0, "restore")

    assert restored["cuts"][0]["changed"] is False
    assert restored["dropped"] == 0


def test_starting_over_goes_back_to_the_plan(bridge, monkeypatch):
    picked(bridge, monkeypatch)
    planned = bridge.cut_list()
    bridge.edit_cut(0, "drop")
    bridge.edit_cut(1, "start-", "second")

    assert bridge.restore_cuts() == planned


def test_choosing_someone_else_starts_from_their_own_plan(bridge, monkeypatch):
    """Edits belong to the reel they were made on."""
    picked(bridge, monkeypatch)
    bridge.edit_cut(0, "drop")

    bridge.select_person(0, "")
    bridge.select_person(1, "")

    assert bridge.cut_list()["dropped"] == 0


def test_the_list_is_edited_while_an_export_runs(bridge, monkeypatch):
    """The export being cut was handed its own cuts when it was queued, so
    an edit now belongs to the next one. Refused before there was a queue,
    when the running export read this list as it went."""
    picked(bridge, monkeypatch)
    HeldJob(bridge)

    assert bridge.edit_cut(0, "drop")["dropped"] == 1
    assert bridge.restore_cuts()["dropped"] == 0


def test_a_nonsense_edit_is_refused(bridge, monkeypatch):
    picked(bridge, monkeypatch)

    assert bridge.edit_cut(99, "drop") == {"accepted": False}
    assert bridge.edit_cut(0, "sideways") == {"accepted": False}


def test_each_row_says_which_video_it_came_from(with_folder, monkeypatch):
    monkeypatch.setattr(with_folder, "_start_cast_preview", lambda: None)
    with_folder.select_cast_person(0, "")

    listed = with_folder.cut_list()

    assert {row["video"] for row in listed["cuts"]} <= {"e1.mp4", "e2.mp4"}
    assert listed["planned"] == len(with_folder._cuts)


def test_a_folder_export_cuts_the_edited_list(with_folder, monkeypatch):
    monkeypatch.setattr(with_folder, "_start_cast_preview", lambda: None)
    with_folder.select_cast_person(0, "")
    started = []
    monkeypatch.setattr(with_folder, "_start", lambda target, *args, **about: started.append(args))
    planned = len(with_folder._cuts)

    with_folder.edit_cut(0, "drop")
    with_folder.start_folder_export("/tmp", "lead.mp4", "libx264", "Standard")

    plans = started[0][4]
    assert sum(len(segments) for _, segments in plans) == planned - 1


def test_frames_are_only_decoded_for_the_rows_asked_for(bridge, monkeypatch):
    picked(bridge, monkeypatch)
    asked = []
    monkeypatch.setattr(
        web, "frames_at", lambda result, timestamps, width: asked.append(timestamps) or [None] * len(timestamps)
    )

    answer = bridge.cut_frames([0, 2])

    assert [row["i"] for row in answer["frames"]] == [0, 2]
    # Two per row: where it opens and where it ends.
    assert len(asked[0]) == 4


# ------------------------------------------------------ the People panel
#
# LIB-1: the people library, looked after from the window rather than only
# from `people` and `people forget` on the command line.


def _known(name, vector):
    """Named in a video of their own, as two different people would be."""
    from app.faces import library

    group = folder_person(0, vector).group
    group.name = name
    library.remember(f"a-video-with-{name}", [group])


def _named_scan(*people):
    return ScanResult(
        video_path=Path("/videos/s1e1.mp4"), video_duration=60.0, sample_interval=0.5,
        people=list(people),
    )


def test_the_panel_lists_everyone_named_with_whom_they_can_merge_into(bridge):
    _known("Coach", [1, 0, 0])
    _known("Bald Man", [0.97, 0.1, 0])

    listed = bridge.named_people()["people"]

    assert [p["name"] for p in listed] == ["Bald Man", "Coach"]
    coach = listed[1]
    assert coach["mergeInto"] == ["Bald Man"]
    assert coach["kind"] == "live action"


def test_merging_two_names_asks_first_and_leaves_one(bridge):
    window = FakeWindow(confirm=True)
    bridge.window = window
    _known("Coach", [1, 0, 0])
    _known("Bald Man", [0.97, 0.1, 0])

    answer = bridge.rename_named("Coach", "Bald Man")

    assert answer["applied"] is True
    assert answer["note"] == "Merged Coach into Bald Man."
    assert [p["name"] for p in answer["people"]] == ["Bald Man"]


def test_a_merge_turned_down_changes_nothing(bridge):
    bridge.window = FakeWindow(confirm=False)
    _known("Coach", [1, 0, 0])
    _known("Bald Man", [0.97, 0.1, 0])

    answer = bridge.rename_named("Coach", "Bald Man")

    assert answer["applied"] is False
    assert [p["name"] for p in bridge.named_people()["people"]] == ["Bald Man", "Coach"]


def test_a_rename_reaches_the_cards_on_screen(bridge):
    """The window's copy of the scan must say the new name too, or the next
    correction saved from it writes the old one back."""
    bridge.window = FakeWindow()
    person = folder_person(0, [1, 0, 0], name="Coach")
    person.group.name = "Coach"
    bridge._scan_result = _named_scan(person, folder_person(1, [0, 1, 0]))
    _known("Coach", [1, 0, 0])

    answer = bridge.rename_named("Coach", "Mr Hale")

    assert bridge._scan_result.people[0].name == "Mr Hale"
    assert bridge._scan_result.people[0].group.name == "Mr Hale"
    assert answer["video"]["people"][0]["name"] == "Mr Hale"


def test_a_bad_name_is_explained(bridge):
    bridge.window = FakeWindow()
    _known("Coach", [1, 0, 0])

    answer = bridge.rename_named("Coach", "")

    assert answer["applied"] is False
    assert answer["reason"]


def test_forgetting_asks_then_clears_the_name_on_screen(bridge):
    bridge.window = FakeWindow(confirm=True)
    person = folder_person(0, [1, 0, 0], name="Coach")
    person.group.name = "Coach"
    bridge._scan_result = _named_scan(person)
    _known("Coach", [1, 0, 0])

    answer = bridge.forget_named("Coach")

    assert answer["applied"] is True
    assert answer["people"] == []
    assert bridge._scan_result.people[0].name is None


def test_not_them_is_still_respected_after_reopening(bridge):
    """LIB-1's done-when: a "Not them" outlives the window."""
    _known("Jamie", [1, 0, 0])
    result = _named_scan(folder_person(0, [0.95, 0.05, 0]))
    bridge._scan_result = result
    assert bridge._scan_payload(result)["people"][0]["suggestion"] == "Jamie"

    bridge.decline_suggestion(0, "Jamie")

    reopened = web.Bridge()
    assert reopened._scan_payload(result)["people"][0]["suggestion"] is None


def test_nothing_is_renamed_while_a_job_runs(bridge, monkeypatch):
    _known("Coach", [1, 0, 0])
    monkeypatch.setattr(bridge, "_busy", lambda: True)

    assert bridge.rename_named("Coach", "Mr Hale")["applied"] is False
    assert bridge.forget_named("Coach")["applied"] is False


# ------------------------------------------------------------ the export format


def test_output_path_saves_as_the_chosen_format():
    assert web.output_path("/tmp", "one", "mkv") == Path("/tmp/one.mkv")
    # A video extension that disagrees is swapped, not doubled up.
    assert web.output_path("/tmp", "one.mp4", "mkv") == Path("/tmp/one.mkv")
    assert web.output_path("/tmp", "one.webm", "mov") == Path("/tmp/one.mov")
    # A dot that is not an extension stays part of the name.
    assert web.output_path("/tmp", "s01.part2", "mkv") == Path("/tmp/s01.part2.mkv")
    assert web.output_path("/tmp", "one", "exe") == Path("/tmp/one.mp4")


def test_an_mkv_is_exported_as_mkv_unless_someone_says_otherwise(bridge, monkeypatch):
    bridge.window = FakeWindow()
    monkeypatch.setattr(bridge, "_start_preview", lambda: None)
    monkeypatch.setattr(web, "scan", lambda *a, **k: make_scan_result("/videos/episode.mkv"))

    bridge._scan_worker(Path("/videos/episode.mkv"), ScanSettings())

    scanned = bridge.window.emitted("onScanned")
    assert scanned["format"] == "mkv"
    assert bridge.select_person(0, "")["filename"] == "episode-person-1.mkv"


def test_changing_the_format_changes_the_extension_in_the_box(bridge, monkeypatch):
    monkeypatch.setattr(bridge, "_start_preview", lambda: None)
    bridge._scan_result = make_scan_result("/videos/episode.mp4")
    suggested = bridge.select_person(0, "")["filename"]

    changed = bridge.set_export_format("mov", suggested)

    assert changed["filename"] == "episode-person-1.mov"
    # Still the window's own suggestion, so the next selection replaces it.
    assert bridge.select_person(1, changed["filename"])["filename"] == "episode-person-1+2.mov"


def test_a_typed_name_keeps_its_words_when_the_format_changes(bridge, monkeypatch):
    monkeypatch.setattr(bridge, "_start_preview", lambda: None)
    bridge._scan_result = make_scan_result("/videos/episode.mp4")
    bridge.select_person(0, "")

    changed = bridge.set_export_format("mkv", "my cut.mp4")

    assert changed["filename"] == "my cut.mkv"
    assert bridge.select_person(1, changed["filename"])["filename"] is None


def test_the_export_is_written_in_the_format_the_window_shows(bridge, monkeypatch):
    started = []
    monkeypatch.setattr(bridge, "_start", lambda target, *args, **about: started.append(args))
    monkeypatch.setattr(bridge, "_ensure_source_available", lambda: True)
    monkeypatch.setattr(bridge, "_start_preview", lambda: None)
    bridge._scan_result = make_scan_result()
    bridge.select_person(0, "")

    bridge.start_export("/tmp/reels", "out.mp4", "libx264", "Standard", "mkv")

    assert started[0][2] == Path("/tmp/reels/out.mkv")


def test_a_format_that_is_not_offered_is_refused(bridge):
    assert bridge.set_export_format("webm", "reel.mp4") == {"accepted": False}
    assert [f["id"] for f in bridge.initial_state()["formats"]] == ["mp4", "mkv", "mov"]


# ------------------------------------------------------------ scene pack

from app.video import scenepack  # noqa: E402
from app.video.shots import Shot  # noqa: E402

# A shot around each of APPEARANCES' four moments (10-12s, 30-32s ...), and
# others between them: each moment is a 2.5s piece of whole shot.
CUTS_AT = [10, 13, 30, 33, 50, 53, 70, 73]


def fake_shots(_path=None, _interval=None):
    edges = [0.0, *map(float, CUTS_AT), 120.0]
    return [
        Shot(index=i, start_time=edges[i], end_time=edges[i + 1],
             earliest_start=max(0.0, edges[i] - 0.5) if i else 0.0)
        for i in range(len(edges) - 1)
    ]


@pytest.fixture
def with_shots(monkeypatch):
    monkeypatch.setattr(web, "known_shots", fake_shots)


def test_a_scene_pack_is_whole_shots_about_the_length_asked(bridge, monkeypatch, with_shots):
    picked(bridge, monkeypatch)

    packed = bridge.set_scene_pack("0:05")

    assert packed["accepted"] is True and packed["pack"]["length"] == "0:05"
    assert packed["pack"]["pieces"] == packed["kept"] == 2
    kept_cuts = [c for c in bridge._cuts if not c.dropped]
    # Each piece is a shot from its first sample to its last.
    assert {(c.start, c.end) for c in kept_cuts} <= {(10.0, 12.5), (30.0, 32.5), (50.0, 52.5), (70.0, 72.5)}
    assert abs(scenepack.expected_seconds(bridge._cuts) - 5) <= scenepack.slack(5)
    # The pieces not taken are rows too, dropped, to swap in by hand.
    assert len(packed["cuts"]) == 4 and packed["dropped"] == 2


def test_a_pack_longer_than_the_footage_says_how_much_there_is(bridge, monkeypatch, with_shots):
    picked(bridge, monkeypatch)

    packed = bridge.set_scene_pack("10:00")

    assert packed["dropped"] == 0
    assert packed["pack"]["short"] == packed["pack"]["about"]


def test_the_pack_length_carries_over_to_the_next_person_chosen(bridge, monkeypatch, with_shots):
    picked(bridge, monkeypatch)
    bridge.set_scene_pack("5")

    chosen = bridge.select_person(1, "")

    assert bridge.cut_list()["pack"]["length"] == "0:05"
    assert chosen["cuts"] == bridge.cut_list()["kept"] == 2


def test_an_empty_length_turns_the_pack_off(bridge, monkeypatch, with_shots):
    picked(bridge, monkeypatch)
    whole = bridge.cut_list()
    bridge.set_scene_pack("5")

    off = bridge.set_scene_pack("")

    assert off["pack"] is None
    assert off["cuts"] == whole["cuts"] and off["reel"] == whole["reel"]


def test_what_is_not_a_length_is_refused_and_changes_nothing(bridge, monkeypatch, with_shots):
    picked(bridge, monkeypatch)
    before = bridge.cut_list()

    answer = bridge.set_scene_pack("a minute")

    assert answer["accepted"] is False and "1:30" in answer["reason"]
    assert bridge.cut_list() == before


def test_a_pack_exports_as_one_video_of_its_pieces(bridge, monkeypatch, with_shots):
    picked(bridge, monkeypatch)
    monkeypatch.setattr(bridge, "_ensure_source_available", lambda: True)
    started = []
    monkeypatch.setattr(bridge, "_start", lambda target, *args, **about: started.append((target, args)))
    bridge.set_scene_pack("5")

    answer = bridge.start_export("/tmp", "ben.mp4", "libx264", "Standard", "mp4")

    assert answer["started"] is True
    target, (_result, _people, path, _settings, segments, pack, shots) = started[0]
    assert target == bridge._export_worker and path.name == "ben.mp4"
    # A pack travels as a pack, with the shots its edges are snapped to.
    assert pack is True and shots == fake_shots()
    assert [(s.start_time, s.end_time) for s in segments] == [
        (c.start, c.end) for c in bridge._cuts if not c.dropped
    ]


def test_without_shots_the_pack_waits_and_finds_them_in_the_background(bridge, monkeypatch):
    picked(bridge, monkeypatch)
    monkeypatch.setattr(web, "known_shots", lambda *a: None)
    started = []
    monkeypatch.setattr(bridge, "_start", lambda target, *args, **about: started.append((target, args)))

    waiting = bridge.set_scene_pack("5")

    assert waiting["pack"] == {"length": "0:05", "waiting": True}
    assert started and started[0][0] == bridge._shots_worker
    assert bridge.start_export("/tmp", "ben.mp4", "libx264", "Standard")["started"] is False

    # The job finds them; the pack follows.
    monkeypatch.setattr(web, "find_shots", lambda result, **_: fake_shots())
    bridge._shots_worker(*started[0][1])

    ready = bridge.window.emitted("onPackReady")
    assert ready["pack"]["pieces"] == 2 and "waiting" not in ready["pack"]


def test_shots_found_this_session_are_used_even_if_they_could_not_be_kept(bridge, monkeypatch):
    """A video moved since its scan cannot be keyed on disk; its pack must
    not wait for shots already found."""
    picked(bridge, monkeypatch)
    monkeypatch.setattr(web, "known_shots", lambda *a: None)
    monkeypatch.setattr(bridge, "_start", lambda target, *args, **about: target(*args))
    monkeypatch.setattr(web, "find_shots", lambda result, **_: fake_shots())

    bridge.set_scene_pack("5")
    again = bridge.set_scene_pack("8")

    assert "waiting" not in again["pack"] and again["pack"]["pieces"] >= 2


def test_cancelling_the_search_for_shots_leaves_no_pack(bridge, monkeypatch):
    picked(bridge, monkeypatch)
    monkeypatch.setattr(web, "known_shots", lambda *a: None)
    started = []
    monkeypatch.setattr(bridge, "_start", lambda target, *args, **about: started.append(args))
    bridge.set_scene_pack("5")

    def cancelled(result, **_):
        raise web.Cancelled()

    monkeypatch.setattr(web, "find_shots", cancelled)
    bridge._shots_worker(*started[0])

    ready = bridge.window.emitted("onPackReady")
    assert ready["cancelled"] is True and ready["pack"] is None
    assert bridge.cut_list()["pack"] is None


def test_without_a_pack_the_export_is_still_one_reel(bridge, monkeypatch):
    picked(bridge, monkeypatch)
    monkeypatch.setattr(bridge, "_ensure_source_available", lambda: True)
    started = []
    monkeypatch.setattr(bridge, "_start", lambda target, *args, **about: started.append(target))

    bridge.start_export("/tmp", "out.mp4", "libx264", "Standard")

    assert started == [bridge._export_worker]


def test_the_wait_for_shots_is_announced_before_it_starts_whatever_starts_it(bridge, monkeypatch):
    """Found in review: a folder edit could start the search with nothing on
    the page saying so. Now the bridge says so itself, first."""
    picked(bridge, monkeypatch)
    monkeypatch.setattr(web, "known_shots", lambda *a: None)
    order = []
    monkeypatch.setattr(bridge, "_start", lambda target, *args, **about: order.append("started"))
    monkeypatch.setattr(bridge, "_emit", lambda name, payload=None: order.append(name))

    bridge.set_scene_pack("5")
    bridge.select_person(1, "")  # a new selection, pack still on

    assert order[:2] == ["onPackWaiting", "started"]
    assert order.count("onPackWaiting") == order.count("started") == 2


def test_two_meaning_two_minutes_is_refused_with_a_hint(bridge, monkeypatch, with_shots):
    picked(bridge, monkeypatch)

    answer = bridge.set_scene_pack("2")

    assert answer["accepted"] is False and "2:00" in answer["reason"]
    assert bridge.cut_list()["pack"] is None


def test_a_video_with_no_shots_at_all_does_not_leave_the_pack_waiting(bridge, monkeypatch):
    picked(bridge, monkeypatch)
    monkeypatch.setattr(web, "known_shots", lambda *a: None)
    monkeypatch.setattr(bridge, "_start", lambda target, *args, **about: target(*args))
    monkeypatch.setattr(web, "find_shots", lambda result, **_: [])

    answer = bridge.set_scene_pack("5")

    assert "waiting" not in bridge.cut_list()["pack"]
    assert answer["accepted"] is True


# ------------------------------------- the longest pack that can be made
#
# You used to find out only by asking for too much: a pack longer than the
# footage answered "all there is of them in whole shots: about 0:50". These
# cover the same figure said up front, beside the length box.


def test_choosing_someone_says_the_longest_pack_that_can_be_made_of_them(bridge, monkeypatch):
    monkeypatch.setattr(bridge, "_start_preview", lambda: None)
    bridge._scan_result = make_episode(make_person(0, APPEARANCES))

    chosen = bridge.select_person(0, "")

    # Four whole shots of them, 2.5s each, which cut a little longer than
    # they are planned (scenepack.edge_loss_at).
    assert chosen["maximum"] == {"upTo": "0:12"}

    # Asking for exactly that lands within the usual slack of it, and is
    # not reported as short.
    exactly = bridge.set_scene_pack(chosen["maximum"]["upTo"])
    assert exactly["pack"]["short"] is None
    assert abs(
        scenepack.expected_seconds(bridge._cuts, bridge._pack_edge_loss) - 12
    ) <= scenepack.slack(12)

    # Asking for more is short by the same figure.
    assert bridge.set_scene_pack("0:30")["pack"]["short"] == chosen["maximum"]["upTo"]


def test_the_longest_pack_follows_whoever_is_chosen(bridge, monkeypatch):
    monkeypatch.setattr(bridge, "_start_preview", lambda: None)
    # The lead is in all four scenes; the other only in the first.
    bridge._scan_result = make_episode(
        make_person(0, APPEARANCES), make_person(1, APPEARANCES[:5])
    )

    lead = bridge.select_person(0, "")["maximum"]
    bridge.select_person(0, "")
    other = bridge.select_person(1, "")["maximum"]

    assert lead == {"upTo": "0:12"} and other == {"upTo": "0:03"}

    # And there is no figure with nobody chosen.
    bridge.select_person(1, "")
    assert bridge.cut_list()["maximum"] is None


def test_in_a_folder_the_longest_pack_is_the_total_across_their_videos(with_folder, monkeypatch):
    """One pack is cut from every video they are in, so one figure covers
    all of them."""
    monkeypatch.setattr(with_folder, "_start_cast_preview", lambda: None)

    chosen = with_folder.select_cast_person(0, "")

    assert chosen["videos"] == 2
    each = [
        scenepack.available_seconds(
            [piece for piece in with_folder._pack_pieces if piece.video == video],
            with_folder._pack_edge_loss,
        )
        for video in (0, 1)
    ]
    assert all(part > 0 for part in each)
    assert chosen["maximum"] == {"upTo": web._clock(sum(each))}


def test_a_scan_without_known_shots_says_the_figure_is_being_worked_out(bridge, monkeypatch):
    """A scan kept from before shots were recorded. The figure rests on
    them, so it waits for the one read that finds them -- and the reel,
    with the length box empty, is the reel it always was."""
    monkeypatch.setattr(web, "known_shots", lambda *a: None)
    started = []
    monkeypatch.setattr(bridge, "_start", lambda target, *args, **about: started.append((target, args)))
    picked(bridge, monkeypatch)
    whole = bridge.cut_list()

    assert whole["maximum"] == {"waiting": True}
    assert whole["pack"] is None
    assert started and started[0][0] == bridge._shots_worker

    monkeypatch.setattr(web, "find_shots", lambda result, **_: fake_shots())
    bridge._shots_worker(*started[0][1])

    ready = bridge.window.emitted("onPackReady")
    assert ready["maximum"] == {"upTo": "0:12"}
    # Nothing about the reel changed: the figure is only a figure.
    assert ready["cuts"] == whole["cuts"] and ready["reel"] == whole["reel"]


def test_the_figure_is_not_promised_once_the_read_has_been_stopped(bridge, monkeypatch):
    monkeypatch.setattr(web, "known_shots", lambda *a: None)
    started = []
    monkeypatch.setattr(bridge, "_start", lambda target, *args, **about: started.append((target, args)))
    picked(bridge, monkeypatch)

    def cancelled(result, **_):
        raise web.Cancelled()

    monkeypatch.setattr(web, "find_shots", cancelled)
    bridge._shots_worker(*started[0][1])

    assert bridge.cut_list()["maximum"] is None
    # And choosing somebody else does not start the read again.
    bridge.select_person(1, "")
    assert len(started) == 1
    # Asking for a pack length does: that asks for the shots outright.
    assert bridge.set_scene_pack("5")["pack"] == {"length": "0:05", "waiting": True}
    assert len(started) == 2


# ------------------------------------------ stepping the length up and down
#
# The buttons beside the length box, and the arrow keys in it. The bridge
# works out the number only -- the page sets the length once the pressing
# has stopped, since a pack can need a background read.


def test_the_length_steps_up_from_an_empty_box_and_along_its_grid(bridge):
    assert bridge.step_scene_pack("", 1) == {
        "accepted": True, "changed": True, "length": "0:30"
    }
    assert bridge.step_scene_pack("0:30", 1)["length"] == "0:45"
    assert bridge.step_scene_pack("0:45", 1)["length"] == "1:00"
    assert bridge.step_scene_pack("1:00", 1)["length"] == "1:15"
    # Five seconds a press below half a minute, so the shortest packs are
    # reachable without a long one taking a dozen presses.
    assert bridge.step_scene_pack("0:30", -1)["length"] == "0:25"
    assert bridge.step_scene_pack("0:10", 1)["length"] == "0:15"
    # A length typed the other ways people type one steps from where it is.
    assert bridge.step_scene_pack("90", 1)["length"] == "1:45"
    assert bridge.step_scene_pack("1m07s", 1)["length"] == "1:15"


def test_down_at_the_shortest_pack_does_nothing(bridge):
    assert bridge.step_scene_pack("0:10", -1)["length"] == "0:05"

    floored = bridge.step_scene_pack("0:05", -1)

    assert floored["changed"] is False and floored["length"] == "0:05"
    # Stepping down never turns the pack off either: that is the box being
    # emptied, which is a different thing from asking for a shorter one.
    assert bridge.step_scene_pack("", -1)["changed"] is False


def test_up_stops_at_the_longest_pack_that_can_be_made(bridge, monkeypatch):
    picked(bridge, monkeypatch)
    most = bridge.cut_list()["maximum"]["upTo"]
    assert most == "0:12"

    # Up from an empty box asks for what there is of them rather than the
    # usual 0:30, and from there it does not move.
    assert bridge.step_scene_pack("", 1)["length"] == most
    assert bridge.step_scene_pack(most, 1)["length"] == most
    # Down from the top moves, as the floor's own stop does not.
    assert bridge.step_scene_pack(most, -1)["length"] == "0:10"


def test_the_steps_are_free_of_a_ceiling_while_there_is_not_one(bridge, monkeypatch):
    """Nobody chosen, or the shots still being found: no figure to stop at,
    so a length can be stepped up as freely as it can be typed."""
    monkeypatch.setattr(web, "known_shots", lambda *a: None)
    monkeypatch.setattr(bridge, "_start", lambda target, *args, **about: None)
    picked(bridge, monkeypatch)

    assert bridge.cut_list()["maximum"] == {"waiting": True}
    assert bridge.step_scene_pack("", 1)["length"] == "0:30"


def test_nonsense_in_the_box_is_answered_with_a_length(bridge):
    """A press for "longer" replaces what was typed, as it would an empty
    box: there is nothing to complain about that a length does not fix."""
    assert bridge.step_scene_pack("soon", 1)["length"] == "0:30"
    assert bridge.step_scene_pack("soon", -1)["changed"] is False


def test_a_press_builds_no_pack_by_itself(bridge, monkeypatch, with_shots):
    """A held-down arrow key is a dozen presses and a pack can cost a read
    of the footage, so the page sets the length once the pressing stops."""
    picked(bridge, monkeypatch)
    before = bridge.cut_list()

    bridge.step_scene_pack("", 1)
    bridge.step_scene_pack("0:30", -1)

    assert bridge._pack_seconds is None
    assert bridge.cut_list() == before
    # The length those presses landed on builds the pack it would have.
    assert bridge.set_scene_pack("0:25")["pack"]["length"] == "0:25"


def test_the_length_is_stepped_and_built_while_a_job_runs(bridge, monkeypatch, with_shots):
    """Both were refused before there was a queue. The length describes the
    next export, and the one being cut was handed its own pieces."""
    picked(bridge, monkeypatch)
    HeldJob(bridge)

    stepped = bridge.step_scene_pack("0:30", 1)

    assert stepped["accepted"] is True
    assert bridge.set_scene_pack(stepped["length"])["pack"]["length"] == stepped["length"]


def test_the_page_has_buttons_and_arrow_keys_for_the_length():
    page = web._page()

    assert 'id="packUp"' in page and 'id="packDown"' in page
    assert "step_scene_pack" in page
    assert "ArrowUp" in page and "ArrowDown" in page
    # Live while a job runs, where the whole panel used to be disabled: the
    # length describes the next export, not the one being cut.
    assert "packUp" not in page.split("const LOCKED")[1].split("\n")[0]


# ------------------------------------------------- a pack's exact cuts


def test_a_packs_export_moves_its_edges_to_the_exact_cuts(bridge, monkeypatch, with_shots):
    from app.video.timeline import AppearanceInterval

    picked(bridge, monkeypatch)
    bridge.set_scene_pack("5")
    planned = bridge._cut_segments()
    asked, cut = [], []
    exact = [AppearanceInterval(s.start_time - 0.2, s.end_time + 0.3) for s in planned]

    def fake_snap(result, shots, segments, cancel):
        asked.append((shots, segments))
        return exact

    monkeypatch.setattr(web, "snap_to_cuts", fake_snap)
    monkeypatch.setattr(web, "export", lambda *a, segments, **k: cut.append((segments, k["trim_slivers"])))

    run_export(
        bridge,
        "/tmp/ben.mp4",
        segments=planned,
        pack=True,
        shots=bridge._shots_for(bridge._scan_result),
    )

    assert asked[0][1] == planned and asked[0][0] == fake_shots()
    # Cut as snapped, and not trimmed: on animation the trimmer took effects
    # near an edge for cuts and dropped real footage.
    assert cut == [(exact, False)]
    assert bridge.window.emitted("onExported")["pack"] is True


def test_a_reels_export_is_cut_exactly_as_planned(bridge, monkeypatch, with_shots):
    picked(bridge, monkeypatch)
    planned = bridge._cut_segments()
    cut = []
    monkeypatch.setattr(web, "snap_to_cuts", lambda *a: pytest.fail("a reel is not snapped"))
    monkeypatch.setattr(web, "export", lambda *a, segments, **k: cut.append((segments, k["trim_slivers"])))

    run_export(bridge, "/tmp/reel.mp4", segments=planned)

    assert cut == [(planned, True)]


def test_the_length_a_pack_says_allows_for_what_the_exact_cuts_add(bridge, monkeypatch, with_shots):
    picked(bridge, monkeypatch)

    packed = bridge.set_scene_pack("5")

    planned = sum(c.seconds for c in bridge._cuts if not c.dropped)
    gain = -scenepack.edge_loss_at(0.5)
    assert gain == pytest.approx(0.92 * 0.5 - scenepack.EDGE_LOSS_SECONDS)
    assert packed["pack"]["about"] == web._clock(planned + packed["kept"] * gain)


# ------------------------------------------------------- one tab per video


def scanned(bridge, monkeypatch, *paths):
    """Scans each video in turn, as the queue would, one after another."""
    for path in paths:
        monkeypatch.setattr(web, "scan", lambda *a, _path=path, **k: make_scan_result(_path))
        bridge._scan_worker(Path(path), ScanSettings())


@pytest.fixture
def tabbed(bridge, monkeypatch):
    """Two videos scanned in the video view, the first on screen."""
    monkeypatch.setattr(bridge, "_start_preview", lambda: None)
    scanned(bridge, monkeypatch, "/videos/ep1.mp4", "/videos/ep2.mp4")
    return bridge


def test_a_second_video_scanned_gets_a_tab_and_leaves_the_first_on_screen(bridge, monkeypatch):
    """#71: scanning another video used to take the first one's cards away."""
    monkeypatch.setattr(bridge, "_start_preview", lambda: None)
    scanned(bridge, monkeypatch, "/videos/ep1.mp4")
    first = bridge._scan_result
    bridge.select_person(1, "")

    scanned(bridge, monkeypatch, "/videos/ep2.mp4")

    assert bridge._scan_result is first
    assert [chosen.index for chosen in bridge._selected] == [1]
    tabs = bridge._tabs_payload()["tabs"]
    assert [(t["name"], t["active"], t["fresh"], t["people"], t["state"]) for t in tabs] == [
        ("ep1.mp4", True, False, 3, "ready"),
        ("ep2.mp4", False, True, 3, "ready"),
    ]
    # The page heard about the second as a tab and a line of status, not as
    # cards to draw over the first's.
    assert sum(call.startswith("onScanned(") for call in bridge.window.calls) == 1
    assert "ep2.mp4 is scanned: 3 people. Its tab is ready." in bridge.window.calls[-2]


def test_a_tab_comes_back_as_it_was_left(tabbed):
    tabbed.select_person(0, "")
    tabbed.edit_cut(0, "end+", "second")
    tabbed.set_export_format("mkv", "ep1-person-1.mp4")

    opened = tabbed.open_tab("/videos/ep2.mp4", "my name.mkv")

    assert opened["video"]["videoName"] == "ep2.mp4"
    assert opened["selection"] is None and tabbed._selected == []
    assert opened["format"] == "mp4"
    assert opened["filename"] == "reel.mp4"
    # Opening it is looking at it: the dot goes.
    assert [t["fresh"] for t in opened["tabs"]] == [False, False]
    tabbed.select_person(2, opened["filename"])

    back = tabbed.open_tab("/videos/ep1.mp4", "ep2-person-3.mp4")

    assert back["selection"]["indexes"] == [0]
    assert back["filename"] == "my name.mkv"
    assert back["format"] == "mkv"
    assert tabbed.cut_list()["edited"] is True, "the cut list was planned again"
    again = tabbed.open_tab("/videos/ep2.mp4", back["filename"])
    assert again["selection"]["indexes"] == [2]
    assert again["filename"] == "ep2-person-3.mp4"


def test_each_tab_keeps_its_own_scene_pack_length(tabbed):
    """A tab opened for the first time takes the length in use, as a new
    scan always did; after that each has its own."""
    tabbed.set_scene_pack("0:30")

    assert tabbed.open_tab("/videos/ep2.mp4")["pack"] == "0:30"
    tabbed.set_scene_pack("")
    assert tabbed.open_tab("/videos/ep1.mp4")["pack"] == "0:30"
    assert tabbed.open_tab("/videos/ep2.mp4")["pack"] == ""


def test_an_export_from_one_tab_cuts_that_tab_s_video(tabbed, monkeypatch, tmp_path):
    # Held until the other tab is open, so the switch happens mid-export,
    # and so the job is still in the queue when the answer lists it: a fake
    # encode that ran straight through could finish before the answer was
    # made, on a busy machine, and leave the queue empty.
    encode = FakeEncode(hold="out.mp4")
    monkeypatch.setattr(tabbed, "_ensure_source_available", lambda: True)
    monkeypatch.setattr(web, "export", encode)
    tabbed.open_tab("/videos/ep2.mp4")
    tabbed.select_person(0, "")

    answer = tabbed.start_export(str(tmp_path), "out.mp4", "libx264", "Standard")
    assert encode.running.wait(5), "the export never started"
    tabbed.open_tab("/videos/ep1.mp4")
    encode.release()
    assert tabbed._queue.wait(5)

    assert answer["queue"][0]["detail"] == "out.mp4, from ep2.mp4"
    assert encode.written == ["out.mp4"]
    assert encode.cut_from == ["ep2.mp4"]


def test_closing_the_tab_on_screen_shows_the_one_beside_it(tabbed):
    closed = tabbed.close_tab("/videos/ep1.mp4")

    assert closed["closed"] is True
    assert closed["path"] == "/videos/ep2.mp4"
    assert closed["video"]["videoName"] == "ep2.mp4"
    assert tabbed._scan_result.video_path == Path("/videos/ep2.mp4")
    assert [t["name"] for t in closed["tabs"]] == ["ep2.mp4"]


def test_closing_a_tab_behind_leaves_the_screen_alone(tabbed):
    tabbed.select_person(1, "")

    closed = tabbed.close_tab("/videos/ep2.mp4")

    assert closed["path"] == "/videos/ep1.mp4"
    assert [chosen.index for chosen in tabbed._selected] == [1]
    assert [t["name"] for t in closed["tabs"]] == ["ep1.mp4"]


def test_closing_the_last_tab_empties_the_video_view(bridge, monkeypatch):
    monkeypatch.setattr(bridge, "_start_preview", lambda: None)
    scanned(bridge, monkeypatch, "/videos/ep1.mp4")
    bridge.select_person(0, "")

    closed = bridge.close_tab("/videos/ep1.mp4")

    assert closed["closed"] is True and closed["video"] is None
    assert bridge._scan_result is None and bridge._selected == []
    assert bridge.start_export("/tmp", "reel.mp4", "libx264", "High")["started"] is False


def test_a_tab_whose_scan_is_queued_closes_only_when_you_say_so(bridge, tmp_path):
    video = tmp_path / "ep3.mp4"
    video.write_bytes(b"not really a video")
    HeldJob(bridge)
    bridge.start_scan(str(video), "live", 0.5)
    bridge.window = FakeWindow(confirm=False)

    kept = bridge.close_tab(str(video))

    assert kept["closed"] is False
    assert [job["detail"] for job in bridge._queue_payload()["queue"]] == ["reel.mp4", "ep3.mp4"]

    bridge.window = FakeWindow(confirm=True)
    closed = bridge.close_tab(str(video))

    assert closed["closed"] is True and closed["tabs"] == []
    assert [job["detail"] for job in bridge._queue_payload()["queue"]] == ["reel.mp4"]


def test_a_scan_taken_out_of_the_queue_takes_its_empty_tab_with_it(tabbed, tmp_path):
    video = tmp_path / "ep3.mp4"
    video.write_bytes(b"not really a video")
    HeldJob(tabbed)
    tabbed.start_scan(str(video), "live", 0.5)
    assert [t["state"] for t in tabbed._tabs_payload()["tabs"]] == ["ready", "ready", "waiting"]

    tabbed.remove_job(tabbed._queue.waiting()[0].id)

    assert [t["name"] for t in tabbed._tabs_payload()["tabs"]] == ["ep1.mp4", "ep2.mp4"]


def test_a_cancelled_rescan_leaves_the_tab_its_cards(tabbed, monkeypatch):
    def cancelled(*args, **kwargs):
        raise web.Cancelled()

    monkeypatch.setattr(web, "scan", cancelled)
    tabbed._scan_worker(Path("/videos/ep2.mp4"), ScanSettings())

    tabs = tabbed._tabs_payload()["tabs"]
    assert [(t["name"], t["state"], t["people"]) for t in tabs] == [
        ("ep1.mp4", "ready", 3),
        ("ep2.mp4", "ready", 3),
    ]


def test_the_first_scan_cancelled_leaves_no_tab(bridge, monkeypatch):
    def cancelled(*args, **kwargs):
        raise web.Cancelled()

    monkeypatch.setattr(web, "scan", cancelled)
    bridge._scan_worker(Path("/videos/ep1.mp4"), ScanSettings())

    assert bridge._tabs_payload()["tabs"] == []


def test_scanning_a_tab_again_asks_first_if_work_was_left_on_it(tabbed, tmp_path, monkeypatch):
    video = tmp_path / "ep1.mp4"
    video.write_bytes(b"not really a video")
    monkeypatch.setattr(web, "scan", lambda *a, **k: make_scan_result(str(video)))
    tabbed._scan_worker(video, ScanSettings())
    tabbed.open_tab(str(video))
    tabbed.select_person(0, "")
    tabbed.window = FakeWindow(confirm=False)

    declined = tabbed.start_scan(str(video), "live", 1.0)

    assert declined["started"] is False and declined["reason"] is None
    assert [chosen.index for chosen in tabbed._selected] == [0]

    tabbed.window = FakeWindow(confirm=True)
    HeldJob(tabbed)
    assert tabbed.start_scan(str(video), "live", 1.0)["started"] is True


def test_a_rescan_arriving_replaces_its_tab_and_lets_go_of_the_old_footage(bridge, monkeypatch):
    monkeypatch.setattr(bridge, "_start_preview", lambda: None)
    source = ClosingSource()
    monkeypatch.setattr(web, "scan", lambda *a, **k: make_scan_result(source=source))
    bridge._scan_worker(Path("/videos/documentary.mp4"), ScanSettings())
    scanned(bridge, monkeypatch, "/videos/other.mp4")
    bridge.open_tab("/videos/other.mp4")

    scanned(bridge, monkeypatch, "/videos/documentary.mp4")

    assert source.closed == 1
    assert [t["name"] for t in bridge._tabs_payload()["tabs"]] == ["documentary.mp4", "other.mp4"]


def test_a_scan_queued_for_another_video_keeps_the_tab_on_screen_s_settings(
    tabbed, tmp_path, monkeypatch
):
    """An edit is written back under the settings its cards came from, so
    queueing a scan of something else must not swap them."""
    settings = ScanSettings.for_mode("live", sample_interval=0.5)
    tabbed._scan_settings = settings
    video = tmp_path / "ep3.mp4"
    video.write_bytes(b"not really a video")
    HeldJob(tabbed)

    tabbed.start_scan(str(video), "anime", 2.0)

    assert tabbed._scan_settings is settings


def test_a_name_from_one_tab_goes_on_in_the_next_when_it_is_opened(bridge, monkeypatch):
    """#77: the same face in the next tab is named, not just offered."""
    monkeypatch.setattr(web, "small_cards", lambda *a: set())
    monkeypatch.setattr(bridge, "_start_preview", lambda: None)
    vector = [1, 0, 0]
    made = lambda path: ScanResult(  # noqa: E731
        video_path=Path(path), video_duration=60.0, sample_interval=0.5,
        people=[folder_person(0, vector)],
    )
    for path in ("/videos/s1e1.mp4", "/videos/s1e2.mp4"):
        monkeypatch.setattr(web, "scan", lambda *a, _path=path, **k: made(_path))
        bridge._scan_worker(Path(path), ScanSettings())
    _library_knows("Jamie", vector)

    opened = bridge.open_tab("/videos/s1e2.mp4")

    assert opened["video"]["people"][0]["name"] == "Jamie"
    assert opened["named"] == ["Jamie"]


def test_forgetting_a_name_takes_it_off_the_tabs_behind_too(tabbed, monkeypatch):
    import dataclasses

    monkeypatch.setattr(web.library, "forget", lambda *a, **k: None)
    behind = tabbed._tab_for(Path("/videos/ep2.mp4")).saved["_scan_result"]
    behind.people[0].group.name = "Jamie"
    behind.people[0] = dataclasses.replace(behind.people[0], name="Jamie")

    tabbed._rename_on_screen("Jamie", None)

    assert tabbed.open_tab("/videos/ep2.mp4")["video"]["people"][0]["name"] is None


def test_edits_wait_only_for_a_job_on_their_own_video(tabbed, monkeypatch, tmp_path):
    """The point of #71's fourth decision: fixing one tab's cards while the
    next video is scanned."""
    monkeypatch.setattr(web, "apply_edit", lambda result, *a, **k: result)
    video = tmp_path / "ep3.mp4"
    video.write_bytes(b"not really a video")
    HeldJob(tabbed)
    tabbed.start_scan(str(video), "live", 0.5)
    tabbed.select_person(0, "")

    assert tabbed.edit_people("rename", [], "Jamie")["applied"] is True
    assert tabbed._busy_with(Path("/videos/ep1.mp4")) is False
    assert tabbed._busy_with(video) is True


def test_a_cut_finder_queued_for_one_tab_reads_that_tab_s_video(tabbed, monkeypatch):
    """Queued with the scans it reads, not their positions: position 0 is
    whichever tab is on screen when it runs."""
    started = []
    monkeypatch.setattr(tabbed, "_start", lambda target, *args, **about: started.append((args, about)))

    tabbed._look_for_shots([0])
    tabbed.open_tab("/videos/ep2.mp4")

    (results,), about = started[0]
    assert [result.video_path.name for result in results] == ["ep1.mp4"]
    assert about["key"] == ("shots", (("/videos/ep1.mp4", 0.5),))


def test_the_page_draws_a_tab_for_each_video_once_there_are_two(tmp_path):
    drawn = run_page(
        """
        state.view = "video";
        window.onTabs({ tabs: [
          { path: "/v/ep1.mp4", name: "ep1.mp4", state: "ready", people: 12, fresh: false, active: true },
        ]});
        const one = { hidden: drawn().tabs.hidden };
        window.onTabs({ tabs: [
          { path: "/v/ep1.mp4", name: "ep1.mp4", state: "ready", people: 12, fresh: false, active: true },
          { path: "/v/ep2.mp4", name: "ep2.mp4", state: "ready", people: 1, fresh: true, active: false },
          { path: "/v/ep3.mp4", name: "ep3.mp4", state: "waiting", people: null, fresh: false, active: false },
        ]});
        console.log(JSON.stringify({ one, hidden: drawn().tabs.hidden, html: drawn().tabs.innerHTML }));
        """,
        tmp_path,
    )

    assert drawn["one"]["hidden"] is True
    assert drawn["hidden"] is False
    html = drawn["html"]
    assert html.count('class="close"') == 3
    assert "12 people" in html and "1 person" in html and "waiting" in html
    assert html.count('class="dot"') == 1
    assert 'aria-current="true"' in html and html.count('aria-current="true"') == 1


def test_the_heading_names_the_video_on_screen(tmp_path):
    """Episodes of one show have the same faces, so the cards alone do not
    say which tab is showing; the heading does."""
    said = run_page(
        """
        const seen = [];
        state.view = "video";
        titleGallery(); seen.push(drawn().galleryTitle.textContent);
        state.drawn.video = { videoName: "ep2.mp4" };
        titleGallery(); seen.push(drawn().galleryTitle.textContent);
        state.drawn.video = null; state.tabs = [{ path: "/v/ep3.mp4" }]; state.video = "/v/ep3.mp4";
        titleGallery(); seen.push(drawn().galleryTitle.textContent);
        state.view = "folder";
        titleGallery(); seen.push(drawn().galleryTitle.textContent);
        console.log(JSON.stringify(seen));
        """,
        tmp_path,
    )

    assert said == [
        "Who's in this video",
        "Who's in ep2.mp4",
        # A tab still waiting for its scan is named too.
        "Who's in ep3.mp4",
        "Who's in this folder",
    ]
