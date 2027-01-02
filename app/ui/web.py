"""The desktop window, drawn by the system's own web view.

Replaces the CustomTkinter window. The pipeline is untouched: everything
here calls app/ui/worker.py, which imports no toolkit of any kind and did
not change when the window did.

Why a web view rather than a toolkit. The screen this app needs is a grid
of face thumbnails that reflows to the window, and a reflowing grid is the
one thing Tk makes hardest and CSS makes free. It also drops a system
dependency: Tk ships separately from Python, so `brew install
python-tk@3.12` was a documented setup step and a Homebrew Python without
it could not open the window at all. Every machine this runs on already
has a web view -- WebKit on macOS, WebView2 on Windows.

The bridge is deliberately thin. Python owns every decision; the page
renders what it is told and reports clicks back. Nothing in `Bridge` does
pipeline work itself, so the rules about what a scan means stay in one
place rather than being re-implemented in JavaScript.
"""

import base64
import dataclasses
import io
import json
import sys
import threading
import traceback
from pathlib import Path

import webview

from app.modes import DEFAULT_MODE, MODES, availability, get_mode, mode_ids
from app.ui.macos import relaunch_from_bundle, set_application_icon, set_application_name
from app.ui.worker import (
    apply_edit,
    frames_at,
    preview_frames,
    track_previews,
    Cancelled,
    ExportSettings,
    Person,
    ScanResult,
    ScanSettings,
    available_encoders,
    card_faces,
    default_encoder,
    export,
    find_shots,
    known_shots,
    name_people,
    plan_export,
    quality_for,
    scan,
    small_cards,
    snap_to_cuts,
)
from app.faces import library
from app.ui import jobs, tuning
from app.faces.cast import Answers, CardRef
from app.faces.edits import EditError
from app.ui.folder import (
    CastPerson,
    FolderScan,
    cast_of,
    detach_cards,
    discard_people,
    join_people,
    together,
    cast_preview_frames,
    export_cast,
    load_answers,
    name_cast_person,
    plan_cast_by_video,
    remember_answer,
    renumbered_answers,
    renumbered_people,
    reordered,
    repeated_seconds,
    same_file,
    scan_folder,
)
from app.video import cuts, scenepack
from app.video.cutter import (
    DEFAULT_EXPORT_FORMAT,
    EXPORT_FORMATS,
    CutterError,
    export_format_for,
    probe_clip,
)
from app.video.frames import describe_damage
from app.video.loader import PICKER_PATTERN, SUPPORTED_EXTENSIONS, VideoLoadError
from app.video.source import SourceMismatch
from app.video.timeline import format_timestamp

DEFAULT_OUTPUT_DIR = Path.home() / "Movies"
DEFAULT_FILENAME = "reel.mp4"
# A cut list's pictures. Small: there are two per row and a season reel
# has hundreds of rows, and the question a row answers -- is this the
# right person, does it open mid-turn -- is answerable at this size.
CUT_FRAME_WIDTH = 128
# What a "frame" nudge is worth when the footage will not say. Between
# 24 and 30 fps, so it is a nudge rather than a jump whatever the rate.
FALLBACK_FRAME_SECONDS = 1.0 / 25.0
QUALITY_LEVELS = ["Standard", "High", "Maximum"]
SAMPLE_INTERVALS = [0.25, 0.5, 1.0, 2.0]

WINDOW_TITLE = "FluxCutter"
# The artwork the built app's icons are made from (packaging/make_icon.py).
APP_ICON = Path(__file__).resolve().parents[2] / "packaging" / "icon.png"
WINDOW_SIZE = (1120, 760)
MINIMUM_SIZE = (900, 620)


def _page() -> str:
    """The window's HTML, from beside this module or from the bundle.

    PyInstaller unpacks data files to a temporary directory and points
    sys._MEIPASS at it, so the frozen app cannot look next to __file__.
    """
    bundled = getattr(sys, "_MEIPASS", None)
    candidates = [Path(__file__).with_name("window.html")]
    if bundled:
        candidates.insert(0, Path(bundled) / "window.html")

    for candidate in candidates:
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8")
    raise FileNotFoundError("window.html is missing from the installation")


def _data_uri(image) -> str:
    """A PIL thumbnail as something an <img> can show.

    Inlined rather than written to a temporary file and served: the crops
    are a few kilobytes each, there are rarely more than a few dozen, and a
    file on disk would need cleaning up after a window that may be killed.
    """
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _without_bars(image):
    """A face thumbnail with the black bars it was padded with cut off.

    `generate_thumbnail` letterboxes a crop into a square so every thumbnail
    is the same size, and the bars are pure black pixels. The gallery shows
    each face in a film frame and fills it, so bars would be empty black
    beside the face. Only rows and columns that are entirely zero are
    removed, so a dark face is never trimmed, and a picture that is nearly
    all bars is left alone.
    """
    from PIL import ImageChops

    rgb = image.convert("RGB")
    red, green, blue = rgb.split()
    brightest = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    box = brightest.point(lambda value: 255 if value else 0).getbbox()
    if box is None:
        return rgb
    left, top, right, bottom = box
    width, height = rgb.size
    if (right - left) * (bottom - top) < width * height * 0.25:
        return rgb
    return rgb.crop(box)


def _face_uri(image) -> str:
    """A face thumbnail as something an <img> can show, without its bars."""
    return _data_uri(_without_bars(image))


def output_path(folder: str, filename: str, export_format: str = DEFAULT_EXPORT_FORMAT) -> Path:
    """Where the next export will be written.

    The folder and the name are separate fields because they change on
    different rhythms: a folder is chosen once for a session's worth of
    reels, while the name follows whichever face is selected. The format
    is chosen beside the name, and it decides the extension: one that is
    missing is added, and a video extension that disagrees is replaced
    rather than refused -- nobody wants to be corrected about it.
    """
    directory = Path(folder.strip() or DEFAULT_OUTPUT_DIR).expanduser()
    if export_format not in EXPORT_FORMATS:
        export_format = DEFAULT_EXPORT_FORMAT
    return directory / with_extension(filename.strip() or DEFAULT_FILENAME, export_format)


def with_extension(name: str, export_format: str) -> str:
    """`name` saved as `export_format`: any video extension it has swapped."""
    return f"{_without_video_extension(name)}.{export_format}"


def _without_video_extension(name: str) -> str:
    """`name` less a video extension, if it ends in one. A dot that is not
    one -- `s01.part2` -- stays part of the name."""
    stem, dot, extension = name.rpartition(".")
    if dot and stem and f".{extension.lower()}" in SUPPORTED_EXTENSIONS:
        return stem
    return name


def _stem(name: str) -> str:
    """A file name without a video extension, for telling names apart."""
    return _without_video_extension(name.strip())


def _clock(seconds: float) -> str:
    """Seconds as m:ss, which is how long a reel is talked about."""
    minutes, remainder = divmod(max(0, int(round(seconds))), 60)
    return f"{minutes}:{remainder:02d}"


def _filename_part(name: str | None) -> str:
    """A person's name as it can appear in a filename.

    Spaces become hyphens and the case is lowered, so a name typed as
    "Jamie Lee" is a file called `episode-jamie-lee.mp4`. Characters a
    path cannot carry never reach here -- they are refused when the name
    is set (app/faces/edits.py) rather than quietly dropped now.
    """
    if not name:
        return ""
    return "-".join(name.split()).lower()


def _unique(names: list[str]) -> list[str]:
    """Each name once, the first spelling kept, in the order given."""
    seen: set[str] = set()
    kept = []
    for name in names:
        if name.casefold() not in seen:
            seen.add(name.casefold())
            kept.append(name)
    return kept


def _named_note(names: list[str]) -> str:
    """What the window says when names from other videos went on cards (#77)."""
    if len(names) == 1:
        listed = names[0]
    else:
        listed = ", ".join(names[:-1]) + " and " + names[-1]
    return f"Named {listed}, as in your other videos."


def _edit_note(operation: str, indexes: list[int], name: str = "") -> str:
    """What the window says after an edit, in the user's own terms."""
    named = ", ".join(f"#{index + 1}" for index in indexes)
    if operation == "merge":
        return f"Merged {named} into one person."
    if operation == "split":
        return f"Split #{indexes[0] + 1} apart."
    if operation == "rename":
        return (
            f"#{indexes[0] + 1} is now {name}."
            if name.strip()
            else f"Cleared the name on #{indexes[0] + 1}."
        )
    return f"Discarded {named}."


# What a video's tab keeps while another tab is showing: the scan, the
# settings it ran under, who is chosen, the file name suggested for them,
# the format, and the scene pack length. The rest of the bridge is the
# window as a whole -- the queue, the folder view, the library.
_TAB_STATE = (
    "_scan_result",
    "_scan_settings",
    "_selected",
    "_suggested_filename",
    "_format",
    "_pack_seconds",
)

# The cut list and what the scene pack was built from. Kept with the tab
# only while the list is the video view's: once a cast has been chosen in
# the folder view, these describe the cast's reel, and the tab's own list
# is planned again from its selection when it is next opened.
_TAB_CUTS = (
    "_cuts",
    "_plan",
    "_pack_pieces",
    "_pack_waiting",
    "_pack_missing",
    "_stopped_looking",
    "_pack_edge_loss",
    # Keyed by a cut's video position, which in the video view is always
    # 0: the tab's own video, and nobody else's.
    "_frame_seconds",
)


@dataclasses.dataclass(eq=False)
class _VideoTab:
    """One video scanned in the video view, and what was left on it.

    The tab showing keeps its state in the bridge's own attributes, as the
    one video in the window always did, so everything that reads them --
    choosing, the cut list, the pack, export -- reads the tab on screen
    without knowing tabs exist. A tab not showing keeps the same attributes
    in `saved` (`_TAB_STATE`, `_TAB_CUTS`) until it is opened again.
    """

    path: Path
    # "waiting" in the queue, "scanning", or "ready" with a scan to show.
    state: str = "waiting"
    # Its scan finished while another tab was showing, and it has not been
    # looked at since: the dot on the tab.
    fresh: bool = False
    # The queued scan that will fill it, while there is one.
    job: int | None = None
    # What it was scanned as -- animation or live action -- for the tab's
    # tooltip: each Scan press asks, so one tab can be either.
    mode: str | None = None
    saved: dict | None = None
    # What the file name box held when the tab was left. The page's, not
    # Python's: the box can hold a name typed by hand.
    filename: str = ""
    # Names that went on its cards by themselves this session (#77), said
    # under its cards for as long as they are on one.
    named: list[str] = dataclasses.field(default_factory=list)
    # Of those, the ones put on while it was not showing, said once when
    # it is next shown: the status line it was said in at the time has
    # usually been taken over by the next scan in the queue.
    unannounced: list[str] = dataclasses.field(default_factory=list)


class Bridge:
    """What the page may ask Python to do.

    Every method here is reachable from JavaScript, so each one is written
    as if the page were untrusted: arguments are validated, and anything
    that runs long goes to a worker thread rather than blocking the window.
    """

    def __init__(self, video_path: Path | None = None):
        self.window = None
        self._initial_video = str(video_path) if video_path else ""
        self._mode = DEFAULT_MODE
        # The cancel flag of the job that is running. The queue's runner
        # thread puts each job's own flag here before calling it, and that
        # thread is the only one that runs a job, so a worker reading this
        # is always reading its own -- while a cancel aimed at the running
        # job leaves the ones behind it alone (app/ui/jobs.py).
        self._cancel = threading.Event()
        self._queue = jobs.JobQueue(
            on_change=self._queue_changed, on_finished=self._job_finished
        )
        self._scan_result: ScanResult | None = None
        # A list, because a reel can be of more than one person. Empty
        # means nothing is chosen; order is the order they were picked.
        self._selected: list[Person] = []
        # Bumped on every selection change. A filmstrip is built off
        # the main thread and can land after the user has clicked
        # again, so a stale one is dropped rather than drawn over the
        # selection it does not belong to.
        self._preview_token = 0
        # The settings the current scan ran under. Edits are written
        # back to the cache entry those settings key, so they have to
        # be the same ones, not a fresh default that happens to look
        # similar.
        self._scan_settings: ScanSettings | None = None
        self._suggested_filename = ""
        # What the next reel is saved as. Follows the video just scanned --
        # an MKV makes an MKV reel -- until someone picks another.
        self._format = DEFAULT_EXPORT_FORMAT
        # A folder is its own view with its own state, so opening one does
        # not throw away the videos already scanned, or the reverse. One
        # cast of several videos, in the order a reel joins them
        # (`move_folder_video`).
        self._folder: FolderScan | None = None
        self._answers = Answers()
        self._cast: list[CastPerson] = []
        self._questions: list = []
        # A list, as in one video: a reel can be of several people.
        self._cast_chosen: list[CastPerson] = []
        # "Not them" to a suggested name: which card, by what does not
        # change when the gallery renumbers, and which name. Saved in the
        # people library so it holds after the window closes; this set is
        # the fallback when the library cannot be written.
        self._declined: set[tuple] = set()
        # The reel the current selection would cut, as a list that can be
        # edited (app/video/cuts.py). Rebuilt whenever the selection
        # changes, because it describes that selection's reel and nothing
        # else; an export cuts this rather than planning again.
        self._cuts: list[cuts.Cut] = []
        # The list as planned, before a scene pack chose from it: what a
        # new pack length is chosen from again, rather than from the last
        # pack's choice (app/video/scenepack.py).
        self._plan: list[cuts.Cut] = []
        # The scene pack's length in seconds, or None for a whole reel. It
        # outlives the selection, so choosing someone else gives their pack.
        self._pack_seconds: float | None = None
        # The pieces the current pack was chosen from, for saying how much
        # there was; and whether it is waiting on shots still being found.
        self._pack_pieces: list[scenepack.Piece] = []
        self._pack_waiting = False
        # The plan's videos whose shots are not known yet. Until they are,
        # the pieces are only part of the answer, so neither a pack nor the
        # longest one that could be made can be given.
        self._pack_missing: list[int] = []
        # Whether the read those shots need was cancelled or failed. Set so
        # the panel stops saying it is working the figure out when nothing
        # is; cleared when a pack length asks for the shots outright.
        self._stopped_looking = False
        # What cutting changes each piece's length by (scenepack.edge_loss_at).
        self._pack_edge_loss = scenepack.EDGE_LOSS_SECONDS
        # Shots found this session, by (video path, interval): kept on disk
        # too, but a video moved since its scan cannot be keyed there, and
        # without these its pack would wait for shots already found.
        self._shots_found: dict[tuple[str, float], list] = {}
        # Which selection the list belongs to: a cut's video number means
        # a position in the set of videos in one view and nothing at all in
        # the other, and both views can hold a selection at once. "folder"
        # is any set, whether a folder or videos picked by hand filled it.
        self._cuts_view = "video"
        # video position -> how long one frame of it lasts, since probing
        # opens the file and the answer cannot change under us.
        self._frame_seconds: dict[int, float] = {}
        # Every video scanned in the video view this session, in the order
        # they were first scanned, and the one on screen. A second video
        # scanned is a second tab rather than the end of the first one's
        # cards (#71). `_tabs_lock` because a scan finishes on the runner
        # thread while the page can be switching tabs on its own.
        self._tabs: list[_VideoTab] = []
        self._active_tab: _VideoTab | None = None
        self._tabs_lock = threading.RLock()

    # ------------------------------------------------------------- helpers

    def _emit(self, function: str, payload=None) -> None:
        """Calls a function on the page. Safe from a worker thread."""
        if self.window is None:
            return
        argument = "" if payload is None else json.dumps(payload)
        try:
            self.window.evaluate_js(f"{function}({argument})")
        except Exception:
            # The window closed underneath a worker that was still
            # reporting. Losing the update is correct; raising is not.
            pass

    def _status(self, text: str) -> None:
        self._emit("onStatus", {"text": text})

    def _busy(self) -> bool:
        """Whether a job is running or waiting to.

        What the window refuses while it is true is everything that would
        change what a queued job is about to do: a correction to the
        identities, a name, a tuning knob, the set of videos. Choosing
        somebody and describing their reel is not among them -- that is
        how a second job gets queued at all -- because a job is handed
        what it needs when it is queued and reads nothing afterwards.
        """
        return self._queue.active()

    def _start(self, target, *args, **about) -> jobs.Job | None:
        """Queues `target(*args)`, to run when the jobs before it are done.

        `about` is what the queue needs to draw the job and to know what it
        reads; see `jobs.JobQueue.add`. Returns the job, or None when the
        queue already holds one with the same key.
        """

        def run(cancel: threading.Event) -> None:
            # Where every worker below looks for its cancel flag.
            self._cancel = cancel
            target(*args)

        return self._queue.add(run, **about)

    def _busy_with(self, video: Path) -> bool:
        """Whether a queued job reads or rewrites this one video.

        What the video view's corrections are refused for. A merge on one
        tab cannot disturb an export of another tab's video, or a scan of a
        third, so they no longer wait for the whole queue to empty (#71).
        A scan of a folder or a set of videos counts whatever is in it: it
        can be reading this very video, and writing the kept scan that a
        correction here writes too.
        """
        wanted = str(video)
        for job in self._queue.jobs():
            key = job.key or ()
            if key[:1] == ("scan",):
                if key[1] == wanted:
                    return True
            elif job.kind == "scan":
                return True
            if key[:1] == ("shots",) and any(path == wanted for path, _ in key[1]):
                return True
            if any(str(getattr(needed, "video_path", "")) == wanted for needed in job.needs):
                return True
        return False

    # ------------------------------------------------------------ the queue

    def _queue_payload(self) -> dict:
        """The queue as the page lists it: what runs, and what waits."""
        queued = self._queue.jobs()
        return {
            "queue": [
                {
                    "id": job.id,
                    "kind": job.kind,
                    "title": job.title,
                    "detail": job.detail,
                    "status": job.status,
                    "running": job.running,
                    # Asked to stop and not stopped yet: an export finishes
                    # the cut it is in the middle of first.
                    "stopping": job.running and job.cancel.is_set(),
                }
                for job in queued
            ],
            "waiting": sum(1 for job in queued if not job.running),
        }

    def _queue_changed(self) -> None:
        """Redraws the queue. Called from the runner thread as well as this one."""
        self._emit("onQueue", self._queue_payload())

    def _queued_already(self, key: tuple, what: str) -> dict | None:
        """The refusal for a job the queue already holds, or None to go ahead.

        Pressing Scan twice is the obvious way to ask for one, and the
        second read would find exactly what the first is finding, half an
        hour later. Said out loud rather than swallowed: `JobQueue.add`
        refuses a repeated key in silence, and a button that looks ignored
        gets pressed again.
        """
        if self._queue.keyed(key) is None:
            return None
        return {
            "started": False,
            "reason": f"{what} is already in the queue.",
            **self._queue_payload(),
        }

    def _job_finished(self, job: jobs.Job) -> None:
        """Lets go of what a finished job was the last to need."""
        for owned in job.needs:
            self._release(owned)
        if job.error is not None:
            # A worker that let something through. Each of them reports its
            # own failures, so this should never fire -- and if it does, a
            # job that vanished without a word would be worse.
            self._emit(
                "onFailed", {"title": f"{job.title} failed", "detail": str(job.error)}
            )

    def _release(self, owned) -> None:
        """Closes a scan's footage handle, once nothing needs it any more.

        A new scan replaces the one on screen, and the old one's descriptor
        would once have been closed there and then. With a queue it can
        still be the footage a queued export is going to cut, so the close
        waits for the last job that needs it (`jobs.Job.needs`).
        """
        if owned is None or owned is self._scan_result or owned is self._folder:
            return
        # A tab not on screen still has its scan to show when it is opened.
        if any(owned is self._result_of(tab) for tab in self._tabs):
            return
        if self._queue.holds(owned):
            return
        owned.close()

    # ---------------------------------------------------------------- tabs

    def _result_of(self, tab: _VideoTab) -> ScanResult | None:
        """The scan a tab shows: the bridge's own while it is on screen."""
        if tab is self._active_tab:
            return self._scan_result
        return (tab.saved or {}).get("_scan_result")

    def _tab_for(self, video: Path) -> _VideoTab | None:
        wanted = str(video)
        return next((tab for tab in self._tabs if str(tab.path) == wanted), None)

    def _adopt(self) -> None:
        """Gives a scan already on screen a tab of its own, if it has none.

        Every scan the window makes arrives through a tab, so this is for
        one put there some other way -- which is how the tests load one.
        """
        if self._active_tab is None and self._scan_result is not None:
            tab = _VideoTab(
                path=self._scan_result.video_path,
                state="ready",
                mode=self._scan_settings.mode if self._scan_settings is not None else None,
            )
            self._tabs.insert(0, tab)
            self._active_tab = tab

    def _stash(self, tab: _VideoTab, filename: str) -> None:
        """Puts the tab on screen away, with everything that was left on it."""
        saved = {name: getattr(self, name) for name in _TAB_STATE}
        if self._cuts_view == "video":
            saved.update({name: getattr(self, name) for name in _TAB_CUTS})
        tab.saved = saved
        tab.filename = filename

    def _unstash(self, tab: _VideoTab | None) -> None:
        """Puts a tab's state back on screen -- or an empty video view for None.

        A tab opened for the first time takes the scene pack length already
        in use, as a new scan always did: a pack of each episode is one
        length typed once. Opened again, it has its own.
        """
        saved = (tab.saved if tab is not None else None) or {}
        result = saved.get("_scan_result")
        self._scan_result = result
        self._scan_settings = saved.get("_scan_settings")
        self._selected = list(saved.get("_selected", []))
        self._suggested_filename = saved.get("_suggested_filename", "")
        self._format = saved.get(
            "_format",
            export_format_for(result.video_path) if result is not None else self._format,
        )
        if "_pack_seconds" in saved:
            self._pack_seconds = saved["_pack_seconds"]
        self._preview_token += 1
        self._cuts_view = "video"
        if "_cuts" in saved:
            for name in _TAB_CUTS:
                setattr(self, name, saved[name])
            if self._pack_missing:
                # Waiting on shots when it was left, which may have been
                # found since. Edits to a list with no pack on are kept:
                # only the pieces the longest-pack figure rests on are
                # worked out again.
                kept = self._cuts
                packed = self._packed(self._plan)
                self._cuts = packed if self._pack_seconds is not None else kept
        else:
            self._frame_seconds = {}
            self._rebuild_cuts()
        if tab is not None:
            tab.saved = None

    def _tabs_payload(self) -> dict:
        """The tabs as the page draws them, and which one is on screen."""
        tabs = []
        for tab in self._tabs:
            result = self._result_of(tab)
            tabs.append(
                {
                    "path": str(tab.path),
                    "name": tab.path.name,
                    "state": tab.state,
                    "people": len(result.people) if result is not None else None,
                    "fresh": tab.fresh,
                    "active": tab is self._active_tab,
                    "type": MODES[tab.mode].display_name if tab.mode in MODES else None,
                }
            )
        return {"tabs": tabs}

    def _tabs_changed(self) -> None:
        self._emit("onTabs", self._tabs_payload())

    def _tab_view(self) -> dict:
        """Everything the page needs to put the tab on screen back as it was left."""
        tab = self._active_tab
        result = self._scan_result
        if tab is None:
            return {"opened": True, "path": "", "state": None, "video": None, **self._tabs_payload()}
        name = tab.filename or with_extension(DEFAULT_FILENAME, self._format)
        return {
            "opened": True,
            "path": str(tab.path),
            "state": tab.state,
            "video": self._scan_payload(result) if result is not None else None,
            "selection": self._selection_answer() if result is not None and self._selected else None,
            "filename": with_extension(name, self._format),
            "format": self._format,
            "pack": _clock(self._pack_seconds) if self._pack_seconds is not None else "",
            **self._tabs_payload(),
        }

    def open_tab(self, video: str, current_filename: str = "") -> dict:
        """Shows one scanned video's tab, as it was left.

        `current_filename` is what the file name box holds now, kept with
        the tab being left so a name typed there is still there on return.
        """
        with self._tabs_lock:
            self._adopt()
            tab = self._tab_for(Path(video))
            if tab is None:
                return {"opened": False, **self._tabs_payload()}
            if tab is not self._active_tab:
                if self._active_tab is not None:
                    self._stash(self._active_tab, current_filename)
                self._active_tab = tab
                self._unstash(tab)
            tab.fresh = False
            named = self._name_on_screen()
            return {**self._tab_view(), "named": named}

    def _name_on_screen(self) -> list[str]:
        """Names the cards on screen that are clearly someone named in
        another video, whichever way the tab came on screen (#77).

        Returns what the page should say was named: the names just put
        on, and any put on while the tab was not showing. Called with the
        tabs locked.
        """
        tab = self._active_tab
        named: list[str] = []
        if self._scan_result is not None and not self._busy_with(self._scan_result.video_path):
            chosen = {p.index for p in self._selected}
            self._scan_result, named = self._name_known(self._scan_result, self._scan_settings)
            self._selected = [p for p in self._scan_result.people if p.index in chosen]
        if tab is None:
            return named
        said = _unique(tab.unannounced + named)
        tab.unannounced = []
        tab.named = _unique(tab.named + named)
        return said

    def close_tab(self, video: str, current_filename: str = "") -> dict:
        """Closes a video's tab, and takes its scan out of the queue if it is in it.

        An export already queued from it still runs: it was handed its scan
        when it was queued, and the footage stays open until it is done.
        """
        # Asked before the tabs are locked: a scan finishing while the
        # dialog is open would otherwise hold up the queue until it closed.
        tab = self._tab_for(Path(video))
        queued = self._queue.find(tab.job) if tab is not None and tab.job is not None else None
        if queued is not None and self.window is not None:
            if not self.window.create_confirmation_dialog(
                f"Stop scanning {tab.path.name}?",
                f"Its scan comes out of the queue"
                f"{' and stops' if queued.running else ''}, and its tab closes. "
                f"A scan already finished and kept is not deleted.",
            ):
                return {"closed": False, **self._tabs_payload()}
        with self._tabs_lock:
            self._adopt()
            tab = self._tab_for(Path(video))
            if tab is None:
                return {"closed": False, **self._tabs_payload()}
            queued = self._queue.find(tab.job) if tab.job is not None else None
            position = self._tabs.index(tab)
            self._tabs.remove(tab)
            old = self._result_of(tab)
            named: list[str] = []
            if tab is self._active_tab:
                # The tab beside it, as closing a tab anywhere else does.
                beside = self._tabs[min(position, len(self._tabs) - 1)] if self._tabs else None
                self._active_tab = beside
                self._unstash(beside)
                if beside is not None:
                    beside.fresh = False
                    named = self._name_on_screen()
            tab.saved = None
            self._release(old)
            if queued is not None:
                stopped = self._queue.cancel(queued.id)
                if stopped is not None and not stopped.running:
                    self._dropped(stopped)
            return {"closed": True, **self._tab_view(), "named": named}

    def _scan_ended(self, tab: _VideoTab) -> None:
        """A tab's scan that will not arrive: cancelled, failed or dropped.

        A tab that had cards keeps them. One that never had any goes, since
        a tab with nothing in it is a tab with nothing to do.
        """
        moved = False
        with self._tabs_lock:
            tab.job = None
            if tab not in self._tabs:
                return
            if self._result_of(tab) is not None:
                tab.state = "ready"
            else:
                position = self._tabs.index(tab)
                self._tabs.remove(tab)
                if tab is self._active_tab:
                    beside = self._tabs[min(position, len(self._tabs) - 1)] if self._tabs else None
                    self._active_tab = beside
                    self._unstash(beside)
                    moved = beside is not None
            view = None
            if moved:
                named = self._name_on_screen()
                view = {**self._tab_view(), "named": named}
        if view is not None:
            # The tab on screen went, so the page shows the one beside it.
            self._emit("onTabOpened", view)
        self._tabs_changed()

    # -------------------------------------------------------- what to draw

    def initial_state(self) -> dict:
        """Everything the page needs to render itself once, at startup."""
        return {
            "video": self._initial_video,
            "modes": [
                {"id": mode, "label": MODES[mode].display_name} for mode in mode_ids()
            ],
            "mode": self._mode,
            "intervals": SAMPLE_INTERVALS,
            "interval": ScanSettings().sample_interval,
            "encoders": available_encoders(),
            "encoder": default_encoder(),
            "qualities": QUALITY_LEVELS,
            "quality": "High",
            "folder": str(DEFAULT_OUTPUT_DIR),
            "filename": DEFAULT_FILENAME,
            "formats": [{"id": key, "label": label} for key, label in EXPORT_FORMATS.items()],
            "format": self._format,
            "status": self._availability_text(self._mode),
            "tuning": tuning.describe(self._mode),
        }

    def _availability_text(self, mode: str) -> str:
        state = availability(mode)
        name = MODES[mode].display_name
        if state.usable:
            return f"{name} mode. Ready to scan."
        return f"{name} mode. {state.describe()}."

    # ------------------------------------------------------------- choices

    def choose_video(self) -> dict:
        """One video or several, for the next press of Scan (#73).

        Each is scanned on its own into a tab of its own; a reel across
        several videos is the folder view's.
        """
        chosen = self.window.create_file_dialog(
            webview.FileDialog.OPEN,
            allow_multiple=True,
            file_types=(f"Video files ({PICKER_PATTERN})", "All files (*.*)"),
        )
        paths = [str(path) for path in (chosen or [])]
        return {"paths": paths, "path": paths[0] if paths else None}

    def choose_folder(self) -> dict:
        chosen = self.window.create_file_dialog(webview.FileDialog.FOLDER)
        if not chosen:
            return {"path": None}
        return {"path": str(chosen[0])}

    def scan_types(self) -> dict:
        """The two kinds of footage, for the question Scan asks first.

        Asked fresh each time rather than read once at startup: a model
        fetched by the last scan is not one this one still needs.
        """
        return {
            "types": [
                {
                    "id": mode,
                    "label": MODES[mode].display_name,
                    "ready": availability(mode).usable,
                    "needs": None if availability(mode).usable else availability(mode).describe(),
                }
                for mode in mode_ids()
            ]
        }

    def set_mode(self, mode: str) -> dict:
        """Records the content type and says what it still needs.

        Choosing a mode whose weights are missing is allowed -- the scan
        fetches them with a progress bar. What is not allowed is finding
        out only after a long scan, so the requirement is stated now.
        """
        if mode not in MODES:
            return {"status": self._availability_text(self._mode)}
        self._mode = mode
        return {"status": self._availability_text(mode), "tuning": tuning.describe(mode)}

    # ------------------------------------------------------------- tuning

    def _tuned(self, interval: float) -> ScanSettings:
        """The mode's settings, with whatever someone changed in Advanced."""
        return tuning.apply(
            ScanSettings.for_mode(self._mode, sample_interval=interval),
            tuning.changed(self._mode),
        )

    def set_tuning(self, key: str, value=None) -> dict:
        """Changes one Advanced setting for the current mode, or puts it back."""
        if self._busy():
            return {"applied": False, "reason": "Not while a job is running.", "tuning": tuning.describe(self._mode)}
        try:
            tuning.set_value(self._mode, key, value)
        except (KeyError, ValueError, TypeError):
            return {"applied": False, "reason": "That is not a setting.", "tuning": tuning.describe(self._mode)}
        except OSError:
            return {"applied": False, "reason": "The setting could not be saved.", "tuning": tuning.describe(self._mode)}
        return {"applied": True, "tuning": tuning.describe(self._mode)}

    def reset_tuning(self) -> dict:
        """Puts every Advanced setting back to the current mode's own."""
        if self._busy():
            return {"applied": False, "reason": "Not while a job is running.", "tuning": tuning.describe(self._mode)}
        try:
            tuning.reset(self._mode)
        except OSError:
            return {"applied": False, "reason": "The settings could not be saved.", "tuning": tuning.describe(self._mode)}
        return {"applied": True, "tuning": tuning.describe(self._mode)}

    # ---------------------------------------------------------------- scan

    def start_scan(self, video: str, mode: str, interval: float) -> dict:
        """Queues a scan of one video. It runs when the jobs before it are done."""
        return self.start_scans([video] if video else [], mode, interval)

    def start_scans(self, videos, mode: str, interval: float) -> dict:
        """Queues a scan of each video chosen, each into a tab of its own (#73).

        All at the one content type and sampling interval asked for. A video
        whose scan is already on its way to its tab is passed over and said
        so; the rest are queued. Videos already scanned with people chosen
        or cuts edited on them are named in one question first, since a new
        scan clears both.
        """
        paths = [Path(str(video).strip()) for video in (videos or []) if str(video).strip()]
        paths = [path for path in paths if path.is_file()]
        if not paths:
            return {"started": False, "reason": "Choose a video first."}

        if mode in MODES:
            self._mode = mode
        settings = self._tuned(float(interval))

        refusals: dict[Path, str] = {}
        for path in paths:
            if self._queue.keyed(("scan", str(path), settings)) is not None:
                refusals[path] = "That scan is already in the queue." if len(paths) == 1 else (
                    f"{path.name} is already in the queue."
                )
                continue
            tab = self._tab_for(path)
            if tab is not None and tab.job is not None and self._queue.find(tab.job) is not None:
                # One tab per video, and one scan on its way to it: two
                # would arrive one after the other, the second undoing what
                # was chosen on the first.
                refusals[path] = f"{path.name} is already being scanned."
        wanted = [path for path in paths if path not in refusals]
        if not wanted:
            return {
                "started": False,
                "reason": " ".join(dict.fromkeys(refusals.values())),
                **self._queue_payload(),
            }

        # Asked before the tabs are locked: a scan finishing while the
        # dialog is open would otherwise hold up the queue until it closed.
        worked = [path for path in wanted if (tab := self._tab_for(path)) and self._left_work_on(tab)]
        if worked and self.window is not None:
            names = ", ".join(path.name for path in worked)
            if not self.window.create_confirmation_dialog(
                f"Scan {names} again?" if len(worked) == 1 else f"Scan {len(worked)} videos again?",
                (
                    "The new scan replaces its tab when it is done."
                    if len(worked) == 1
                    else f"{names} have work on them. Each new scan replaces its tab when it is done."
                )
                + " The people chosen there and any edits to their cut list are cleared.",
            ):
                return {"started": False, "reason": None, **self._queue_payload()}

        with self._tabs_lock:
            self._adopt()
            for path in wanted:
                self._queue_scan(path, settings)
        self._tabs_changed()
        note = None
        if refusals:
            others = len(wanted)
            note = (
                " ".join(refusals.values())
                + f" Queued the other {others if others > 1 else 'one'}."
            )
        return {
            "started": True,
            "queued": len(wanted),
            "note": note,
            **self._queue_payload(),
            **self._tabs_payload(),
        }

    def _queue_scan(self, path: Path, settings: ScanSettings) -> None:
        """Queues one video's scan and gives it its tab. Called with the tabs locked.

        The settings are the scan's own, handed to its worker. They are not
        the tab on screen's until its scan arrives: an edit made there
        meanwhile is written under the settings its cards came from.
        """
        tab = self._tab_for(path)
        job = self._start(
            self._scan_worker,
            path,
            settings,
            kind="scan",
            title="Scan",
            detail=path.name,
            status=f"Scanning {path.name}…",
            key=("scan", str(path), settings),
        )
        if tab is None:
            tab = _VideoTab(path=path)
            self._tabs.append(tab)
            if self._active_tab is None:
                # The first video scanned is the one on screen, as it
                # always was. Later ones wait in their tabs until opened.
                self._active_tab = tab
                self._unstash(None)
        if job is not None and job.state == "waiting":
            tab.state = "waiting"
        tab.job = job.id if job is not None else None
        tab.mode = settings.mode

    def _left_work_on(self, tab: _VideoTab) -> bool:
        """Whether a tab has people chosen or cuts edited, which a new scan clears."""
        if tab is self._active_tab:
            selected, edited = self._selected, self._cuts_view == "video" and any(
                cut.changed or cut.dropped for cut in self._cuts
            )
        else:
            saved = tab.saved or {}
            selected = saved.get("_selected", [])
            edited = any(cut.changed or cut.dropped for cut in saved.get("_cuts", []))
        return bool(selected) or edited

    def _scan_worker(self, video_path: Path, settings: ScanSettings) -> None:
        """Runs on a worker thread. Only reports; never touches the DOM."""

        with self._tabs_lock:
            self._adopt()
            tab = self._tab_for(video_path)
            if tab is None:
                tab = _VideoTab(path=video_path)
                self._tabs.append(tab)
                if self._active_tab is None:
                    self._active_tab = tab
                    self._unstash(None)
            tab.state = "scanning"
            tab.mode = settings.mode
        self._tabs_changed()

        def report(fraction: float, timestamp: float) -> None:
            # The video too, so its tab can show how far it has got.
            self._emit(
                "onScanProgress",
                {"fraction": fraction, "timestamp": timestamp, "video": str(video_path)},
            )

        def downloading(description: str, fraction: float, done: int, total: int) -> None:
            self._emit(
                "onDownload",
                {"description": description, "fraction": fraction, "done": done, "total": total},
            )

        try:
            result = scan(
                video_path,
                settings=settings,
                on_progress=report,
                cancel=self._cancel,
                on_download=downloading,
            )
        except Cancelled:
            self._scan_ended(tab)
            self._emit("onScanCancelled")
            return
        except Exception as error:
            self._scan_ended(tab)
            self._emit("onFailed", {"title": "Scan failed", "detail": str(error)})
            return

        named = []
        if tab in self._tabs:
            result, named = self._name_known(result, settings)
        with self._tabs_lock:
            tab.job = None
            if tab not in self._tabs:
                # Closed while it was being scanned. The scan is kept on
                # disk as every scan is; the window has no tab to put it in.
                self._release(result)
                return
            tab.state = "ready"
            tab.named = _unique(tab.named + named)
            if tab is not self._active_tab:
                self._fill_tab_behind(tab, result, settings)
                tab.unannounced = _unique(tab.unannounced + named)
                payload = None
            else:
                replaced = self._scan_result
                self._scan_result = result
                # The settings this scan ran under. An edit is written back
                # to the kept scan these key, so they have to be the ones
                # its cards came from.
                self._scan_settings = settings
                # An export queued against the scan this one replaces is
                # still going to cut that footage, so the handle is let go
                # of only when no job needs it any more.
                self._release(replaced)
                self._selected = []
                if self._cuts_view == "video":
                    self._rebuild_cuts()
                self._format = export_format_for(result.video_path)
                # The last suggestion is deliberately kept. Forgetting it
                # made the file name already in the box look typed by hand,
                # so it survived and a reel of this video was saved under
                # the previous one's name.
                payload = {**self._scan_payload(result), "format": self._format, "named": named}
        if payload is None:
            people = len(result.people)
            self._emit(
                "onStatus",
                {
                    "text": f"{video_path.name} is scanned: {people} "
                    f"{'person' if people == 1 else 'people'}. Its tab is ready."
                    + (f" {note}" if (note := describe_damage(video_path.name, result.damaged)) else "")
                    + (f" {_named_note(named)}" if named else ""),
                    # The People panel counts their videos, so it is redrawn.
                    "named": bool(named),
                },
            )
        else:
            self._emit("onScanned", payload)
        self._tabs_changed()

    def _fill_tab_behind(self, tab: _VideoTab, result: ScanResult, settings: ScanSettings) -> None:
        """Puts a finished scan in a tab that is not on screen, and marks it new.

        Nothing on screen changes: the scan waits, with a dot on its tab,
        for whoever is busy with another video to open it.
        """
        replaced = self._result_of(tab)
        tab.saved = {
            "_scan_result": result,
            "_scan_settings": settings,
            "_selected": [],
            "_suggested_filename": "",
            "_format": export_format_for(result.video_path),
        }
        tab.filename = ""
        tab.fresh = True
        self._release(replaced)

    # ------------------------------------------------------- suggestions

    @staticmethod
    def _card_identity(result: ScanResult, person: Person) -> tuple:
        return (result.video_path.name, round(person.first_seen, 3), person.detection_count)

    @classmethod
    def _card_key(cls, result: ScanResult, person: Person) -> str:
        """The same identity as a string, the form the library keeps."""
        return "|".join(str(part) for part in cls._card_identity(result, person))

    def _is_declined(self, result: ScanResult, person: Person, name: str, saved: dict) -> bool:
        return (self._card_identity(result, person), name) in self._declined or (
            self._card_key(result, person) in saved.get(name.casefold(), set())
        )

    def _decline(self, result: ScanResult, person: Person, name: str) -> None:
        self._declined.add((self._card_identity(result, person), name))
        library.decline(name, self._card_key(result, person))

    def _matches(self, result: ScanResult, mode: str) -> library.Matches:
        """What the people library makes of a scan's cards (#77).

        A card anyone said "not them" to, or whose name was cleared or
        changed, is neither named nor offered that name again.
        """
        spec = get_mode(mode)
        saved = library.declined()
        refused = set()
        # A copy: the page's thread can add a "not them" while a scan
        # arriving on the queue's is matched here.
        said = tuple(self._declined)
        for position, person in enumerate(result.people):
            identity = self._card_identity(result, person)
            key = self._card_key(result, person)
            refused.update((position, name) for name, cards in saved.items() if key in cards)
            refused.update((position, name.casefold()) for seen, name in said if seen == identity)
        try:
            return library.match(
                [person.group for person in result.people],
                spec.grouping.similarity_threshold,
                spec.naming.automatic,
                spec.naming.same_person,
                refused=refused,
                small=small_cards(result, spec.naming.min_face_share),
            )
        except Exception:
            # Names are a convenience and must not stop the cards being
            # shown, but a failure here once hid every suggestion without a
            # word (#77), so it is at least said where a developer looks.
            traceback.print_exc()
            return library.Matches([], [])

    def _name_known(self, result: ScanResult, settings: ScanSettings | None) -> tuple[ScanResult, list[str]]:
        """Names the cards that are clearly someone named in another video.

        Done when a scan arrives and when a tab is opened, so a name given
        in one tab is on the right card in the next (#77). Names given
        this way are saved like any other: the kept scan and the people
        library both learn them. Returns the scan and the names given.
        """
        if settings is None:
            return result, []
        named = self._matches(result, settings.mode).named
        if not named:
            return result, []
        try:
            updated = name_people(result, settings, {s.card: s.name for s in named})
        except EditError:
            return result, []
        return updated, [s.name for s in named]

    def _suggestions(self, result: ScanResult) -> dict[int, str]:
        """Names from earlier videos for this scan's unnamed cards, by index.

        Shown as "Name?". Anything the library would name outright is
        offered here too: it is named for real when the scan arrives or its
        tab is opened, and asking is the safe thing in between.
        """
        # The mode the cards were made in, which need not be the one the
        # window is set to now: one tab can be animation and the next not.
        mode = self._scan_settings.mode if self._scan_settings is not None else self._mode
        found = self._matches(result, mode)
        return {
            result.people[s.card].index: s.name for s in found.named + found.offered
        }

    def decline_suggestion(self, index: int, name: str) -> dict:
        """Says a suggested name is wrong for one card in the video view."""
        if self._scan_result is None or self._busy_with(self._scan_result.video_path):
            return {"applied": False}
        person = next((p for p in self._scan_result.people if p.index == int(index)), None)
        if person is None:
            return {"applied": False}
        self._decline(self._scan_result, person, name)
        return {"applied": True, **self._scan_payload(self._scan_result)}

    def decline_cast_suggestion(self, index: int, name: str) -> dict:
        """Says a suggested name is wrong for one person in the folder view."""
        if self._busy() or self._folder is None:
            return {"applied": False}
        member = next((p for p in self._cast if p.index == int(index)), None)
        if member is None:
            return {"applied": False}
        for video, card in member.appearances:
            self._decline(self._folder.videos[video], card, name)
        return {"applied": True, **self._cast_payload()}

    def _cast_suggestions(self) -> dict[int, str]:
        """A name from earlier videos for each unnamed person in the cast.

        Suggested per video, and a person takes the name any of their cards
        was given, the strongest if more than one. A name only goes to one
        person: if two claim it, neither is sure enough to be offered it.
        """
        assert self._folder is not None
        by_card: dict[tuple[int, int], tuple[str, float]] = {}
        saved = library.declined()
        floor = get_mode(self._folder.settings.mode).grouping.similarity_threshold
        for video, result in enumerate(self._folder.videos):
            try:
                found = library.suggest([p.group for p in result.people], floor)
            except Exception:
                continue
            for suggestion in found:
                person = result.people[suggestion.card]
                if self._is_declined(result, person, suggestion.name, saved):
                    continue
                by_card[(video, person.index)] = (suggestion.name, suggestion.similarity)

        claims: dict[str, list[tuple[float, int]]] = {}
        for member in self._cast:
            if member.name:
                continue
            offered = [by_card[(v, c.index)] for v, c in member.appearances if (v, c.index) in by_card]
            if offered:
                name, score = max(offered, key=lambda o: o[1])
                claims.setdefault(name, []).append((score, member.index))
        return {members[0][1]: name for name, members in claims.items() if len(members) == 1}

    def _scan_payload(self, result: ScanResult) -> dict:
        suggested = self._suggestions(result)
        return {
            "people": [
                {
                    "index": person.index,
                    "name": person.name,
                    "label": person.label,
                    "suggestion": suggested.get(person.index),
                    "thumbnail": _face_uri(person.thumbnail),
                    "detections": person.detection_count,
                    "firstSeen": person.first_seen,
                    "lastSeen": person.last_seen,
                }
                for person in result.people
            ],
            "frames": result.frame_count,
            "detections": result.detection_count,
            "unassigned": result.unassigned_count,
            "elapsed": result.elapsed_seconds,
            "videoName": result.video_path.name,
            # An instant gallery looks like a scan that did not really
            # look, so the window says when it reused one and what that
            # saved rather than leaving the speed unexplained.
            "reused": result.reused,
            "originalSeconds": result.original_seconds,
            # Names from other videos that went on these cards by
            # themselves and are still on one: said under the cards, where
            # the next scan in the queue cannot talk over it (#77).
            "autoNamed": self._auto_named(result),
            # Where the scan read past damaged bytes, said with the scan.
            "damage": describe_damage(result.video_path.name, result.damaged),
        }

    def _auto_named(self, result: ScanResult) -> list[str]:
        tab = self._active_tab
        if tab is None or result is not self._scan_result:
            return []
        on_cards = {person.name.casefold() for person in result.people if person.name}
        return [name for name in tab.named if name.casefold() in on_cards]

    # ---------------------------------------------------- the named people

    def named_people(self) -> dict:
        """Everyone named so far, for the People panel.

        Each with a face from every video they were named in, so two
        entries that are the same person look it -- which is how "Coach"
        and "Bald Man" get noticed and merged.
        """
        try:
            everyone = library.known()
        except Exception:
            everyone = []
        return {
            "people": [
                {
                    "name": person.name,
                    "videos": person.videos,
                    "kind": "animation" if person.space.startswith("ccip") else "live action",
                    "faces": [
                        {"video": video, "image": "data:image/jpeg;base64," + picture}
                        for video, picture in person.pictures
                    ],
                    "videoNames": list(person.video_names),
                    # Only someone in the same embedding space: a drawn face
                    # and a filmed one are not comparable, so not mergeable.
                    "mergeInto": [
                        other.name
                        for other in everyone
                        if other.space == person.space and other.name != person.name
                    ],
                }
                for person in everyone
            ]
        }

    def rename_named(self, old: str, new: str) -> dict:
        """Renames someone everywhere, or merges them into someone else.

        A merge asks first, since two people made one cannot be told apart
        again from here -- the faces are pooled under one name.
        """
        if self._busy():
            return {"applied": False, "reason": "Not while a job is running."}
        new = (new or "").strip()
        existing = next(
            (p for p in library.known() if p.name.casefold() == new.casefold()), None
        )
        merging = existing is not None and existing.name.casefold() != old.casefold()
        if merging and self.window is not None:
            if not self.window.create_confirmation_dialog(
                f"Merge {old} into {existing.name}?",
                f"Every face saved as {old} becomes {existing.name}, and the name "
                f"changes on their cards in every video. Later scans know them "
                f"as {existing.name} only.",
            ):
                return {"applied": False, "reason": None}
        try:
            count = library.rename(old, new)
        except EditError as error:
            return {"applied": False, "reason": str(error)}
        if not count:
            return {"applied": False, "reason": f"Nobody called {old} is saved."}
        final = existing.name if merging else new
        self._rename_on_screen(old, final)
        note = f"Merged {old} into {final}." if merging else f"{old} is now {final}."
        return {"applied": True, "note": note, **self.named_people(), **self._redraw()}

    def forget_named(self, name: str) -> dict:
        """Forgets someone, and takes the name off their cards so it stays forgotten."""
        if self._busy():
            return {"applied": False, "reason": "Not while a job is running."}
        person = next((p for p in library.known() if p.name.casefold() == name.casefold()), None)
        if person is None:
            return {"applied": False, "reason": f"Nobody called {name} is saved."}
        if self.window is not None and not self.window.create_confirmation_dialog(
            f"Forget {person.name}?",
            f"The name comes off their cards in {person.videos} "
            f"video{'s' if person.videos != 1 else ''}, and later scans will not "
            f"suggest it. The cards themselves stay.",
        ):
            return {"applied": False, "reason": None}
        library.forget(person.name, from_scans=True)
        self._rename_on_screen(person.name, None)
        return {
            "applied": True,
            "note": f"Forgot {person.name}.",
            **self.named_people(),
            **self._redraw(),
        }

    def _rename_on_screen(self, old: str, new: str | None) -> None:
        """The scans on screen, renamed as the kept ones just were.

        The kept scans were rewritten on disk; these are the copies the
        window drew from, and a correction or an export made next would
        otherwise save the old name straight back.
        """
        def renamed(result: ScanResult) -> ScanResult:
            people = []
            for person in result.people:
                if person.name and person.name.casefold() == old.casefold():
                    person.group.name = new
                    person = dataclasses.replace(person, name=new)
                people.append(person)
            return dataclasses.replace(result, people=people)

        if self._scan_result is not None:
            chosen = {p.index for p in self._selected}
            self._scan_result = renamed(self._scan_result)
            self._selected = [p for p in self._scan_result.people if p.index in chosen]
        # The tabs not on screen, renamed too: their kept scans were.
        for tab in self._tabs:
            saved = tab.saved
            if tab is self._active_tab or not saved or saved.get("_scan_result") is None:
                continue
            chosen = {p.index for p in saved.get("_selected", [])}
            saved["_scan_result"] = renamed(saved["_scan_result"])
            saved["_selected"] = [p for p in saved["_scan_result"].people if p.index in chosen]
        if self._folder is not None:
            self._folder = dataclasses.replace(
                self._folder, videos=[renamed(result) for result in self._folder.videos]
            )
            self._rebuild_cast()

    def _redraw(self) -> dict:
        """What each view should now draw, for whichever has something."""
        return {
            "video": self._scan_payload(self._scan_result) if self._scan_result is not None else None,
            "folder": self._cast_payload() if self._folder is not None else None,
        }

    # ----------------------------------------------------------- selection

    def select_person(self, index: int, current_filename: str = "") -> dict:
        """Adds or removes one person, and describes the reel that results.

        Clicking is a toggle rather than a replacement, so a second card
        joins the first instead of displacing it: "every scene either lead
        is in" is one reel, and it is a thing people ask for. Clicking the
        only selected card clears the selection.
        """
        # Accepted while a job runs, which it was not before the queue: a
        # job is handed its own people when it is queued and reads nothing
        # afterwards, so choosing somebody else describes the next reel
        # rather than disturbing the one being cut. It is also the only way
        # three scene packs of three people get queued at all.
        if self._scan_result is None:
            return {"accepted": False}

        person = next(
            (p for p in self._scan_result.people if p.index == int(index)), None
        )
        if person is None:
            return {"accepted": False}

        if any(chosen.index == person.index for chosen in self._selected):
            self._selected = [
                chosen for chosen in self._selected if chosen.index != person.index
            ]
        else:
            self._selected = sorted(
                self._selected + [person], key=lambda chosen: chosen.index
            )

        self._preview_token += 1
        self._cuts_view = "video"
        if not self._selected:
            self._set_plan([])
            return {
                "accepted": True,
                "indexes": [],
                "summary": "Choose a person to export.",
            }

        _, segments = plan_export(
            self._selected,
            video_duration=self._scan_result.video_duration,
            sample_interval=self._scan_result.sample_interval,
        )
        # Edits belong to the reel they were made on, so a new selection
        # starts from the plan rather than carrying the last one's
        # dropped rows onto cuts that have nothing to do with them.
        self._set_plan(cuts.cuts_from_plans([(0, segments)]))
        return {
            **self._selection_answer(),
            "filename": self._suggest_filename(self._selected, current_filename),
        }

    def _selection_answer(self) -> dict:
        """The rail for whoever is chosen, from the cut list as it stands.

        What choosing a card answers, and what opening a tab answers for the
        people already chosen there: the list is described as it was left,
        edits and all, rather than planned again.
        """
        assert self._scan_result is not None
        planned = len(cuts.kept(self._cuts))
        reel_seconds = cuts.reel_seconds(self._cuts)
        detections = sum(chosen.detection_count for chosen in self._selected)

        self._start_preview()
        maximum = self._pack_maximum()
        self._find_the_cuts()

        return {
            "accepted": True,
            "token": self._preview_token,
            "indexes": [chosen.index for chosen in self._selected],
            "cuts": planned,
            "reel": _clock(reel_seconds),
            # The longest pack they could make, before a length is typed.
            "maximum": maximum,
            # Screen time is summed over the people chosen, so two of them
            # in one shot count twice -- which is why it can exceed the
            # reel length rather than matching it.
            "onScreen": _clock(detections * self._scan_result.sample_interval),
            "detections": detections,
            "name": self._selection_name(),
            "summary": (
                f"{self._selection_name()} selected - "
                f"{planned} cuts, about {_clock(reel_seconds)} of footage"
                f"{' in its scene pack' if self._pack_seconds is not None else ''}."
            ),
        }

    def _start_preview(self) -> None:
        """Builds the filmstrip for the current selection, off the main thread.

        Not a job in the `_busy` sense: it must not block a scan or an
        export, and cancelling one has no meaning -- it is six seeks. A
        stale result is dropped on arrival instead.
        """
        token = self._preview_token
        chosen = list(self._selected)
        result = self._scan_result
        if result is None or not chosen:
            return

        def build() -> None:
            try:
                frames = preview_frames(result, chosen)
                if token != self._preview_token:
                    return
                self._emit(
                    "onPreview",
                    {
                        "token": token,
                        "frames": [
                            {"at": _clock(timestamp), "image": _data_uri(image)}
                            for timestamp, image in frames
                        ],
                    },
                )
            except Exception:
                # Nothing above this to catch it: an exception escaping a
                # daemon thread prints a traceback the user cannot act on
                # and leaves the strip showing "Reading the reel...".
                # A preview is a convenience, so it simply does not appear.
                self._emit("onPreview", {"token": token, "frames": []})

        threading.Thread(target=build, daemon=True).start()

    def _selection_name(self) -> str:
        """How the chosen people are named in the window's own text.

        With nobody named this stays the compact "People #1 and #2" rather
        than repeating the word for each: numbers are what the cards show,
        and a name is only worth spelling out where there is one.
        """
        if not any(chosen.name for chosen in self._selected):
            numbers = [f"#{chosen.index + 1}" for chosen in self._selected]
            if len(numbers) == 1:
                return f"Person {numbers[0]}"
            if len(numbers) == 2:
                return f"People {numbers[0]} and {numbers[1]}"
            return f"People {', '.join(numbers[:-1])} and {numbers[-1]}"

        labels = [chosen.label for chosen in self._selected]
        if len(labels) == 1:
            return labels[0]
        if len(labels) == 2:
            return f"{labels[0]} and {labels[1]}"
        return f"{', '.join(labels[:-1])} and {labels[-1]}"

    def _hand_typed(self, current: str) -> bool:
        """Whether the name in the box is someone's own rather than ours.

        Judged without the extension, since changing the format changes
        that and nothing else: a suggestion saved as MKV is still ours.
        """
        return _stem(current) not in ("", _stem(DEFAULT_FILENAME), _stem(self._suggested_filename))

    def set_export_format(self, export_format: str, current_filename: str = "") -> dict:
        """Chooses what the reel is saved as, and says what the name becomes.

        The extension in the box follows the choice -- whether the name was
        suggested or typed -- so what the box says is what gets written.
        """
        if export_format not in EXPORT_FORMATS:
            return {"accepted": False}
        self._format = export_format
        if self._suggested_filename:
            self._suggested_filename = with_extension(self._suggested_filename, export_format)
        name = current_filename.strip() or DEFAULT_FILENAME
        return {"accepted": True, "format": export_format, "filename": with_extension(name, export_format)}

    def _suggest_filename(self, people: list[Person], current: str) -> str | None:
        """Names the file after the video and the person, if that is free.

        Returns None when the box holds something this method did not put
        there, so a name typed by hand survives clicking through the whole
        gallery. `current` therefore has to come from the page: the rule is
        about what is in the box, not about what was suggested last.

        The video comes from the scan rather than the path box, which can
        have been edited since -- export always cuts the scanned footage,
        so reading the box named the file after footage it does not hold.
        """
        assert self._scan_result is not None
        stem = self._scan_result.video_path.stem or "reel"
        # A named person names the file: `episode-jamie.mp4` says what is
        # in it in a way `episode-person-2.mp4` never did, and the number
        # it replaces is the one that changes every time the gallery is
        # corrected. With nobody named the old compact form is kept --
        # `person-1+3` rather than `person-1+person-3`.
        if any(chosen.name for chosen in people):
            parts = [
                _filename_part(chosen.name) or f"person-{chosen.index + 1}"
                for chosen in people
            ]
            suggestion = f"{stem}-{'+'.join(parts)}.{self._format}"
        else:
            numbers = "+".join(str(chosen.index + 1) for chosen in people)
            suggestion = f"{stem}-person-{numbers}.{self._format}"

        hand_typed = self._hand_typed(current)
        self._suggested_filename = suggestion
        return None if hand_typed else suggestion

    # --------------------------------------------------------------- edits

    def _settings_for_scan(self) -> ScanSettings:
        """The settings the loaded scan was produced under."""
        if self._scan_settings is not None:
            return self._scan_settings
        interval = (
            self._scan_result.sample_interval
            if self._scan_result is not None
            else ScanSettings().sample_interval
        )
        return self._tuned(interval)

    def edit_people(self, operation: str, tracks=None, name: str = "") -> dict:
        """Merges, splits or discards the chosen cards.

        Grouping gets most of a video right and still splits one actor
        across two cards, or keeps a logo as a person. This is the recourse
        that used to mean re-tuning thresholds and rescanning.
        """
        if self._scan_result is None:
            return {"applied": False, "reason": "Scan a video first."}
        # Only a job on this video stands in the way (#71): the tab beside
        # it can be scanning or exporting while this one is corrected.
        if self._busy_with(self._scan_result.video_path):
            return {
                "applied": False,
                "reason": f"Not while {self._scan_result.video_path.name} is in the queue.",
            }
        if not self._selected:
            return {"applied": False, "reason": "Choose a person first."}

        indexes = [chosen.index for chosen in self._selected]
        before = self._scan_result
        try:
            updated = apply_edit(
                self._scan_result,
                self._settings_for_scan(),
                operation,
                indexes,
                [int(track) for track in (tracks or [])],
                name,
            )
        except EditError as error:
            return {"applied": False, "reason": str(error)}

        # The footage handle is shared with the result being replaced, so
        # the old one is dropped rather than closed -- closing it would
        # take the descriptor out from under the export that follows.
        self._scan_result = updated
        if operation == "rename":
            # A name taken off a card, or changed, is not put back on it
            # by the next scan or tab (#77): that is how an automatic name
            # that was wrong is undone.
            card = next((p for p in before.people if p.index == indexes[0]), None)
            if card is not None and card.name and card.name.casefold() != (name or "").strip().casefold():
                self._decline(before, card, card.name)
            # Membership did not change and the gallery kept its order, so
            # the cards stay selected: being deselected by naming somebody
            # would mean re-picking them to export.
            chosen = set(indexes) | {p.index for p in self._selected}
            self._selected = [p for p in updated.people if p.index in chosen]
        else:
            if operation in ("merge", "split"):
                self._carry_answers(before, updated, indexes)
            self._selected = []
        # Whoever is selected now is made of different cards than a moment
        # ago, so their reel is a different reel: the cut list is rebuilt
        # rather than left describing the one before the correction.
        self._rebuild_cuts()
        self._preview_token += 1
        return {"applied": True, **self._scan_payload(updated), "note": _edit_note(operation, indexes, name)}

    def _carry_answers(self, before: ScanResult, updated: ScanResult, indexes: list[int]) -> None:
        """A "not them", or a name cleared, holds for whatever the card became.

        A merge or a split makes new cards, told apart from the old by when
        they start and how many faces they hold, so every answer about the
        cards involved was forgotten -- and a name cleared on one card came
        back on the merged card by itself (#77). Each new card holding any
        of an old card's faces takes that card's answers.
        """
        saved = library.declined()
        said = tuple(self._declined)
        for person in before.people:
            if person.index not in indexes:
                continue
            identity = self._card_identity(before, person)
            key = self._card_key(before, person)
            names = {name.casefold() for seen, name in said if seen == identity}
            names |= {name for name, cards in saved.items() if key in cards}
            if not names:
                continue
            faces = set(card_faces(person.group))
            for card in updated.people:
                if faces & set(card_faces(card.group)):
                    for name in sorted(names):
                        self._decline(updated, card, name)

    def tracks_of(self, index: int) -> dict:
        """The tracks in one card, as pictures, for choosing a split point."""
        if self._scan_result is None or self._busy_with(self._scan_result.video_path):
            return {"tracks": []}

        person = next(
            (p for p in self._scan_result.people if p.index == int(index)), None
        )
        if person is None:
            return {"tracks": []}

        return {
            "index": person.index,
            "tracks": [
                {
                    "track": track_index,
                    "at": _clock(timestamp),
                    "image": _data_uri(image),
                }
                for track_index, timestamp, image in track_previews(
                    self._scan_result, person
                )
            ],
        }

    # ------------------------------------------------------------ the cuts

    def cut_list(self) -> dict:
        """Every cut the reel is made of, in the order it plays.

        The list is the plan the rail already summarised -- the same cuts
        behind "14 cuts, about 4:31" -- only itemised, so the one that
        opens on the back of someone's head can be found and dropped
        rather than corrected for in the gallery.
        """
        return self._cut_payload()

    def edit_cut(self, index: int, action: str, step: str = "second") -> dict:
        """Drops one cut, puts it back, or moves one of its ends.

        `action` is one of drop, restore, start-, start+, end- and end+;
        `step` is "frame" or "second". The page sends which button was
        pressed and Python works out what that means in seconds, because
        a frame is the video's own frame and the page has no business
        knowing how long one lasts.

        Accepted while an export runs. That job was handed its cuts when it
        was queued, so an edit made now belongs to the next export rather
        than to the one being encoded -- which is what a queue means, and
        the opposite of the old refusal, which existed because the running
        export read this list as it went.
        """
        if not self._cuts:
            return {"accepted": False}
        index = int(index)
        if index < 0 or index >= len(self._cuts):
            return {"accepted": False}

        video = self._cuts[index].video
        result = self._scan_for(video)
        if result is None:
            return {"accepted": False}
        delta = self._frame_of(video) if step == "frame" else cuts.STEP_SECONDS

        if action == "drop":
            self._cuts = cuts.drop(self._cuts, index)
        elif action == "restore":
            self._cuts = cuts.restore(self._cuts, index)
        elif action in ("start-", "start+", "end-", "end+"):
            edge = cuts.START if action.startswith("start") else cuts.END
            self._cuts = cuts.move(
                self._cuts,
                index,
                edge,
                delta if action.endswith("+") else -delta,
                video_duration=result.video_duration,
            )
        else:
            return {"accepted": False}

        return self._cut_payload()

    def restore_cuts(self) -> dict:
        """Back to the plan: nothing dropped, no end moved."""
        self._rebuild_cuts()
        return self._cut_payload()

    def cut_frames(self, indexes=None) -> dict:
        """The first and last frame of each of these cuts.

        Asked for a handful of rows at a time, as they come into view: a
        season reel is hundreds of cuts and two seeks each, which is a
        minute of decoding nobody asked for if it is done up front. The
        ends rather than the middle, because the ends are what the buttons
        beside them move.

        Drawn while a job runs, as the filmstrip is: these pictures come
        from the footage's own open file rather than the shared descriptor
        an export holds (`worker._preview_container`).
        """
        if not self._cuts:
            return {"frames": []}
        wanted = [
            position
            for position in {int(i) for i in (indexes or [])}
            if 0 <= position < len(self._cuts)
        ]
        by_video: dict[int, list[int]] = {}
        for position in sorted(wanted):
            by_video.setdefault(self._cuts[position].video, []).append(position)

        frames = []
        for video, positions in by_video.items():
            result = self._scan_for(video)
            if result is None:
                continue
            asked = []
            for position in positions:
                cut = self._cuts[position]
                # A frame at the very end of a cut is the first frame of
                # what comes next; step back one so the picture is of
                # footage the cut actually contains.
                asked += [cut.start, max(cut.start, cut.end - self._frame_of(video))]
            pictures = frames_at(result, asked, width=CUT_FRAME_WIDTH)
            for position, first, last in zip(positions, pictures[::2], pictures[1::2]):
                frames.append(
                    {
                        "i": position,
                        "start": _data_uri(first) if first is not None else None,
                        "end": _data_uri(last) if last is not None else None,
                    }
                )
        return {"frames": frames}

    def _cut_payload(self) -> dict:
        """The cut list as the page draws it."""
        kept = cuts.kept(self._cuts)
        folder = self._cuts_view == "folder"
        return {
            "accepted": True,
            "cuts": [
                {
                    "i": position,
                    "video": self._video_name(cut.video) if folder else None,
                    "start": format_timestamp(cut.start),
                    "end": format_timestamp(cut.end),
                    "length": f"{cut.seconds:.1f}s",
                    "dropped": cut.dropped,
                    "changed": cut.changed,
                }
                for position, cut in enumerate(self._cuts)
            ],
            "kept": len(kept),
            "dropped": len(self._cuts) - len(kept),
            "planned": len(self._cuts),
            "reel": _clock(cuts.reel_seconds(self._cuts)),
            "edited": any(cut.changed for cut in self._cuts),
            "pack": self._pack_payload(),
            "maximum": self._pack_maximum(),
        }

    def _pack_payload(self) -> dict | None:
        if self._pack_seconds is None:
            return None
        if self._pack_waiting:
            return {"length": _clock(self._pack_seconds), "waiting": True}
        available = self._available_seconds()
        return {
            "length": _clock(self._pack_seconds),
            # What the pieces come out as once cut (scenepack.EDGE_LOSS_SECONDS).
            "about": _clock(scenepack.expected_seconds(self._cuts, self._pack_edge_loss)),
            "pieces": len(cuts.kept(self._cuts)),
            # Short of the length asked for, because there is not that much
            # of them in whole shots: said, so a 40s pack asked to be a
            # minute is not mistaken for a bug.
            "short": (
                _clock(available)
                if available < self._pack_seconds - scenepack.slack(self._pack_seconds)
                else None
            ),
        }

    def _available_seconds(self) -> float:
        """How long a pack of the current selection could come out at most:
        every piece it could use, whole, once cut."""
        return scenepack.available_seconds(self._pack_pieces, self._pack_edge_loss)

    def _pack_maximum(self) -> dict | None:
        """The longest scene pack the current selection could be made into.

        The same figure a pack asked for more than there is reports as all
        there was, said up front instead: nobody should have to ask for too
        much to find out what there is. In folder view it is the total
        across every video they are in, since one pack is cut from all of
        them. None when nothing is selected; `waiting` while the shots it
        rests on are still being found (`_find_the_cuts`).
        """
        if not self._plan:
            return None
        if self._pack_missing:
            # Nothing is working it out once the read has been stopped, so
            # the figure is simply not offered rather than promised.
            return None if self._stopped_looking else {"waiting": True}
        return {"upTo": _clock(self._available_seconds())}

    def _rebuild_cuts(self) -> None:
        """The plan for whatever is selected now, with nothing edited."""
        if self._cuts_view == "folder":
            chosen = self._cast_selected
            self._set_plan(
                cuts.cuts_from_plans(plan_cast_by_video(self._folder, chosen))
                if chosen is not None and self._folder is not None
                else []
            )
            return
        if self._scan_result is None or not self._selected:
            self._set_plan([])
            return
        _, segments = plan_export(
            self._selected,
            video_duration=self._scan_result.video_duration,
            sample_interval=self._scan_result.sample_interval,
        )
        self._set_plan(cuts.cuts_from_plans([(0, segments)]))

    def _set_plan(self, planned: list[cuts.Cut]) -> None:
        """Takes a new plan, and the scene pack chosen from it if one is on."""
        self._plan = planned
        self._cuts = self._packed(planned)

    def _packed(self, planned: list[cuts.Cut]) -> list[cuts.Cut]:
        """The scene pack for this plan, if one is on; else the plan itself.

        The pieces are worked out either way, because the longest pack this
        selection could make is worth saying before a length is typed
        (`_pack_maximum`); only choosing from them waits on a length. A
        video whose shots are not known yet -- scanned before shots were
        recorded -- has them found in the background, and both the pack and
        the figure follow when they are.
        """
        self._pack_pieces, self._pack_edge_loss, self._pack_missing = self._pieces_of(planned)
        self._pack_waiting = self._pack_seconds is not None and bool(self._pack_missing)
        if self._pack_waiting:
            # Said before the job starts, whatever started it -- a pack
            # length, a new selection, an edit in folder view -- so the
            # page always shows the wait and its Cancel, and always
            # hears it before the "onPackReady" that ends it.
            self._emit("onPackWaiting", {"length": _clock(self._pack_seconds)})
            self._look_for_shots(self._pack_missing)
        if self._pack_seconds is None or not planned or self._pack_missing:
            return planned
        return scenepack.choose(self._pack_pieces, self._pack_seconds, self._pack_edge_loss)

    def _pieces_of(
        self, planned: list[cuts.Cut]
    ) -> tuple[list[scenepack.Piece], float, list[int]]:
        """Every piece a pack of this plan could use, and what it would cost.

        Returns the pieces, what cutting changes each one's length by
        (scenepack.edge_loss_at), and the plan's videos whose shots are not
        known yet -- pieces of those are missing from the list entirely.

        Built from the shots of the videos the plan cuts from, and kept to
        the plan's footage, so a folder's pack leaves out what its reel left
        out as repeated (scenepack.find_pieces).
        """
        videos = sorted({cut.video for cut in cuts.kept(planned)})
        shots = {}
        for video in videos:
            result = self._scan_for(video)
            if result is None:
                continue
            shots[video] = self._shots_for(result)
        seen, interval = self._faces_by_video()
        within: dict[int, list[tuple[float, float]]] = {}
        for cut in cuts.kept(planned):
            within.setdefault(cut.video, []).append((cut.start, cut.end))
        pieces = [
            piece
            for video in videos
            if shots.get(video) is not None
            for piece in scenepack.find_pieces(
                scenepack.score_shots(shots[video], seen.get(video, []), interval.get(video, 1.0)),
                video,
                within.get(video, []),
            )
        ]
        edge_loss = scenepack.edge_loss_at(min(interval.values()) if interval else 0.0)
        return pieces, edge_loss, [video for video, found in shots.items() if found is None]

    def _find_the_cuts(self) -> None:
        """Starts the one-off read the longest-pack figure needs, if it does.

        Only for a scan kept from before shots were recorded: a scan made
        since carries them, and this never runs. With a pack length already
        typed, `_packed` has queued it instead.
        """
        if self._pack_seconds is not None or not self._pack_missing:
            return
        if self._stopped_looking:
            return
        self._emit("onPackWaiting", {"length": None})
        self._look_for_shots(self._pack_missing)

    def _look_for_shots(self, videos: list[int]) -> None:
        """Queues the read that finds where the camera cuts in these videos.

        A job rather than a loose thread because the footage takes one
        reader at a time (app/video/source.py), so it waits its turn behind
        an export like everything else, and it has the usual progress bar
        and the usual Cancel.

        Keyed by the videos it would read, so clicking through four cards
        of the same set queues one read rather than four.
        """
        # The scans themselves, not their positions: by the time the job
        # runs another tab can be on screen, and position 0 is its video.
        results = [result for result in map(self._scan_for, videos) if result is not None]
        if not results:
            return
        self._start(
            self._shots_worker,
            results,
            kind="shots",
            title="Find the camera cuts",
            detail=", ".join(result.video_path.name for result in results),
            status="Finding where the camera cuts…",
            needs=tuple(results),
            key=(
                "shots",
                tuple((str(result.video_path), result.sample_interval) for result in results),
            ),
        )

    def _shots_for(self, result: ScanResult) -> list | None:
        found = known_shots(result)
        if found is None:
            found = self._shots_found.get((str(result.video_path), result.sample_interval))
        return found

    def _shots_worker(self, videos: list[ScanResult]) -> None:
        """Finds the shots a pack needs, then shows the pack.

        Also what the longest-pack figure needs, when no length has been
        typed: there is one pack and one figure, and both rest on the same
        shots, so there is one read for both.
        """
        self._stopped_looking = False
        try:
            for position, result in enumerate(videos):
                self._emit(
                    "onStatus",
                    {
                        "text": f"Finding where the camera cuts in {result.video_path.name}"
                        + (f" ({position + 1} of {len(videos)})" if len(videos) > 1 else "")
                        + "…"
                    },
                )

                def report(fraction: float, timestamp: float, _position=position) -> None:
                    self._emit(
                        "onScanProgress",
                        {"fraction": (_position + fraction) / len(videos), "timestamp": timestamp},
                    )

                self._shots_found[(str(result.video_path), result.sample_interval)] = find_shots(
                    result, on_progress=report, cancel=self._cancel
                )
        except Cancelled:
            # No pack, rather than a pack of the videos that were done.
            if self._pack_missing:
                self._pack_seconds = None
                self._stopped_looking = True
                self._cuts = self._packed(self._plan)
            self._emit("onPackReady", {**self._cut_payload(), "cancelled": True})
            return
        except Exception as error:
            if self._pack_missing:
                self._pack_seconds = None
                self._stopped_looking = True
                self._cuts = self._packed(self._plan)
            self._emit("onPackReady", self._cut_payload())
            self._emit("onFailed", {"title": "Could not find the camera cuts", "detail": str(error)})
            return
        # Only a list still waiting is packed again. Another tab can be on
        # screen by now, and one that was not waiting has a pack, or edits,
        # that a fresh choice would throw away; the tab this read was for
        # is packed when it is opened again (`_unstash`).
        if self._pack_missing:
            self._cuts = self._packed(self._plan)
        self._emit("onPackReady", self._cut_payload())

    def _faces_by_video(self) -> tuple[dict, dict]:
        """The selection's faces and sampling interval, by cut video number."""
        if self._cuts_view == "folder":
            chosen = self._cast_selected
            if chosen is None or self._folder is None:
                return {}, {}
            cards: dict[int, list] = {}
            for video, card in chosen.appearances:
                cards.setdefault(video, []).append(card)
            return (
                {video: scenepack.faces_seen(group) for video, group in cards.items()},
                {video: self._folder.videos[video].sample_interval for video in cards},
            )
        if self._scan_result is None:
            return {}, {}
        return (
            {0: scenepack.faces_seen(self._selected)},
            {0: self._scan_result.sample_interval},
        )

    def set_scene_pack(self, length: str) -> dict:
        """Turns the scene pack on at a length, or off with an empty one.

        The pack is chosen afresh from the plan's shots each time, so a
        second length is not a choice from the first one's leftovers, and
        edits made to the list are given up as "Back to the plan" gives
        them up. While shots are still being found the answer says it is
        waiting, and "onPackReady" brings the pack when it is ready.

        Changed while a job runs: the length describes the next export, and
        the export being cut was handed its own pieces when it was queued.
        """
        try:
            seconds = scenepack.parse_length(length or "")
        except ValueError:
            return {
                "accepted": False,
                "reason": "A scene pack length is seconds or minutes, like 90 or 1:30.",
            }
        if seconds is not None and seconds < scenepack.MIN_PACK_SECONDS:
            # A bare "2" is two seconds; whoever typed it meant minutes.
            return {
                "accepted": False,
                "reason": f"A scene pack is at least {_clock(scenepack.MIN_PACK_SECONDS)}. "
                "For two minutes, type 2:00 or 2m.",
            }
        self._pack_seconds = seconds
        # A length asks for the shots outright, so a read stopped earlier is
        # no reason not to look again.
        self._stopped_looking = False
        self._cuts = self._packed(self._plan)
        return self._cut_payload()

    def step_scene_pack(self, length: str, direction: int) -> dict:
        """The length the window's up and down buttons move the box to.

        Works out the number and nothing else. The pack is built by
        `set_scene_pack` once the pressing has stopped: a held-down arrow
        key is a dozen presses, and a length can cost a background read on
        a scan kept from before the shots were recorded.

        The step, the 0:05 floor and the ceiling -- the longest pack this
        selection can make (`_pack_maximum`) -- are all worked out here, so
        the page keeps no arithmetic of its own. `length` is what the box
        holds now rather than the length last built, since the presses in
        between are not built.
        """
        try:
            seconds = scenepack.parse_length(length or "")
        except ValueError:
            # Not a length at all. A press for "longer" is answered with a
            # length rather than a complaint: it replaces what was typed,
            # as it would an empty box.
            seconds = None
        maximum = self._pack_maximum()
        stepped = scenepack.stepped_length(
            seconds,
            direction,
            self._available_seconds() if maximum and "upTo" in maximum else None,
        )
        # A ceiling a second or so under the next place on the grid is
        # already what the box says: the figure beside the box is to the
        # second, so reaching it and pressing again reads as nothing
        # happening, and nothing should be built either.
        if stepped is None or _clock(stepped) == length:
            # At a stop, or down from an empty box: the box keeps what it has.
            return {"accepted": True, "changed": False, "length": length}
        return {"accepted": True, "changed": True, "length": _clock(stepped)}

    def _cut_segments(self) -> list:
        """One video's cut list as segments to encode.

        What the window last showed: untouched this is the plan itself,
        edited it is the plan minus the dropped rows and with the ends
        where they were left. Read before an export starts rather than
        inside the worker, so an edit made while it runs cannot change
        what that run is cutting halfway through.
        """
        return [
            interval
            for _, segments in cuts.plans_from_cuts(self._cuts)
            for interval in segments
        ]

    def _scan_for(self, video: int) -> ScanResult | None:
        """The scan a cut's video position refers to."""
        if self._cuts_view == "folder":
            if self._folder is None or not 0 <= video < len(self._folder.videos):
                return None
            return self._folder.videos[video]
        return self._scan_result

    def _video_name(self, video: int) -> str:
        result = self._scan_for(video)
        return result.video_path.name if result is not None else ""

    def _frame_of(self, video: int) -> float:
        """How long one frame of this video lasts.

        Asked of the footage once and kept: a frame is the smallest useful
        nudge, and what it is worth in seconds is a property of the video,
        not a number this window gets to choose. Footage that cannot be
        probed falls back to a step small enough to be a nudge on any
        ordinary rate.
        """
        if video not in self._frame_seconds:
            result = self._scan_for(video)
            seconds = FALLBACK_FRAME_SECONDS
            if result is not None:
                try:
                    profile = probe_clip(result.source or result.video_path, include_audio=False)
                    seconds = 1.0 / float(profile.frame_rate)
                except (CutterError, ZeroDivisionError):
                    pass
            self._frame_seconds[video] = seconds
        return self._frame_seconds[video]

    # -------------------------------------------------------------- export

    def start_export(
        self, folder: str, filename: str, encoder: str, quality: str, export_format: str | None = None
    ) -> dict:
        """Queues a reel or a scene pack of whoever is chosen.

        Everything the job will need is worked out here, while the window
        still shows what was asked for: the scan, the people, the cuts, the
        encoder and the file. By the time it runs the gallery can be
        showing somebody else -- that is the whole point of a queue -- so a
        job that read any of this when it started would cut the wrong reel.
        """
        if self._scan_result is None or not self._selected:
            return {"started": False, "reason": "Choose a person first."}
        if not self._ensure_source_available():
            return {"started": False, "reason": None}

        if self._pack_waiting:
            return {"started": False, "reason": "Still finding where the camera cuts."}
        segments = self._cut_segments()
        if not segments:
            return {"started": False, "reason": "Every cut has been dropped."}

        settings = ExportSettings(
            video_encoder=encoder,
            quality=quality_for(encoder, quality),
        )
        if export_format in EXPORT_FORMATS:
            self._format = export_format
        output = output_path(folder, filename, self._format)
        taken = self._writes_to(output)
        if taken is not None:
            return taken

        result = self._scan_result
        pack = self._pack_seconds is not None
        self._start(
            self._export_worker,
            result,
            list(self._selected),
            output,
            settings,
            segments,
            pack,
            self._shots_for(result) if pack else None,
            **self._about_export(output, pack, needs=(result,), source=result.video_path.name),
        )
        return {"started": True, **self._queue_payload()}

    def _about_export(self, output: Path, pack: bool, needs, source: str = "") -> dict:
        """How the queue draws an export, and what it has to keep open for it.

        `source` names the video it cuts, where there is one: with a tab per
        video, three reels queued can be of three different videos.
        """
        return {
            "kind": "export",
            "title": "Export scene pack" if pack else "Export reel",
            "detail": f"{output.name}, from {source}" if source else output.name,
            "status": f"Exporting {output.name}…",
            "needs": needs,
            # Also what `_writes_to` asks about: one file, one job.
            "key": ("export", str(output)),
        }

    def _writes_to(self, output: Path) -> dict | None:
        """The refusal for an export something queued already writes.

        Two exports to one name is the second quietly overwriting the first
        -- an encode that ran for half an hour, gone without a word. The
        suggested name follows whoever is chosen, so this catches the name
        that was typed by hand and then left alone.
        """
        if self._queue.keyed(("export", str(output))) is None:
            return None
        return {
            "started": False,
            "reason": (
                f"A job already queued writes {output.name}. "
                "Change the file name first."
            ),
            **self._queue_payload(),
        }

    def _ensure_source_available(self) -> bool:
        """Makes sure the scanned footage can still be read, asking if not.

        Checked before the encode starts rather than caught when it fails,
        so a video that has gone missing costs a dialog rather than a
        progress bar that runs partway and then stops.

        On macOS and Linux this almost never fires: the scan holds a
        descriptor, which survives the file being renamed or moved. It is
        the path people lose -- a file moved while the app was closed, or
        a Windows scan, which holds no descriptor on purpose.
        """
        assert self._scan_result is not None
        source = self._scan_result.source
        if source is None or source.is_available():
            return True

        wants_to_locate = self.window.create_confirmation_dialog(
            "Video moved",
            f"FluxCutter cannot find {source.path.name} where it was scanned.\n\n"
            "Locate it to export without scanning again?",
        )
        if not wants_to_locate:
            return False

        chosen = self.window.create_file_dialog(
            webview.FileDialog.OPEN,
            allow_multiple=False,
            file_types=(f"Video files ({PICKER_PATTERN})", "All files (*.*)"),
        )
        if not chosen:
            return False

        try:
            source.relocate(chosen[0])
        except SourceMismatch as error:
            self._emit("onFailed", {"title": "Not the same video", "detail": str(error)})
            return False
        except VideoLoadError as error:
            self._emit("onFailed", {"title": "Cannot use that file", "detail": str(error)})
            return False

        self._emit("onRelocated", {"path": str(source.path)})
        return True

    def _export_worker(
        self,
        result: ScanResult,
        people: list[Person],
        output_path: Path,
        settings: ExportSettings,
        segments,
        pack: bool,
        shots,
    ) -> None:
        """Cuts one queued export, from what it was handed and nothing else.

        The scan, the people, the cuts and the shots all came with the job
        rather than being read off the window now: between this being
        queued and being run, the gallery can be showing another person, or
        another video.
        """

        def report(fraction: float, done: int, total: int) -> None:
            self._emit(
                "onExportProgress", {"fraction": fraction, "done": done, "total": total}
            )

        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            if pack:
                # A pack's pieces end on the exact frames the show cuts on.
                self._emit("onStatus", {"text": "Finding the exact frame of each cut…"})
                segments = snap_to_cuts(result, shots, segments, self._cancel)
                self._emit("onStatus", {"text": "Exporting…"})
            export(
                result,
                people,
                output_path,
                settings=settings,
                on_progress=report,
                cancel=self._cancel,
                segments=segments,
                # A pack's edges are on the show's cuts, or inside a shot
                # where no cut is clear: nothing of a neighbouring shot to
                # trim. On animation the trimmer took effects near an edge
                # -- a red flash, speed lines -- for cuts and dropped 2.4s
                # of a 2:00 pack's footage (Instructions.md 58).
                trim_slivers=not pack,
            )
        except Cancelled:
            self._emit("onExportCancelled", {"path": str(output_path)})
            return
        except Exception as error:
            self._emit("onFailed", {"title": "Export failed", "detail": str(error)})
            return

        self._emit("onExported", {"path": str(output_path), "pack": pack})

    # -------------------------------------------------------------- folder

    def start_folder_scan(self, folder: str, mode: str, interval: float) -> dict:
        """Queues a scan of every video in a folder, reusing any already scanned."""
        path = Path(folder.strip()) if folder else None
        if path is None or not path.is_dir():
            return {"started": False, "reason": "Choose a folder of videos first."}

        if mode in MODES:
            self._mode = mode
        settings = self._tuned(float(interval))
        key = ("folder-scan", str(path), settings)
        refused = self._queued_already(key, "That folder's scan")
        if refused is not None:
            return refused
        self._start(
            self._folder_worker,
            path,
            settings,
            kind="scan",
            title="Scan folder",
            detail=path.name,
            status=f"Scanning {path.name}…",
            key=key,
        )
        return {"started": True, **self._queue_payload()}

    def _folder_worker(self, folder: Path, settings: ScanSettings) -> None:
        """Scans every video in a folder, and draws one cast across them."""

        def video(index: int, total: int, path: Path) -> None:
            self._status(f"Scanning {path.name} ({index + 1} of {total})…")

        def report(fraction: float, timestamp: float) -> None:
            self._emit("onScanProgress", {"fraction": fraction, "timestamp": timestamp})

        def downloading(description: str, fraction: float, done: int, total: int) -> None:
            self._emit(
                "onDownload",
                {"description": description, "fraction": fraction, "done": done, "total": total},
            )

        try:
            scanned = scan_folder(
                [folder],
                settings,
                on_video=video,
                on_progress=report,
                cancel=self._cancel,
                on_download=downloading,
                on_status=self._status,
            )
        except Cancelled:
            self._emit("onScanCancelled")
            return
        except Exception as error:
            self._emit("onFailed", {"title": "Scan failed", "detail": str(error)})
            return

        replaced = self._folder
        self._folder = scanned
        # Let go of the set this replaces only once no queued export is
        # still going to cut it (`_release`).
        self._release(replaced)
        # Answers given the last time these videos were open still hold.
        self._answers = load_answers(scanned)
        self._cast_chosen = []
        # A video's position means a different video than it did a moment
        # ago, and how long one of its frames lasts is kept by position.
        self._frame_seconds = {}
        self._rebuild_cast()
        # A season is usually all one format; where it is mixed, the reel
        # takes the one most of it is in.
        formats = [export_format_for(result.video_path) for result in scanned.videos]
        self._format = max(set(formats), key=formats.count) if formats else DEFAULT_EXPORT_FORMAT
        self._emit(
            "onFolderScanned",
            {
                **self._cast_payload(),
                **self._set_payload(),
                "folderName": folder.name,
                "format": self._format,
            },
        )

    def _rebuild_cast(self) -> None:
        assert self._folder is not None
        self._cast, self._questions = cast_of(self._folder, self._answers)
        # Keep the same people chosen by what they are made of, since their
        # positions in the cast move as answers change it. Two chosen people
        # who have just been joined are one choice now.
        chosen = []
        for before in self._cast_chosen:
            wanted = {(v, c.index) for v, c in before.appearances}
            now = next(
                (p for p in self._cast if wanted & {(v, c.index) for v, c in p.appearances}),
                None,
            )
            if now is not None and all(now.index != p.index for p in chosen):
                chosen.append(now)
        self._cast_chosen = sorted(chosen, key=lambda p: p.index)
        if self._cuts_view == "folder":
            self._rebuild_cuts()

    @property
    def _cast_selected(self) -> CastPerson | None:
        """The chosen people as one, for a reel of every scene any is in."""
        return together(self._cast_chosen) if self._cast_chosen else None

    def _cast_payload(self) -> dict:
        assert self._folder is not None
        videos = self._folder.videos
        interval = self._folder.settings.sample_interval

        def card(video: int, person: Person) -> dict:
            return {
                "video": videos[video].video_path.name,
                "thumbnail": _face_uri(person.thumbnail),
                "label": person.label,
            }

        suggested = self._cast_suggestions()
        people = []
        for member in self._cast:
            # The face on the card is the one seen most; the strip beneath
            # it is one face per video, so a card that has mixed two people
            # up shows it at a glance.
            best_video, best = max(member.appearances, key=lambda a: a[1].detection_count)
            seen = {}
            for video, person in member.appearances:
                if video not in seen or person.detection_count > seen[video].detection_count:
                    seen[video] = person
            people.append(
                {
                    "index": member.index,
                    "name": member.name,
                    "label": member.label,
                    "suggestion": suggested.get(member.index),
                    "thumbnail": _face_uri(best.thumbnail),
                    "faces": [card(v, seen[v]) for v in sorted(seen)],
                    "videos": len(seen),
                    "onScreen": _clock(member.detection_count * interval),
                    "detections": member.detection_count,
                }
            )

        return {
            "people": people,
            "questions": [
                {
                    "id": position,
                    "first": card(q.first.video, self._person_at(q.first)),
                    "second": card(q.second.video, self._person_at(q.second)),
                }
                for position, q in enumerate(self._questions)
            ],
            "videoCount": len(videos),
            "videos": [result.video_path.name for result in videos],
            "skipped": [
                {"video": path.name, "reason": reason} for path, reason in self._folder.skipped
            ],
            "damaged": [
                note
                for result in videos
                if (note := describe_damage(result.video_path.name, result.damaged))
            ],
            "selected": [p.index for p in self._cast_chosen],
        }

    def _person_at(self, ref) -> Person:
        result = self._folder.videos[ref.video]
        return next(p for p in result.people if p.index == ref.person)

    def answer_question(self, question: int, same: bool) -> dict:
        """Records yes or no to "same person?", and redraws the cast."""
        if self._busy() or self._folder is None:
            return {"applied": False, "reason": "Not while a job is running."}
        try:
            asked = self._questions[int(question)]
        except (IndexError, ValueError, TypeError):
            return {"applied": False, "reason": "That question has already been answered."}

        self._answers.record(asked.first, asked.second, same=bool(same))
        remember_answer(self._folder, asked.first, asked.second, bool(same))
        self._rebuild_cast()
        return {
            "applied": True,
            **self._cast_payload(),
            "note": "Joined them into one person." if same else "Kept them apart.",
        }

    def select_cast_person(self, index: int, current_filename: str = "") -> dict:
        """Adds or removes one person, and describes the reel that results.

        A toggle, as in one video: a second person joins the first, and the
        reel is every scene either of them is in, across the folder.

        Accepted while a job runs, for the reason `select_person` gives.
        """
        if self._folder is None:
            return {"accepted": False}
        clicked = next((p for p in self._cast if p.index == int(index)), None)
        if clicked is None:
            return {"accepted": False}

        self._preview_token += 1
        self._cuts_view = "folder"
        if any(p.index == clicked.index for p in self._cast_chosen):
            self._cast_chosen = [p for p in self._cast_chosen if p.index != clicked.index]
        else:
            self._cast_chosen = sorted(self._cast_chosen + [clicked], key=lambda p: p.index)
        if not self._cast_chosen:
            self._set_plan([])
            return {"accepted": True, "indexes": [], "summary": "Choose a person to export."}
        return {"accepted": True, **self._chosen_payload(current_filename)}

    def _chosen_payload(self, current_filename: str | None = "") -> dict:
        """What the rail says about the people chosen in the set.

        Asked for again when the set changes under them -- a video added to
        it makes their reel longer -- so the rail describes the reel the
        export would cut rather than the one before the video arrived.

        `current_filename` is what the name box holds, for suggesting a
        name that does not tread on one typed by hand. None where nobody
        clicked anything and the box was not read: the name is left alone.
        """
        assert self._folder is not None and self._cast_chosen
        self._preview_token += 1
        chosen = self._cast_selected
        plans = plan_cast_by_video(self._folder, chosen)
        self._set_plan(cuts.cuts_from_plans(plans))
        planned = len(cuts.kept(self._cuts))
        reel = cuts.reel_seconds(self._cuts)
        repeated = repeated_seconds(self._folder, chosen)
        self._start_cast_preview()
        maximum = self._pack_maximum()
        self._find_the_cuts()

        return {
            "indexes": [p.index for p in self._cast_chosen],
            "token": self._preview_token,
            "name": chosen.label,
            "cuts": planned,
            "reel": _clock(reel),
            # Across every video they are in: one pack is cut from all of them.
            "maximum": maximum,
            "onScreen": _clock(chosen.detection_count * self._folder.settings.sample_interval),
            "detections": chosen.detection_count,
            "videos": len(plans),
            "filename": (
                None
                if current_filename is None
                else self._suggest_cast_filename(self._cast_chosen, current_filename)
            ),
            "repeated": _clock(repeated) if repeated >= 0.5 else None,
            "summary": (
                f"{chosen.label} selected - {planned} cuts from {len(plans)} "
                f"video{'s' if len(plans) != 1 else ''}, about {_clock(reel)} of footage."
            ),
        }

    def _suggest_cast_filename(self, people: list[CastPerson], current: str) -> str | None:
        """`<folder>-<name>.mp4`, unless the box holds something typed by hand."""
        assert self._folder is not None
        stem = (
            self._folder.videos[0].video_path.parent.name if self._folder.videos else "reel"
        ) or "reel"
        part = "+".join(
            _filename_part(person.name) or f"person-{person.index + 1}" for person in people
        )
        suggestion = f"{stem}-{part}.{self._format}"
        hand_typed = self._hand_typed(current)
        self._suggested_filename = suggestion
        return None if hand_typed else suggestion

    def _start_cast_preview(self) -> None:
        token = self._preview_token
        folder, person = self._folder, self._cast_selected
        if folder is None or person is None:
            return

        def build() -> None:
            try:
                frames = cast_preview_frames(folder, person)
                if token != self._preview_token:
                    return
                # "V2 6:43" rather than the file name, which covered the frame
                # it labelled; the name is kept for the tooltip.
                number = {
                    result.video_path.name: position + 1
                    for position, result in enumerate(folder.videos)
                }
                self._emit(
                    "onPreview",
                    {
                        "token": token,
                        "frames": [
                            {
                                "at": f"V{number.get(name, '?')} {_clock(timestamp)}",
                                "video": name,
                                "image": _data_uri(image),
                            }
                            for name, timestamp, image in frames
                        ],
                    },
                )
            except Exception:
                self._emit("onPreview", {"token": token, "frames": []})

        threading.Thread(target=build, daemon=True).start()

    def name_cast_person(self, name: str = "") -> dict:
        """Names the chosen person in every video they are in."""
        if self._busy() or self._folder is None:
            return {"applied": False, "reason": "Not while a job is running."}
        if len(self._cast_chosen) != 1:
            return {"applied": False, "reason": "Choose one person to name."}
        try:
            self._folder = name_cast_person(self._folder, self._cast_chosen[0], name)
        except EditError as error:
            return {"applied": False, "reason": str(error)}

        self._rebuild_cast()
        videos = len(self._cast_selected.videos) if self._cast_selected else 0
        note = (
            f"Named them {name.strip()} in {videos} video{'s' if videos != 1 else ''}."
            if name.strip()
            else "Cleared their name."
        )
        return {"applied": True, **self._cast_payload(), "note": note}

    def cards_of_cast(self, index: int) -> dict:
        """One face per card a person is made of, for choosing what to split off."""
        if self._busy() or self._folder is None:
            return {"cards": []}
        person = next((p for p in self._cast if p.index == int(index)), None)
        if person is None or len(person.appearances) < 2:
            return {"cards": []}
        return {
            "index": person.index,
            "cards": [
                {
                    "card": f"{video}:{card.index}",
                    "video": self._folder.videos[video].video_path.name,
                    "image": _face_uri(card.thumbnail),
                    "onScreen": _clock(card.detection_count * self._folder.settings.sample_interval),
                }
                for video, card in person.appearances
            ],
        }

    def edit_cast(self, operation: str, cards=None) -> dict:
        """Merges, splits or discards people across the whole folder.

        Merge and split are recorded as answers, and kept, so they hold the
        next time the folder is opened. Discard removes the cards from each
        video's kept scan, as it does in one video.
        """
        if self._busy() or self._folder is None:
            return {"applied": False, "reason": "Not while a job is running."}
        if not self._cast_chosen:
            return {"applied": False, "reason": "Choose a person first."}

        chosen = list(self._cast_chosen)
        try:
            if operation == "merge":
                join_people(self._folder, self._answers, chosen)
                note = f"Joined {len(chosen)} people into one."
            elif operation == "split":
                if len(chosen) != 1:
                    return {"applied": False, "reason": "Choose one person to split."}
                refs = []
                for token in cards or []:
                    video, _, card = str(token).partition(":")
                    refs.append(CardRef(int(video), int(card)))
                self._folder = detach_cards(self._folder, self._answers, chosen[0], refs)
                note = f"Split {len(refs)} of their faces off as someone else."
            elif operation == "discard":
                self._folder, refused = discard_people(self._folder, chosen)
                # Discarding renumbers each gallery it touched, so answers
                # held by position are read again from what was kept.
                self._answers = load_answers(self._folder)
                self._cast_chosen = []
                note = "Removed them from every video." + (
                    f" Kept in {', '.join(refused)}: removing them would leave nobody."
                    if refused else ""
                )
            else:
                return {"applied": False, "reason": f"Unknown edit: {operation}"}
        except (EditError, ValueError) as error:
            return {"applied": False, "reason": str(error)}

        self._rebuild_cast()
        self._preview_token += 1
        if operation == "merge" and len(self._cast_chosen) != 1:
            # Never report a join the cast does not show.
            return {
                "applied": False,
                "reason": "They could not be joined: something said about them earlier keeps them apart.",
                **self._cast_payload(),
            }
        return {"applied": True, **self._cast_payload(), "note": note}

    def save_report(self, folder: str) -> dict:
        """Writes the folder's season report beside the reels, and opens it.

        Built from the cast as it stands -- names, merges and answers
        included -- so it says what the window shows.
        """
        if self._busy() or self._folder is None:
            return {"saved": False, "reason": "Scan a folder first."}
        from app.report import season_report, write_csv, write_html

        title = (
            self._folder.videos[0].video_path.parent.name if self._folder.videos else "season"
        ) or "season"
        report = season_report(self._folder, self._answers, title=title)
        directory = Path(folder.strip() or DEFAULT_OUTPUT_DIR).expanduser()
        stem = _filename_part(title) or "season"
        try:
            csv_path = write_csv(report, directory / f"{stem}-report.csv")
            html_path = write_html(report, directory / f"{stem}-report.html")
        except OSError as error:
            return {"saved": False, "reason": f"The report could not be written: {error}"}
        try:
            import webbrowser

            webbrowser.open(html_path.resolve().as_uri())
        except Exception:
            pass
        return {
            "saved": True,
            "html": str(html_path),
            "csv": str(csv_path),
            "people": len(report.rows),
            "videos": len(report.videos),
        }

    def start_folder_export(
        self, folder: str, filename: str, encoder: str, quality: str, export_format: str | None = None
    ) -> dict:
        if self._folder is None or self._cast_selected is None:
            return {"started": False, "reason": "Choose a person first."}

        if self._pack_waiting:
            return {"started": False, "reason": "Still finding where the camera cuts."}
        plans = cuts.plans_from_cuts(self._cuts)
        if not plans:
            return {"started": False, "reason": "Every cut has been dropped."}

        settings = ExportSettings(
            video_encoder=encoder,
            quality=quality_for(encoder, quality),
        )
        if export_format in EXPORT_FORMATS:
            self._format = export_format
        output = output_path(folder, filename, self._format)
        taken = self._writes_to(output)
        if taken is not None:
            return taken

        # As in one video: the set, the person and the cuts travel with the
        # job, because the cast can have been edited or rescanned by the
        # time it runs.
        scanned, person = self._folder, self._cast_selected
        pack = self._pack_seconds is not None
        self._start(
            self._folder_export_worker,
            scanned,
            person,
            output,
            settings,
            plans,
            pack,
            [self._shots_for(result) for result in scanned.videos] if pack else None,
            **self._about_export(output, pack, needs=(scanned,)),
        )
        return {"started": True, **self._queue_payload()}

    def _folder_export_worker(
        self,
        scanned: FolderScan,
        person: CastPerson,
        output: Path,
        settings: ExportSettings,
        plans,
        pack: bool,
        shots,
    ) -> None:
        def report(fraction: float, done: int, total: int) -> None:
            self._emit("onExportProgress", {"fraction": fraction, "done": done, "total": total})

        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            if pack:
                self._emit("onStatus", {"text": "Finding the exact frame of each cut…"})
                plans = [
                    (
                        video,
                        snap_to_cuts(
                            scanned.videos[video],
                            shots[video],
                            segments,
                            self._cancel,
                        ),
                    )
                    for video, segments in plans
                ]
                self._emit("onStatus", {"text": "Exporting…"})
            _, left_out = export_cast(
                scanned,
                person,
                output,
                settings=settings,
                on_progress=report,
                cancel=self._cancel,
                plans=plans,
                trim_slivers=not pack,
            )
        except Cancelled:
            self._emit("onExportCancelled", {"path": str(output)})
            return
        except Exception as error:
            self._emit("onFailed", {"title": "Export failed", "detail": str(error)})
            return

        self._emit(
            "onExported",
            {
                "path": str(output),
                "pack": pack,
                "leftOut": [{"video": path.name, "reason": reason} for path, reason in left_out],
            },
        )

    # ------------------------------------------- videos picked one by one

    def move_folder_video(self, path: str, direction: int) -> dict:
        """Moves one video of the folder up or down the set, and so the reel.

        The set's order is the order a reel or a scene pack joins its
        videos in (`folder.reordered`). A folder comes in name order, and
        this is how episode 7 is made to play before episode 3 (#54, moved
        here from the videos view in #73).

        Nothing is scanned again: the cast is put in the new order there and
        then, so the rail describes the reel the export would now cut. The
        cut list goes back to the plan, since a cut's number is its place in
        the finished file and every one of them has just moved.

        Refused while a job runs, like every other change to the set: the
        export in the queue was handed its own cuts.
        """
        if self._busy():
            return {"moved": False, "reason": "Not while a job is running."}
        if self._folder is None:
            return {"moved": False, "reason": "Scan a folder first."}
        order = [result.video_path for result in self._folder.videos]
        wanted = same_file(Path(str(path)))
        at = next((i for i, p in enumerate(order) if same_file(p) == wanted), None)
        if at is None:
            return {"moved": False, "reason": "That video is not in this set."}
        to = at + (1 if int(direction) > 0 else -1)
        if not 0 <= to < len(order):
            # Already first or last. No complaint: the button that would do
            # it is drawn disabled, and a keyboard can still reach it.
            return {"moved": False, "reason": None, **self._set_payload()}
        order[at], order[to] = order[to], order[at]

        self._folder, places = reordered(self._folder, order)
        # Everything held by a video's position moves with it: the answers
        # about its cards, whoever is chosen, and how long its frame lasts.
        self._answers = renumbered_answers(self._answers, places)
        self._cast_chosen = renumbered_people(self._cast_chosen, places)
        self._frame_seconds = {
            places.get(video, video): seconds
            for video, seconds in self._frame_seconds.items()
        }
        self._rebuild_cast()
        return {
            "moved": True,
            **self._set_payload(),
            **self._cast_payload(),
            # Their reel is joined in another order now, so the rail is
            # given the new one. The name in the box is left alone.
            "chosen": self._chosen_payload(None) if self._cast_chosen else None,
            "note": f"{order[to].name} is now video {to + 1} of {len(order)}.",
        }

    def _set_payload(self) -> dict:
        """The folder's videos, in the order a reel joins them, for the list
        under the toolbar."""
        videos = self._folder.videos if self._folder is not None else []
        return {
            "inSet": [
                {
                    "path": str(result.video_path),
                    "name": result.video_path.name,
                    "folder": result.video_path.parent.name,
                }
                for result in videos
            ]
        }

    # --------------------------------------------------------------- other

    def cancel(self, job: int | None = None) -> dict:
        """Stops the running job: a scan at the next frame, an export after
        this cut. The one behind it starts.

        With a job's id this cancels that job, whichever it is; a waiting
        one is taken out of the queue instead, since it has nothing to
        stop. Without one it means the job that is running, which is what
        the Cancel button beside the progress bar means.
        """
        stopped = self._queue.cancel(None if job is None else int(job))
        if stopped is None:
            return {"cancelling": False, **self._queue_payload()}
        if not stopped.running:
            self._dropped(stopped)
        return {"cancelling": True, **self._queue_payload()}

    def remove_job(self, job: int) -> dict:
        """Takes a waiting job out of the queue, so it never runs."""
        wanted = int(job)
        dropped = self._queue.remove(wanted)
        if dropped is not None:
            self._dropped(dropped)
            return {"removed": True, **self._queue_payload()}
        return {
            "removed": False,
            # The one job that cannot be taken out is the one already
            # running, which is cancelled instead. A job that is not there
            # at all finished between the row being drawn and the x being
            # pressed, and that wants no words: the list redrawn without it
            # says everything.
            "reason": (
                "That job is already running. Cancel it instead."
                if self._queue.find(wanted) is not None
                else None
            ),
            **self._queue_payload(),
        }

    def move_job(self, job: int, direction: int) -> dict:
        """Moves a waiting job one place up or down the queue."""
        moved = self._queue.move(int(job), jobs.UP if int(direction) < 0 else jobs.DOWN)
        return {"moved": moved, **self._queue_payload()}

    def _dropped(self, job: jobs.Job) -> None:
        """A job that left the queue without running: let go of its footage."""
        for owned in job.needs:
            self._release(owned)
        # A scan taken out of the queue is a tab that will not be filled.
        tab = next((tab for tab in self._tabs if tab.job == job.id), None)
        if tab is not None:
            self._scan_ended(tab)

    def shutdown(self) -> dict:
        # Whatever is running, and anything a worker between checkpoints is
        # still watching: the window is going away.
        self._cancel.set()
        for job in self._queue.stop():
            self._dropped(job)
        if self._scan_result is not None:
            self._scan_result.close()
        for tab in self._tabs:
            if tab is not self._active_tab and self._result_of(tab) is not None:
                self._result_of(tab).close()
        if self._folder is not None:
            self._folder.close()
        return {"ok": True}


def launch(video_path: Path | None = None) -> None:
    """Opens the FluxCutter window."""
    # From a checkout on macOS, start again from a bundle named FluxCutter,
    # or the Dock labels the icon "Python" whatever the process calls
    # itself (app/ui/macos.py). Returns straight away everywhere else.
    relaunch_from_bundle(
        ["-m", "app", "ui", *([str(video_path)] if video_path else [])],
        APP_ICON.with_suffix(".icns"),
    )
    # Before the window exists: macOS reads the bundle name once, and an
    # unbundled Python process is called "Python" in the menu bar and the
    # Dock until told otherwise (app/ui/macos.py).
    set_application_name(WINDOW_TITLE)
    # A built app's icon comes from its bundle; a checkout has no bundle of
    # its own, so the Dock is handed the artwork directly.
    if not getattr(sys, "frozen", False):
        set_application_icon(APP_ICON)

    bridge = Bridge(video_path)
    window = webview.create_window(
        WINDOW_TITLE,
        html=_page(),
        js_api=bridge,
        width=WINDOW_SIZE[0],
        height=WINDOW_SIZE[1],
        min_size=MINIMUM_SIZE,
    )
    bridge.window = window
    window.events.closed += bridge.shutdown
    webview.start()
