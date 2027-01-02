"""Tests for the UI's worker layer.

Deliberately no Tkinter here. app/ui/worker.py is the half of the desktop
UI that does the work, and keeping it importable without a display is
what lets these run anywhere the rest of the suite does.
"""

import threading
from pathlib import Path

import numpy as np
import pytest

from app.modes import mode_ids

from app.faces.detector import BoundingBox, FaceDetection
from app.faces.grouper import (
    DEFAULT_CONSOLIDATION_THRESHOLD,
    DEFAULT_MARGIN_THRESHOLD,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_MIN_FACE_SIZE,
    DEFAULT_MIN_GROUP_EYE_SPAN,
    DEFAULT_SIMILARITY_THRESHOLD,
    FaceIdentityGroup,
    FaceObservation,
)
from app.ui.worker import (
    DEFAULT_QUALITY_LEVEL,
    Cancelled,
    ExportSettings,
    Person,
    ScanResult,
    ScanSettings,
    _tracked_frames,
    available_encoders,
    default_encoder,
    plan_export,
    quality_for,
)


def observation(timestamp: float) -> FaceObservation:
    return FaceObservation(
        embedding=np.ones(512, dtype=np.float32) / np.sqrt(512),
        detection=FaceDetection(
            box=BoundingBox(x_min=0, y_min=0, x_max=80, y_max=80),
            confidence=0.9,
        ),
        face_crop=np.zeros((80, 80, 3), dtype=np.uint8),
        source_timestamp=timestamp,
    )


def person_at(*timestamps: float) -> Person:
    group = FaceIdentityGroup(
        group_id=0,
        observations=[observation(t) for t in timestamps],
    )
    return Person(
        index=0,
        thumbnail=None,
        detection_count=len(group.observations),
        first_seen=min(timestamps),
        last_seen=max(timestamps),
        group=group,
    )


def frames(count: int):
    for index in range(count):
        yield float(index), np.zeros((4, 4, 3), dtype=np.uint8)


def test_tracked_frames_passes_every_frame_through_untouched():
    """The wrapper observes the stream; it must not filter or reorder it."""
    wrapped = list(_tracked_frames(frames(5), total_frames=5, cancel=None, report=None))

    assert [timestamp for timestamp, _ in wrapped] == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_tracked_frames_reports_progress_as_a_fraction():
    reported = []
    list(
        _tracked_frames(
            frames(4), total_frames=4, cancel=None, report=lambda f, t: reported.append((f, t))
        )
    )

    assert reported == [(0.25, 0.0), (0.5, 1.0), (0.75, 2.0), (1.0, 3.0)]


def test_progress_fraction_is_capped_when_the_estimate_runs_short():
    """Duration-derived frame counts are an estimate, not a guarantee.

    A container that yields more frames than duration/interval predicted
    would otherwise drive the progress bar past full.
    """
    reported = []
    list(
        _tracked_frames(
            frames(6), total_frames=4, cancel=None, report=lambda f, t: reported.append(f)
        )
    )

    assert max(reported) == 1.0


def test_progress_is_zero_when_the_duration_is_unknown():
    """Some containers report no duration; there is then nothing to divide by."""
    reported = []
    list(
        _tracked_frames(
            frames(3), total_frames=0, cancel=None, report=lambda f, t: reported.append(f)
        )
    )

    assert reported == [0.0, 0.0, 0.0]


def test_cancelling_stops_the_stream():
    cancel = threading.Event()
    seen = []

    def report(_fraction, timestamp):
        seen.append(timestamp)
        if len(seen) == 3:
            cancel.set()

    with pytest.raises(Cancelled):
        list(_tracked_frames(frames(100), total_frames=100, cancel=cancel, report=report))

    assert len(seen) == 3


def test_cancellation_is_checked_before_the_frame_is_handed_on():
    """Setting the event before iteration starts must yield nothing at all."""
    cancel = threading.Event()
    cancel.set()

    with pytest.raises(Cancelled):
        list(_tracked_frames(frames(5), total_frames=5, cancel=cancel, report=None))


def test_plan_export_turns_one_person_into_cuttable_segments():
    intervals, segments = plan_export(
        person_at(10.0, 10.5, 11.0, 40.0, 40.5),
        video_duration=100.0,
        sample_interval=0.5,
    )

    assert len(intervals) == 2
    # Two appearances 29s apart stay apart; each is grown to the minimum
    # segment length rather than cut as a sub-second flash.
    assert len(segments) == 2
    assert all(s.end_time - s.start_time >= 2.0 for s in segments)


def test_plan_export_bridges_a_brief_absence():
    _, segments = plan_export(
        person_at(10.0, 10.5, 11.0, 12.0, 12.5),
        video_duration=100.0,
        sample_interval=0.5,
    )

    assert len(segments) == 1


def test_scan_settings_default_to_the_cli_defaults():
    """The UI and the CLI must not drift into different results.

    Both drive run_identity_pipeline, so a default that disagreed here
    would silently produce a different set of people from the same video
    depending on which front end asked.
    """
    settings = ScanSettings()

    assert settings.similarity_threshold == DEFAULT_SIMILARITY_THRESHOLD
    assert settings.margin_threshold == DEFAULT_MARGIN_THRESHOLD
    assert settings.consolidation_threshold == DEFAULT_CONSOLIDATION_THRESHOLD
    assert settings.min_confidence == DEFAULT_MIN_CONFIDENCE
    assert settings.min_face_size == DEFAULT_MIN_FACE_SIZE
    assert settings.min_group_eye_span == DEFAULT_MIN_GROUP_EYE_SPAN
    assert settings.min_detections is None


def test_a_reel_from_the_window_skips_where_the_video_is_damaged(tmp_path, monkeypatch):
    """The scan keeps where it read past damaged bytes; the window's export
    hands that to the cutter, which cuts around it."""
    import app.ui.worker as worker_module
    from app.ui.worker import ScanResult, export

    handed = {}
    monkeypatch.setattr(worker_module, "cut_segments", lambda *a, **k: handed.update(k))
    result = ScanResult(
        video_path=tmp_path / "e2.mp4", video_duration=60.0, sample_interval=0.5,
        people=[person_at(10.0, 10.5, 11.0)], damaged=[(6.7, 9.37)],
    )

    export(result, result.people[0], tmp_path / "reel.mp4")

    assert handed["damaged"] == [(6.7, 9.37)]


def test_export_settings_default_to_a_portable_encoder():
    """The window may offer videotoolbox, but the setting itself stays portable."""
    assert ExportSettings().video_encoder == "libx264"
    assert ExportSettings().include_audio is True


def test_quality_levels_translate_per_encoder():
    """The two encoders' scales run in opposite directions.

    -crf is 0-51 and lower is better; -q:v is 0-100 and higher is better.
    Passing one number to both silently produced a 1.7 Mbps videotoolbox
    file where libx264 gave 13.9 Mbps on the same clip.
    """
    assert quality_for("libx264", "Maximum") < quality_for("libx264", "Standard")
    assert quality_for("h264_videotoolbox", "Maximum") > quality_for(
        "h264_videotoolbox", "Standard"
    )


def test_unknown_encoder_gets_the_crf_style_number():
    """crf is the common convention; videotoolbox is the one special case."""
    assert quality_for("libsvtav1", "High") == quality_for("libx264", "High")


def test_unknown_quality_level_falls_back_to_the_default():
    assert quality_for("libx264", "nonsense") == quality_for(
        "libx264", DEFAULT_QUALITY_LEVEL
    )


def test_available_encoders_never_comes_back_empty():
    """libx264 is the floor; the export dropdown must always have an option."""
    assert available_encoders()
    assert "libx264" in available_encoders()


def test_available_encoders_are_offered_best_first():
    """A hardware encoder, where present, outranks libx264 by about 5x."""
    encoders = available_encoders()

    assert encoders[-1] == "libx264"
    assert default_encoder() == encoders[0]


def test_every_offered_encoder_can_actually_be_constructed():
    """The list is a promise the export will not fail on.

    The dropdown used to hardcode h264_videotoolbox, which does not exist
    off macOS -- a Windows user could pick an encoder that then failed at
    encode time.
    """
    from av.codec import Codec

    for name in available_encoders():
        Codec(name, "w")


# ------------------------------------------------------- reusing a scan


class FakePipelineResult:
    """What `_scan_footage` hands back, without any footage behind it."""

    def __init__(self, groups):
        self.grouper = type(
            "Grouper", (), {"groups": groups, "unassigned": [1, 2]}
        )()
        self.total_detections = 9
        self.track_count = 4
        self.frame_count = 120
        self.last_timestamp = 119.0
        self.embedding_time = 1.0
        self.grouping_time = 0.5


@pytest.fixture
def footage(tmp_path):
    """A file that is a video as far as everything here is concerned.

    Nothing decodes it: the scan under test is monkeypatched out, and
    VideoSource only validates and opens the path.
    """
    path = tmp_path / "episode.mp4"
    path.write_bytes(b"pretend footage")
    return path


@pytest.fixture
def scanned(monkeypatch):
    """Counts how many times the footage is actually scanned."""
    from app.ui import worker as worker_module

    calls = []

    def fake_scan_footage(source, settings, cancel, on_progress, prints=None):
        calls.append(settings)
        crop = np.full((4, 4, 3), 3, dtype=np.uint8)
        group = FaceIdentityGroup(group_id=1, observations=[observation(1.0)])
        group.representative_embedding = np.ones(512, dtype=np.float32) / np.sqrt(512)
        group.representative_observation = FaceObservation(
            embedding=group.representative_embedding,
            detection=FaceDetection(box=BoundingBox(0, 0, 4, 4), confidence=0.9),
            face_crop=crop,
            source_timestamp=1.0,
            frame_index=1,
        )
        group.observations = [group.representative_observation]
        return FakePipelineResult([group]), 120.0, 3, [], []

    monkeypatch.setattr(worker_module, "_scan_footage", fake_scan_footage)
    monkeypatch.setattr(worker_module, "fetch_models", lambda **kwargs: None)
    return calls


def test_card_pictures_are_made_at_the_card_picture_size(footage, scanned):
    """At 192 pixels a picture was stretched to fill a card on a Retina
    screen; it is now made at the size it is shown, kept scans included."""
    from app.ui.worker import CARD_PICTURE_SIZE, apply_edit, scan

    first = scan(footage)
    first.close()
    again = scan(footage)
    again.close()
    renamed = apply_edit(again, ScanSettings(), "rename", [0], name="Someone")

    assert CARD_PICTURE_SIZE == (384, 384)
    for result in (first, again, renamed):
        assert result.people[0].thumbnail.size == CARD_PICTURE_SIZE


def test_a_second_scan_of_the_same_video_reuses_the_first(footage, scanned):
    from app.ui.worker import scan

    first = scan(footage)
    first.close()
    second = scan(footage)
    second.close()

    assert len(scanned) == 1
    assert first.reused is False
    assert second.reused is True
    assert [p.detection_count for p in second.people] == [
        p.detection_count for p in first.people
    ]


def test_a_reused_scan_reports_what_the_original_cost(footage, scanned):
    from app.ui.worker import scan

    scan(footage).close()
    reused = scan(footage)
    reused.close()

    assert reused.original_seconds > 0
    assert reused.frame_count == 120
    assert reused.detection_count == 9
    assert reused.min_detections == 3


def test_different_settings_are_a_different_scan(footage, scanned):
    from app.ui.worker import scan

    scan(footage, ScanSettings(sample_interval=0.5)).close()
    scan(footage, ScanSettings(sample_interval=1.0)).close()

    assert len(scanned) == 2


def test_a_rescan_can_be_demanded(footage, scanned):
    from app.ui.worker import scan

    scan(footage).close()
    again = scan(footage, use_cache=False)
    again.close()

    assert len(scanned) == 2
    assert again.reused is False


def test_the_models_are_not_fetched_for_a_scan_that_will_be_reused(
    footage, scanned, monkeypatch
):
    """A reused scan detects and embeds nothing, so a machine that has
    never downloaded the models can still open a video it already knows."""
    from app.ui import worker as worker_module

    scan_module = worker_module.scan
    scan_module(footage).close()

    def refuse(**kwargs):
        raise AssertionError("the models were fetched for a reused scan")

    monkeypatch.setattr(worker_module, "fetch_models", refuse)
    reused = scan_module(footage)
    reused.close()

    assert reused.reused is True


# --------------------------------------------------- more than one person


def one_person(index, timestamps):
    group = FaceIdentityGroup(
        group_id=index + 1,
        observations=[observation(t) for t in timestamps],
    )
    return Person(
        index=index,
        thumbnail=None,
        detection_count=len(timestamps),
        first_seen=min(timestamps),
        last_seen=max(timestamps),
        group=group,
    )


def test_one_person_is_their_own_group_untouched():
    from app.ui.worker import combined_group

    alone = one_person(0, [1.0, 2.0])

    assert combined_group([alone]) is alone.group


def test_two_people_pool_their_detections():
    from app.ui.worker import combined_group

    combined = combined_group([one_person(0, [1.0, 2.0]), one_person(1, [5.0, 6.0])])

    assert len(combined.observations) == 4
    assert sorted(o.source_timestamp for o in combined.observations) == [
        1.0,
        2.0,
        5.0,
        6.0,
    ]


def test_a_combined_group_claims_no_identity():
    """It is a carrier for a timeline, not a person: a group of two people
    has no centroid and no representative face."""
    from app.ui.worker import combined_group

    combined = combined_group([one_person(0, [1.0]), one_person(1, [2.0])])

    assert combined.representative_embedding is None
    assert combined.representative_observation is None


def test_combining_needs_somebody():
    from app.ui.worker import combined_group

    with pytest.raises(ValueError, match="no people"):
        combined_group([])


def test_a_handover_between_two_people_becomes_one_appearance():
    """One lead leaves and the other arrives a second later. On the pooled
    timeline that is one continuous appearance; merging two separately
    built interval lists would have cut it in two and padded both halves."""
    from app.ui.worker import plan_export

    leaving = one_person(0, [10.0, 11.0, 12.0])
    arriving = one_person(1, [13.0, 14.0, 15.0])

    intervals, _ = plan_export(
        [leaving, arriving], video_duration=60.0, sample_interval=1.0
    )

    assert len(intervals) == 1
    assert intervals[0].start_time < 10.0
    assert intervals[0].end_time > 15.0


def test_people_who_never_share_a_scene_keep_separate_appearances():
    from app.ui.worker import plan_export

    early = one_person(0, [1.0, 2.0])
    late = one_person(1, [50.0, 51.0])

    intervals, _ = plan_export([early, late], video_duration=60.0, sample_interval=1.0)

    assert len(intervals) == 2


# ------------------------------------------------------------- the preview


class FakeSource:
    """A source whose shared reader must never be touched by a preview."""

    def __init__(self, path=Path("/videos/gone.mp4"), size=123):
        self.opened = 0
        self.path = path
        self.size = size

    def open(self):
        self.opened += 1
        raise RuntimeError("no footage behind this")


def a_result(people, source=None, duration=600.0):
    from app.ui.worker import ScanResult

    return ScanResult(
        video_path=Path("/videos/episode.mp4"),
        video_duration=duration,
        sample_interval=1.0,
        people=people,
        source=source,
    )


def test_a_preview_needs_somebody_and_some_footage():
    from app.ui.worker import preview_frames

    person = one_person(0, [1.0, 2.0])

    assert preview_frames(a_result([person], source=FakeSource()), []) == []
    assert preview_frames(a_result([person], source=None), [person]) == []


def test_a_preview_that_cannot_be_drawn_is_not_an_error():
    """It is a convenience. Failing to draw one must never stop an export
    that would otherwise work."""
    from app.ui.worker import preview_frames

    person = one_person(0, [1.0, 2.0, 3.0])

    assert preview_frames(a_result([person], source=FakeSource()), [person]) == []


def test_the_preview_never_uses_the_shared_reader():
    """A VideoSource hands out readers by duplicating one descriptor, and
    duplicated descriptors share a file offset -- so a preview drawn while
    an export is running made both fail with "invalid data". The preview
    opens its own file and leaves the descriptor to the export, which is
    the one that must have it."""
    from app.ui.worker import preview_frames

    person = one_person(0, [1.0, 2.0, 3.0])
    source = FakeSource()

    preview_frames(a_result([person], source=source), [person])

    assert source.opened == 0


def test_a_preview_will_not_read_a_different_file_at_the_old_path(tmp_path):
    """Reading by path means the path could now hold something else, and
    frames from footage the reel is not made of would be worse than none."""
    from app.ui.worker import _preview_container

    video = tmp_path / "episode.mp4"
    video.write_bytes(b"x" * 100)
    person = one_person(0, [1.0, 2.0])
    source = FakeSource(path=video, size=100)

    source.size = 999  # the file at that path is not the one that was scanned

    assert _preview_container(a_result([person], source=source)) is None


def test_a_preview_of_footage_that_has_gone_is_simply_not_drawn(tmp_path):
    from app.ui.worker import _preview_container

    person = one_person(0, [1.0, 2.0])
    source = FakeSource(path=tmp_path / "never-existed.mp4", size=5)

    assert _preview_container(a_result([person], source=source)) is None


def test_the_filmstrip_is_spread_across_the_whole_reel(monkeypatch):
    """Not the first six cuts: a 100-cut reel has to be represented by its
    length, or the preview only ever shows its opening minute."""
    from app.ui import worker as worker_module

    asked = []

    def fake_frames_at(source, timestamps, width):
        asked.extend(timestamps)
        return []

    monkeypatch.setattr(worker_module, "_frames_at", fake_frames_at)
    spread = one_person(0, [float(t) for t in range(0, 600, 20)])

    worker_module.preview_frames(
        a_result([spread], source=FakeSource()), [spread], limit=4
    )

    assert len(asked) == 4
    assert asked == sorted(asked)
    assert asked[0] < 60 and asked[-1] > 500


def test_a_short_reel_shows_every_cut_it_has(monkeypatch):
    from app.ui import worker as worker_module

    asked = []
    monkeypatch.setattr(
        worker_module,
        "_frames_at",
        lambda source, timestamps, width: asked.extend(timestamps) or [],
    )
    brief = one_person(0, [1.0, 2.0, 100.0, 101.0])

    worker_module.preview_frames(
        a_result([brief], source=FakeSource()), [brief], limit=6
    )

    assert len(asked) == 2


def test_frames_come_from_inside_the_cuts_not_their_edges(monkeypatch):
    """A cut's first frame often lands mid-transition and shows a face
    nobody would recognise."""
    from app.ui import worker as worker_module

    asked = []
    monkeypatch.setattr(
        worker_module,
        "_frames_at",
        lambda source, timestamps, width: asked.extend(timestamps) or [],
    )
    person = one_person(0, [10.0, 11.0, 12.0])

    intervals, segments = worker_module.plan_export(
        [person], video_duration=600.0, sample_interval=1.0
    )
    worker_module.preview_frames(a_result([person], source=FakeSource()), [person])

    assert len(asked) == 1
    assert segments[0].start_time < asked[0] < segments[0].end_time


# ------------------------------------------------- choosing tracks to show


def track_person(index, tracks):
    """A person whose group was built from several tracks."""
    observations = [observation(t) for track in tracks for t in track]
    group = FaceIdentityGroup(
        group_id=index + 1,
        observations=observations,
        unit_sizes=[len(track) for track in tracks],
    )
    return Person(
        index=index,
        thumbnail=None,
        detection_count=len(observations),
        first_seen=observations[0].source_timestamp,
        last_seen=observations[-1].source_timestamp,
        group=group,
    )


def asked_timestamps(monkeypatch, person, **kwargs):
    from app.ui import worker as worker_module

    asked = []
    monkeypatch.setattr(
        worker_module,
        "_frames_at",
        lambda result, timestamps, width: asked.extend(timestamps) or [],
    )
    worker_module.track_previews(
        a_result([person], source=FakeSource()), person, **kwargs
    )
    return asked


def test_the_longest_tracks_are_offered_first(monkeypatch):
    """A mistakenly merged card is two substantial runs of somebody, not a
    scattering of single frames -- and a one-frame track is not something
    anyone can judge from a thumbnail."""
    person = track_person(
        0, [[1.0], [10.0, 11.0, 12.0, 13.0], [20.0], [30.0, 31.0, 32.0]]
    )

    asked = asked_timestamps(monkeypatch, person, limit=2)

    # The two longest are the 4-frame and 3-frame tracks.
    assert len(asked) == 2
    assert 10.0 <= asked[0] <= 13.0
    assert 30.0 <= asked[1] <= 32.0


def test_the_shots_offered_are_in_time_order(monkeypatch):
    """Whichever were picked as the longest, they are shown as a timeline."""
    person = track_person(
        0, [[50.0, 51.0, 52.0], [1.0, 2.0, 3.0, 4.0], [25.0, 26.0]]
    )

    asked = asked_timestamps(monkeypatch, person)

    assert asked == sorted(asked)


def test_a_shot_comes_from_the_middle_of_its_track(monkeypatch):
    """The ends of a track are where a face is entering or leaving."""
    person = track_person(0, [[10.0, 11.0, 12.0, 13.0, 14.0], [40.0, 41.0]])

    asked = asked_timestamps(monkeypatch, person, limit=1)

    assert asked == [12.0]


def test_a_person_seen_in_one_run_has_nothing_to_choose_between(monkeypatch):
    from app.ui.worker import track_previews

    person = track_person(0, [[1.0, 2.0, 3.0]])

    assert track_previews(a_result([person], source=FakeSource()), person) == []


def test_the_picker_is_capped_so_it_stays_readable(monkeypatch):
    """A person on a 22-minute episode can have hundreds of tracks."""
    person = track_person(0, [[float(i)] for i in range(0, 400, 2)])

    asked = asked_timestamps(monkeypatch, person)

    assert len(asked) == 24


@pytest.mark.parametrize("mode", mode_ids())
def test_the_window_scans_each_mode_with_the_same_settings_as_the_command_line(mode):
    """The window once built animation settings from live action's numbers,
    and grouped the 7-minute animation sample into 2 people instead of 6.
    Same settings also means the same kept scan, so a name given in the
    window is one `batch --person` can find."""
    import argparse

    from app.__main__ import resolve_mode_settings

    args = argparse.Namespace(
        mode=mode,
        confidence_threshold=None,
        similarity_threshold=None,
        consolidation_threshold=None,
        min_confidence=None,
        min_face_size=None,
        min_group_eye_span=None,
        cooccurrence_ceiling=None,
        margin_threshold=None,
    )
    resolve_mode_settings(args)
    window = ScanSettings.for_mode(mode, sample_interval=0.5)

    for field in (
        "mode",
        "confidence_threshold",
        "similarity_threshold",
        "consolidation_threshold",
        "min_confidence",
        "min_face_size",
        "min_group_eye_span",
        "margin_threshold",
    ):
        assert getattr(window, field) == getattr(args, field), field
    # Named differently on the two sides -- the flag is --cooccurrence-ceiling
    # -- which is how it stayed out of the list above, and out of the mode.
    assert window.cooccurrence_similarity_ceiling == args.cooccurrence_ceiling


def test_live_action_settings_are_unchanged_so_its_kept_scans_still_match():
    """Only animation's numbers were wrong. Live action's kept scans, and
    every name in them, must still be found under the same key."""
    assert ScanSettings.for_mode("live") == ScanSettings()


# ------------------------------------------- names from other videos (#77)


@pytest.fixture
def two_people(monkeypatch):
    """A scan that finds two people, one second apart and far apart on screen."""
    from app.ui import worker as worker_module

    def made(timestamp, x, vector):
        face = np.asarray(vector, dtype=np.float32)
        seen = FaceObservation(
            embedding=face / np.linalg.norm(face),
            detection=FaceDetection(box=BoundingBox(x, 0, x + 80, 80), confidence=0.9),
            face_crop=np.full((4, 4, 3), 3, dtype=np.uint8),
            source_timestamp=timestamp,
            frame_index=int(timestamp),
        )
        group = FaceIdentityGroup(group_id=int(timestamp), observations=[seen])
        group.representative_embedding = seen.embedding
        group.representative_observation = seen
        return group

    def fake_scan_footage(source, settings, cancel, on_progress, prints=None):
        groups = [made(1.0, 0, [1.0] + [0.0] * 511), made(2.0, 200, [0.0, 1.0] + [0.0] * 510)]
        return FakePipelineResult(groups), 120.0, 3, [], []

    monkeypatch.setattr(worker_module, "_scan_footage", fake_scan_footage)
    monkeypatch.setattr(worker_module, "fetch_models", lambda **kwargs: None)


def test_several_cards_are_named_at_once_and_kept(footage, two_people):
    from app.ui.worker import name_people, scan

    first = scan(footage)
    first.close()
    named = name_people(first, ScanSettings(), {0: "Jamie", 1: "Sam"})
    again = scan(footage)
    again.close()

    assert sorted(p.name for p in named.people) == ["Jamie", "Sam"]
    assert sorted(p.name for p in again.people) == ["Jamie", "Sam"]


def test_naming_keeps_what_was_changed_in_the_kept_scan_since(footage, two_people):
    """The cards on screen can be older than the kept scan: the Folder view
    may have discarded one since. A name going on must not put it back."""
    from app.ui.worker import apply_edit, name_people, scan

    on_screen = scan(footage)
    on_screen.close()
    elsewhere = scan(footage)
    elsewhere.close()
    sam = next(p.index for p in elsewhere.people if p.first_seen == 2.0)
    apply_edit(elsewhere, ScanSettings(), "discard", [sam])

    jamie = next(p.index for p in on_screen.people if p.first_seen == 1.0)
    name_people(on_screen, ScanSettings(), {jamie: "Jamie"})
    kept = scan(footage)
    kept.close()

    assert [(p.first_seen, p.name) for p in kept.people] == [(1.0, "Jamie")]


def test_a_reused_scan_is_still_reused_once_named(footage, two_people):
    """The window says how much work a reused scan saved; a name going on
    by itself is not a rescan."""
    from app.ui.worker import name_people, scan

    scan(footage).close()
    reused = scan(footage)
    reused.close()

    assert name_people(reused, ScanSettings(), {0: "Jamie"}).reused


def _clip(path: Path, height: int) -> Path:
    """One black frame, `height` lines high: enough for anything that asks
    a video its size."""
    import av

    with av.open(str(path), mode="w") as out:
        stream = out.add_stream("mpeg4", rate=1)
        stream.width, stream.height, stream.pix_fmt = height * 16 // 9 // 2 * 2, height, "yuv420p"
        frame = av.VideoFrame.from_ndarray(
            np.zeros((height, stream.width, 3), dtype=np.uint8), format="rgb24"
        ).reformat(format="yuv420p")
        for packet in stream.encode(frame):
            out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return path


def test_a_card_of_small_faces_is_told_apart_from_the_frame_height(tmp_path):
    """80-pixel faces: a ninth of a 720-line frame, so not small at a
    tenth and small at a fifth; under a tenth of a 1080-line one."""
    from app.ui.worker import small_cards

    def scanned_from(path):
        return ScanResult(
            video_path=path, video_duration=60.0,
            sample_interval=0.5, people=[person_at(1.0, 2.0)],
        )

    tall = scanned_from(_clip(tmp_path / "720.mp4", 720))
    assert small_cards(tall, 0.10) == set()
    assert small_cards(tall, 0.20) == {0}
    assert small_cards(scanned_from(_clip(tmp_path / "1080.mp4", 1080)), 0.10) == {0}


def test_every_card_counts_as_small_when_the_video_cannot_be_opened():
    """Guessing the size named the cards the guard holds back whenever the
    footage was taller than the guess, so nothing is named by itself."""
    from app.ui.worker import small_cards

    result = ScanResult(
        video_path=Path("/nowhere/episode.mp4"), video_duration=60.0,
        sample_interval=0.5, people=[person_at(1.0, 2.0), person_at(3.0)],
    )

    assert small_cards(result, 0.10) == {0, 1}


def test_a_video_moved_since_its_scan_is_measured_where_it_is_now(tmp_path):
    from app.ui.worker import small_cards
    from app.video.source import VideoSource

    moved = _clip(tmp_path / "moved.mp4", 1080)
    source = VideoSource(moved)
    try:
        result = ScanResult(
            video_path=tmp_path / "where-it-was.mp4", video_duration=60.0,
            sample_interval=0.5, people=[person_at(1.0, 2.0)], source=source,
        )
        assert small_cards(result, 0.05) == set()
        assert small_cards(result, 0.10) == {0}
    finally:
        source.close()
