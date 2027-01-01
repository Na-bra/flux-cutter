from pathlib import Path

import numpy as np
import pytest

from app.video.frames import (
    FrameExtractionError,
    extract_frames,
    skip_nonreference_frames,
)
from app.video.loader import load_video

VIDEO_PATH = Path(__file__).resolve().parents[1] / "assets" / "test-videos" / "test.mp4"


@pytest.fixture(scope="module")
def video_container():
    """Fixture to open and close a video container for tests."""
    container = load_video(VIDEO_PATH)
    try:
        yield container
    finally:
        container.close()


def test_extract_frames_at_interval(video_container):
    """
    Tests that frames are extracted at the correct interval.
    The test video is ~23.36s long. An interval of 10s should yield 3 frames.
    (t=0s, t=10s, t=20s)
    """
    frames = list(extract_frames(video_container, sample_interval=10.0))

    assert len(frames) == 3

    # Check properties of the first extracted frame
    timestamp, image = frames[0]
    assert isinstance(timestamp, float)
    assert timestamp == pytest.approx(0.0, abs=0.1)
    assert isinstance(image, np.ndarray)
    assert image.shape == (2160, 2160, 3)  # height, width, channels
    assert image.dtype == np.uint8

    # Check that subsequent timestamps are approximately correct
    assert frames[1][0] >= 10.0
    assert frames[2][0] >= 20.0


def test_extract_frames_with_short_interval(video_container):
    """
    Tests extraction with a 1-second interval.
    The video is ~23.36s long, so it should yield 24 frames (for t=0 through t=23).
    """
    frames = list(extract_frames(video_container, sample_interval=1.0))
    assert len(frames) == 24


def test_extract_frames_with_long_interval(video_container):
    """
    Tests that an interval longer than the video duration yields only the first frame.
    """
    frames = list(extract_frames(video_container, sample_interval=30.0))
    assert len(frames) == 1


def test_extract_frames_with_invalid_interval_raises_error(video_container):
    """Tests that a zero or negative interval raises a ValueError."""
    with pytest.raises(ValueError, match="sample_interval must be greater than 0"):
        extract_frames(video_container, sample_interval=0)

    with pytest.raises(ValueError, match="sample_interval must be greater than 0"):
        extract_frames(video_container, sample_interval=-10.0)


def test_extract_frames_raises_for_no_video_stream():
    """Tests that FrameExtractionError is raised if the container has no video."""

    class MockStream:
        def __init__(self, stream_type):
            self.type = stream_type

    class MockContainer:
        streams = [MockStream("audio")]

        # The methods below are not called before the stream check,
        # but are included for completeness.
        def seek(self, *args, **kwargs):
            pass

        def decode(self, *args, **kwargs):
            return []

    with pytest.raises(FrameExtractionError, match="does not contain a video stream"):
        extract_frames(MockContainer())

def test_extract_frames_streams_lazily(video_container):
    """Tests that extraction is lazy and does not materialize the video.

    This is the property that lets the tool run on a full-length video at
    all: holding every sampled frame at once cost roughly
    width x height x 3 x (duration / interval) bytes, which on a 22-minute
    720p episode was ~4.9 GB at a 1.0s interval and ~15 GB at 0.25s.
    """
    frames = extract_frames(video_container, sample_interval=1.0)

    # An iterator, not a sequence: no length, no indexing.
    assert iter(frames) is frames
    with pytest.raises(TypeError):
        len(frames)

    # Taking one frame must not require decoding the rest.
    first_timestamp, first_image = next(iter(frames))
    assert first_timestamp == pytest.approx(0.0, abs=0.1)
    assert first_image.shape == (2160, 2160, 3)


def test_extract_frames_validates_arguments_eagerly(video_container):
    """Tests that bad arguments raise at the call, not at first iteration.

    A plain generator function would defer the whole body -- including
    validation -- until something iterated it, so a caller passing a bad
    interval would get no error until much later, far from the mistake.
    """
    with pytest.raises(ValueError):
        extract_frames(video_container, sample_interval=0)

    with pytest.raises(ValueError):
        extract_frames(video_container, sample_interval=-1.0)


# ------------------------------------------- sampling an irregular timeline


class FakeFrame:
    def __init__(self, time: float):
        self.time = time

    def to_ndarray(self, format=None):
        return np.zeros((2, 2, 3), dtype=np.uint8)


class FakeContainer:
    """Just enough container to drive the sampling schedule.

    Real footage in this repository starts at zero and has no gaps, so the
    schedule can only be exercised against timings that no sample file
    here provides.
    """

    class _Stream:
        type = "video"

    def __init__(self, times):
        self._times = times
        self.streams = [self._Stream()]

    def seek(self, offset):
        pass

    def decode(self, stream):
        return (FakeFrame(t) for t in self._times)


def sampled_times(times, sample_interval):
    return [t for t, _ in extract_frames(FakeContainer(times), sample_interval)]


@pytest.mark.runs_without_assets
def test_footage_that_starts_late_is_not_sampled_in_a_burst():
    """An MP4 with a start offset, or a clip cut from the middle of a file.

    The schedule starts at zero, so the first frame arrives with the
    target far behind it. Advancing by a single interval would leave it
    still behind, and every following frame would qualify until it caught
    up -- six frames spanning 0.2 seconds where one was wanted.
    """
    times = [5.0 + i / 24 for i in range(240)]

    got = sampled_times(times, 1.0)

    assert got[:4] == [5.0, 6.0, 7.0, 8.0]
    assert min(round(b - a, 6) for a, b in zip(got, got[1:])) >= 1.0


@pytest.mark.runs_without_assets
def test_a_gap_does_not_produce_near_duplicate_samples():
    """Dropped frames and variable frame rates both leave gaps."""
    times = [i / 24 for i in range(48)] + [8.0 + i / 24 for i in range(48)]

    assert sampled_times(times, 1.0) == [0.0, 1.0, 8.0, 9.0]


@pytest.mark.runs_without_assets
def test_a_regular_timeline_still_lands_on_the_interval():
    """The ordinary case has to be untouched by the fix above."""
    times = [i / 25 for i in range(250)]

    assert sampled_times(times, 2.0) == [0.0, 2.0, 4.0, 6.0, 8.0]


@pytest.mark.runs_without_assets
def test_sampling_does_not_drift_over_a_long_timeline():
    """Spacing from each yielded frame instead of the interval grid would
    accumulate a fraction of a frame every sample."""
    times = [i / 30 for i in range(30 * 600)]

    got = sampled_times(times, 1.0)

    assert len(got) == 600
    assert got[-1] == pytest.approx(599.0, abs=1 / 30)


# --------------------------------------------- skipping non-reference frames


class FakeCodecContext:
    def __init__(self):
        self.skip_frame = "DEFAULT"


class SkippableContainer(FakeContainer):
    """A fake whose stream carries a codec context, like a real one does."""

    class _Stream:
        type = "video"

        def __init__(self):
            self.codec_context = FakeCodecContext()

    def __init__(self, times):
        super().__init__(times)
        self.streams = [self._Stream()]


@pytest.mark.runs_without_assets
def test_non_reference_frames_are_skipped_by_default():
    container = SkippableContainer([i / 24 for i in range(48)])
    stream = container.streams[0]

    seen = []
    for _ in extract_frames(container, sample_interval=1.0):
        seen.append(stream.codec_context.skip_frame)

    assert seen and all(value == "NONREF" for value in seen)


@pytest.mark.runs_without_assets
def test_the_decoder_is_put_back_the_way_it_was_found():
    """The container belongs to the caller, who may want every frame next."""
    container = SkippableContainer([i / 24 for i in range(48)])
    stream = container.streams[0]

    list(extract_frames(container, sample_interval=1.0))

    assert stream.codec_context.skip_frame == "DEFAULT"


@pytest.mark.runs_without_assets
def test_exact_sampling_can_be_asked_for():
    container = SkippableContainer([i / 24 for i in range(48)])
    stream = container.streams[0]

    seen = []
    for _ in extract_frames(container, sample_interval=1.0, skip_nonreference=False):
        seen.append(stream.codec_context.skip_frame)

    assert seen and all(value == "DEFAULT" for value in seen)


@pytest.mark.runs_without_assets
def test_a_decoder_that_refuses_the_setting_is_not_a_failure():
    """FakeContainer's stream has no codec context at all, which stands in
    for any decoder that will not take the hint. Sampling must still run."""
    times = [i / 24 for i in range(48)]

    assert sampled_times(times, 1.0) == [0.0, 1.0]
    assert skip_nonreference_frames(FakeContainer(times).streams[0]) is False


def test_skipping_changes_nothing_on_all_intra_footage(video_container):
    """test.mp4 is nearly all keyframes, so it has no frames to skip.

    The sampled timestamps have to be identical either way -- this is the
    case where the optimisation must be a no-op rather than a trade.
    """
    exact = [t for t, _ in extract_frames(video_container, sample_interval=1.0,
                                          skip_nonreference=False)]

    container = load_video(VIDEO_PATH)
    try:
        skipped = [t for t, _ in extract_frames(container, sample_interval=1.0)]
    finally:
        container.close()

    assert skipped == exact


# ------------------------------------------------------- a damaged stretch
#
# A run of bad bytes mid-file, as an interrupted download or copy leaves.
# PyAV raises its own InvalidDataError there, which no caller treated as
# "this video can't be read": one damaged episode stopped a whole folder
# scan with "[Errno 1094995529] Invalid data found when processing input".


def _damaged_clip(path: Path) -> Path:
    """Five seconds of noise at 24 fps, with a tenth of the file zeroed
    halfway. mpeg4 is in every FFmpeg build, and its decoder gives up on
    the zeroed run rather than concealing it."""
    import av

    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=24)
        stream.width = stream.height = 64
        stream.pix_fmt = "yuv420p"
        noise = np.random.default_rng(0)
        for _ in range(120):
            picture = noise.integers(0, 255, (64, 64, 3), dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    data = bytearray(path.read_bytes())
    start, length = len(data) // 2, len(data) // 10
    data[start:start + length] = bytes(length)
    path.write_bytes(data)
    return path


@pytest.mark.runs_without_assets
def test_a_damaged_stretch_says_which_video_and_where(tmp_path):
    from app.video.loader import VideoLoadError

    clip = _damaged_clip(tmp_path / "episode 2.mp4")
    seen = []
    with load_video(clip) as container:
        with pytest.raises(FrameExtractionError) as raised:
            for timestamp, _ in extract_frames(container, sample_interval=0.5):
                seen.append(timestamp)

    # What came before the damage was read; the error says where it stopped.
    assert seen and seen[-1] < 5.0
    assert str(raised.value) == f"episode 2.mp4 is damaged at 0:0{int(seen[-1])} and can't be read past there."
    # The kind of error a folder scan and a batch already pass over.
    assert isinstance(raised.value, VideoLoadError)


class DamagedContainer(FakeContainer):
    """Decodes some frames, then fails the way PyAV does on bad bytes."""

    name = "4"  # what PyAV calls a container opened from a descriptor

    def decode(self, stream):
        import av

        def frames():
            yield from (FakeFrame(t) for t in self._times)
            raise av.InvalidDataError(1094995529, "Invalid data found when processing input")

        return frames()


@pytest.mark.runs_without_assets
def test_a_damaged_video_is_named_by_the_caller_when_the_container_cannot_say():
    times = [i / 2 for i in range(150)]  # to 74.5 s

    with pytest.raises(FrameExtractionError) as unnamed:
        list(extract_frames(DamagedContainer(times), sample_interval=1.0))
    with pytest.raises(FrameExtractionError) as named:
        list(extract_frames(DamagedContainer(times), sample_interval=1.0, name="e2.mp4"))

    assert str(unnamed.value) == "The video is damaged at 1:14 and can't be read past there."
    assert str(named.value) == "e2.mp4 is damaged at 1:14 and can't be read past there."
