from collections.abc import Iterator

import av
import numpy as np

from app.video.loader import VideoLoadError


class FrameExtractionError(VideoLoadError):
    """Raised when frames cannot be extracted from a video.

    A kind of VideoLoadError, so whatever passes over a video it can't read
    -- a folder scan, a batch -- passes over this one too.
    """


def decode_past_damage(container, *streams, damaged: list | None = None):
    """Decodes like `container.decode`, but carries on past damaged bytes.

    A run of bad bytes mid-file (an interrupted download or copy) makes the
    decoder refuse the packets it spoils. `container.decode` stops there
    with InvalidDataError, which stopped a scan, a folder scan and an
    export outright. A player skips those packets and plays on; so does
    this.

    What a player then shows is smeared until the next keyframe: every
    picture after the damage is drawn from pictures that were lost, and the
    decoder returns them without complaint (on the 12 s test clip, zeroed
    at 6.8 s, only one of them is even marked corrupt). So after a refused
    packet or a corrupt picture, a video's frames are dropped until its next
    keyframe. Sound frames stand alone: a refused one costs only itself.

    Each damaged stretch is added to `damaged` as (last good picture's time,
    the keyframe decoding picked up again at) -- on the test clip, 6.7 to
    9.37. The second is None when nothing good came after it, as when the
    container itself is broken from there on and nothing after can be found.
    """
    packets = container.demux(*streams)
    last_good = 0.0
    broken: set[int] = set()  # video streams waiting for a keyframe
    while True:
        try:
            packet = next(packets)
        except StopIteration:
            break
        except av.FFmpegError:
            if damaged is not None:
                damaged.append((last_good, None))
            return
        try:
            frames = packet.decode()
        except av.FFmpegError:
            if packet.stream.type == "video":
                broken.add(packet.stream.index)
            continue
        for frame in frames:
            if isinstance(frame, av.VideoFrame):
                stream = packet.stream.index
                if frame.is_corrupt:
                    broken.add(stream)
                    continue
                if stream in broken:
                    if not frame.key_frame:
                        continue
                    broken.discard(stream)
                    if damaged is not None and frame.time is not None:
                        damaged.append((last_good, float(frame.time)))
                if frame.time is not None:
                    last_good = float(frame.time)
            yield frame
    if broken and damaged is not None:
        damaged.append((last_good, None))


def describe_damage(name: str, damaged) -> str | None:
    """One sentence saying where a video is damaged, or None if it isn't.

    "e2.mp4 is damaged at 0:06-0:08; that part couldn't be read, so it has
    no faces and a reel leaves it out."
    """
    if not damaged:
        return None

    def clock(seconds: float) -> str:
        hours, rest = divmod(int(seconds), 3600)
        return f"{hours}:{rest // 60:02d}:{rest % 60:02d}" if hours else f"{rest // 60}:{rest % 60:02d}"

    places = []
    for last_good, next_good in damaged:
        if next_good is None:
            places.append(f"from {clock(last_good)} to the end")
        elif clock(last_good) == clock(next_good):
            places.append(f"at {clock(last_good)}")
        else:
            places.append(f"at {clock(last_good)}\u2013{clock(next_good)}")
    if len(places) > 3:
        places = places[:2] + [f"{len(places) - 2} more places"]
    where = places[0] if len(places) == 1 else ", ".join(places[:-1]) + " and " + places[-1]
    if len(damaged) == 1:
        return f"{name} is damaged {where}; that part couldn't be read, so it has no faces and a reel leaves it out."
    return f"{name} is damaged {where}; those parts couldn't be read, so they have no faces and a reel leaves them out."


def skip_nonreference_frames(video_stream) -> bool:
    """Ask the decoder not to fully decode frames nothing depends on.

    An H.264 stream is mostly B-frames that no other frame is predicted
    from. Sampling reads one frame every 0.5-1.0s and discards the rest,
    so the ones that are neither sampled nor referenced are decoded purely
    to be thrown away. `skip_frame = NONREF` tells FFmpeg to stop short on
    exactly those.

    Measured over the first 180s of the 720p test episode, at a 0.5s
    interval: 4316 frames decoded -> 2287, and 3.46s -> 3.00s. The same on
    1080p animation footage (5.56s -> 4.63s). All-intra footage such as
    test.mp4 has no non-reference frames at all, so this is a no-op there
    rather than a loss.

    The cost is that a sample can land on the next reference frame instead
    of the exact one, which moved the sampled timestamps by a median 0.035s
    and at most 0.083s -- two frames at 24 fps, against a sampling interval
    500 to 1000 times that. Detection, tracking and grouping all work off
    the timestamps that come back, so a slightly different neighbouring
    frame is a different sample, not a wrong one.

    This is deliberately not in `load_video`, which the export path also
    uses: cutting re-encodes every frame it reads, so a container opened
    for cutting must decode all of them.

    Returns whether it was applied, so a caller can tell a real saving from
    a silent no-op.
    """
    try:
        video_stream.codec_context.skip_frame = "NONREF"
    except (AttributeError, RuntimeError, ValueError):
        return False
    return True


def extract_frames(
    container: av.container.InputContainer,
    sample_interval: float = 1.0,
    skip_nonreference: bool = True,
    watch=None,
    damaged: list | None = None,
) -> Iterator[tuple[float, np.ndarray]]:
    """
    Yields frames from a video at approximately regular time intervals.

    This streams: exactly one decoded frame is held at a time, so memory is
    flat in the length of the video. It used to return a list, which made
    the peak footprint the whole sampled video at once -- roughly
    width x height x 3 x (duration / sample_interval) bytes. On a 22-minute
    720p episode that was ~4.9 GB at a 1.0s interval and ~15 GB at 0.25s,
    so the denser sampling that identity grouping actually wants was the
    sampling the machine could not afford.

    Two consequences for callers, both of which bite quietly:

    - The result can only be iterated once, and has no length. Callers that
      need a count should tally as they go rather than reach for len().
    - Decoding happens while iterating, not when this is called, so the
      iteration must finish *inside* the `with load_video(...)` block that
      owns the container. Consuming it after the container closes reads
      from a closed file.

    Argument validation stays eager -- bad arguments raise here, at the
    call, rather than being deferred to the first item.

    Args:
        container: The PyAV container for the opened video file.
        sample_interval: The approximate time in seconds between frames.
        skip_nonreference: Skip decoding frames nothing is predicted
            from, which is faster and moves sampled timestamps by up
            to a couple of frames. See `skip_nonreference_frames`.
            Pass False to sample the exact frames on the schedule.
        watch: Shown every decoded frame, sampled or not, through its
            `add(frame)`; its `finish()` is called once the decode has
            reached the end of the video, and not if it stops short. How
            a scan fingerprints the video for repeats without decoding
            it a second time (`repeats.FingerprintCollector`).
        damaged: Given a list, each stretch the decoder had to skip is
            added to it, as `decode_past_damage` describes. Sampling
            carries on past them either way.

    Yields:
        (timestamp, frame) tuples, where timestamp is in seconds and frame
        is a NumPy array in RGB format.

    Raises:
        ValueError: If `sample_interval` is not a positive number.
        FrameExtractionError: If the video contains no video stream.
    """
    if sample_interval <= 0:
        raise ValueError("sample_interval must be greater than 0")

    video_stream = next(
        (stream for stream in container.streams if stream.type == "video"),
        None,
    )
    if video_stream is None:
        raise FrameExtractionError("The container does not contain a video stream.")

    return _iter_sampled_frames(
        container, video_stream, sample_interval, skip_nonreference, watch, damaged
    )


def _iter_sampled_frames(
    container: av.container.InputContainer,
    video_stream,
    sample_interval: float,
    skip_nonreference: bool = True,
    watch=None,
    damaged: list | None = None,
) -> Iterator[tuple[float, np.ndarray]]:
    """The decode loop itself, split out so validation above can stay eager."""
    next_sample_time = 0.0

    # The container belongs to the caller, who may well decode it again for
    # something that does want every frame, so the decoder is put back the
    # way it was found rather than left narrowed by a call that has ended.
    previous_skip = None
    applied = False
    if skip_nonreference:
        previous_skip = getattr(
            getattr(video_stream, "codec_context", None), "skip_frame", None
        )
        applied = skip_nonreference_frames(video_stream)

    try:
        container.seek(0)
        for frame in decode_past_damage(container, video_stream, damaged=damaged):
            if watch is not None:
                watch.add(frame)
            timestamp = float(frame.time)

            if timestamp >= next_sample_time:
                yield timestamp, frame.to_ndarray(format="rgb24")

                # Advance past this frame, not by a single interval. The
                # schedule starts at zero, so footage that starts later --
                # an MP4 with a start offset, a clip cut from the middle of a
                # longer file -- leaves the target far behind the first frame,
                # and a single step still leaves it behind. Every following
                # frame then qualifies until the target catches up, so a clip
                # beginning at 5s returned six frames spanning 0.2 seconds
                # before settling into the interval it was asked for. Gaps
                # mid-file do the same thing: dropped frames and variable
                # frame rates both produce a burst of near-duplicates where
                # one sample was wanted.
                #
                # The loop keeps the samples on multiples of the interval
                # rather than spacing them from whatever frame happened to be
                # yielded, so the timing cannot drift over a long video.
                while next_sample_time <= timestamp:
                    next_sample_time += sample_interval

        if watch is not None:
            watch.finish()
    finally:
        if applied and previous_skip is not None:
            try:
                video_stream.codec_context.skip_frame = previous_skip
            except (AttributeError, RuntimeError, ValueError):
                pass
