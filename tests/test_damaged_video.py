"""A video with damaged bytes mid-file: scanned past, and cut around.

An interrupted download or copy leaves a run of bad bytes that the decoder
refuses. The scan used to stop there, and with it a whole folder scan; now
it reads on as a player does (app/video/frames.decode_past_damage), keeps
where the damage is, and a reel skips it (app/video/cutter.around_damage).
Every clip here is generated, so these run without the sample footage.
"""

from pathlib import Path

import av
import numpy as np
import pytest

from app.video.cutter import Clip, around_damage, cut_clips, cut_segments
from app.video.frames import extract_frames
from app.video.loader import load_video
from app.video.timeline import AppearanceInterval as Span


def _clip(path: Path, seconds: float = 6.0, damage: bool = True) -> Path:
    """Noise at 24 fps with a sine of sound; a tenth of the file zeroed
    halfway when `damage`."""
    with av.open(str(path), "w") as out:
        picture = out.add_stream("mpeg4", rate=24)
        picture.width = picture.height = 64
        picture.pix_fmt = "yuv420p"
        sound = out.add_stream("aac", rate=44100)
        sound.layout = "mono"
        noise = np.random.default_rng(0)
        for index in range(int(seconds * 24)):
            frame = av.VideoFrame.from_ndarray(
                noise.integers(0, 255, (64, 64, 3), dtype=np.uint8), format="rgb24"
            )
            for packet in picture.encode(frame):
                out.mux(packet)
        samples = np.sin(np.arange(int(seconds * 44100)) / 20).astype(np.float32)
        for start in range(0, len(samples), 1024):
            chunk = av.AudioFrame.from_ndarray(samples[None, start:start + 1024], format="flt", layout="mono")
            chunk.sample_rate = 44100
            chunk.pts = start
            for packet in sound.encode(chunk):
                out.mux(packet)
        for stream in (picture, sound):
            for packet in stream.encode():
                out.mux(packet)
    if damage:
        data = bytearray(path.read_bytes())
        start, length = len(data) // 2, len(data) // 10
        data[start:start + length] = bytes(length)
        path.write_bytes(data)
    return path


def _damage_of(path: Path) -> list:
    damaged = []
    with load_video(path) as container:
        for _ in extract_frames(container, sample_interval=0.5, damaged=damaged):
            pass
    return damaged


def _seconds(path: Path) -> float:
    """The reel's picture length: its frames at the clips' 24 fps."""
    with av.open(str(path)) as container:
        return len(list(container.decode(video=0))) / 24


# ------------------------------------------------------ cutting around it


def test_a_cut_across_a_stretch_becomes_the_pieces_either_side():
    assert around_damage([Span(1.0, 9.0)], [(4.0, 5.5)]) == [Span(1.0, 4.0), Span(5.5, 9.0)]


def test_cuts_clear_of_the_damage_are_left_alone():
    cuts = [Span(0.0, 3.0), Span(6.0, 8.0)]
    assert around_damage(cuts, [(3.5, 5.0)]) == cuts


def test_a_cut_inside_a_stretch_is_dropped():
    assert around_damage([Span(4.2, 4.8)], [(4.0, 5.5)]) == []


def test_damage_to_the_end_cuts_everything_after_it():
    assert around_damage([Span(1.0, 9.0), Span(10.0, 12.0)], [(6.0, None)]) == [Span(1.0, 6.0)]


def test_a_sliver_left_beside_the_damage_is_dropped():
    """A flash of a few frames either side reads as a glitch."""
    assert around_damage([Span(3.8, 7.0)], [(4.0, 6.8)]) == []


# ------------------------------------------------------------ the reel


def test_a_damaged_video_cuts_without_the_damaged_stretch(tmp_path):
    clip = _clip(tmp_path / "e2.mp4")
    damaged = _damage_of(clip)
    assert len(damaged) == 1
    last_good, next_good = damaged[0]

    result = cut_segments(clip, [Span(0.5, 5.5)], tmp_path / "reel.mp4", damaged=damaged)

    # Both pieces, and not the stretch between them.
    expected = (last_good - 0.5) + (5.5 - next_good)
    assert abs(_seconds(Path(result.output_path)) - expected) < 0.3


def test_a_damaged_video_cuts_even_without_knowing_where(tmp_path):
    """Damage the scan never met -- its lighter decode skips frames nothing
    depends on -- no longer stops the export."""
    clip = _clip(tmp_path / "e2.mp4")

    result = cut_segments(clip, [Span(0.5, 5.5)], tmp_path / "reel.mp4")

    assert Path(result.output_path).is_file()


def test_a_reel_of_several_videos_skips_each_ones_damage(tmp_path):
    fine = _clip(tmp_path / "e1.mp4", damage=False)
    damaged_clip = _clip(tmp_path / "e2.mp4")
    damaged = _damage_of(damaged_clip)

    result = cut_clips(
        [Clip(fine, [Span(0.5, 2.5)]), Clip(damaged_clip, [Span(0.5, 5.5)], tuple(damaged))],
        tmp_path / "reel.mp4",
    )

    last_good, next_good = damaged[0]
    expected = 2.0 + (last_good - 0.5) + (5.5 - next_good)
    assert abs(_seconds(Path(result.output_path)) - expected) < 0.4


def test_an_undamaged_video_reports_no_damage(tmp_path):
    assert _damage_of(_clip(tmp_path / "e1.mp4", damage=False)) == []
