# A damaged video is scanned past the damage, and says where it is

**Status:** waiting for review.

## What was wrong

A video with a damaged stretch in the middle, such as a download or copy
that was interrupted, stopped FluxCutter in three ways:

- **Scanning it in the Video view** failed with "Scan failed. [Errno
  1094995529] Invalid data found when processing input". That doesn't say
  which video it was or what's wrong with it.
- **Scanning a folder** stopped at that video. Every video after it was
  never scanned.
- **`batch` on the command line** stopped the same way.

A video player plays past the same damage.

## What it does now

You chose to have it scanned (1 January). So FluxCutter now reads past the
damage the way a player does:

- **The scan carries on.** You get cards from every part of the video that
  can be read, and the status line says where it couldn't read: "Scan
  complete. 1 people in 22 sampled frames. e2.mp4 is damaged at 0:03 and
  at 0:04–0:05; those parts couldn't be read, so they have no faces and a
  reel leaves them out."
- **A reel leaves the damaged part out.** A cut that runs across it becomes
  the two pieces either side of it. A sliver under half a second beside the
  damage is dropped.
- **The folder view** scans the damaged video with the rest, and says the
  same thing under the cards.
- **On the command line**, `group`, `export` and `batch` print the same
  sentence and carry on.

What counts as damaged is a little wider than the bytes that were lost.
After a damaged spot, the pictures stay smeared until the next keyframe, a
whole picture the video stores every second or few. A player shows them
anyway; FluxCutter treats them as part of the damage. On the test clip, the
bytes zeroed at 6.8 seconds spoil everything up to the next keyframe at 9.4.

A video that can't be read at all, or has no picture, is still left out of
a folder scan by name, as before: "Could not read 1 video: …".

## What it does to your videos and scans

Nothing, for a video that isn't damaged. No kept scan is touched, and
nothing rescans. A damaged video's kept scan remembers where the damage is,
so a reel cut from it later still leaves the damage out.

## How it was checked

- New tests, all on clips the tests make themselves, so they also run on
  GitHub:
  - a damaged clip is read past, and the damaged part is recorded;
  - a reel from it leaves that part out, for one video and for several;
  - the damaged part is kept with the scan;
  - the window's status line and folder note.
  The full suite: 1023 passed, 3 skipped, and 1 failed. The one that
  failed, a test of two exports to one file name, is a timing race in the
  test itself that fails now and then on a busy machine. It does the same
  on main (3 runs in 8 under load), passes alone, and is fixed separately.
- **The real window page, in WebKit** (the engine behind the Mac window),
  against the real Python side, on two damaged 12-second clips:
  - **Damage in the middle.** The scan said "e2.mp4 is damaged at
    0:06–0:09". It found nobody: on that clip the one person is on screen
    from 7.5 to 10.5 seconds, mostly inside the damage.
  - **Damage near the start.** The person's card came up, the reel saved
    (4 seconds), and the folder view showed the note under the cards.

## How to undo

Revert this branch's commits.
