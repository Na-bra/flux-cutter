# A damaged video is passed over, and says where it's damaged

**Status:** waiting for review.

## What was wrong

A video with a damaged stretch in the middle, such as a download or copy
that was interrupted, stopped FluxCutter in three ways:

- **Scanning it in the Video view** failed with "Scan failed. [Errno
  1094995529] Invalid data found when processing input". That doesn't say
  which video it was or what's wrong with it.
- **Scanning a folder** stopped at that video. Every video after it was
  never scanned, and every try stopped at the same place until you found
  the file and moved it out. The folder scan is meant to list a video it
  can't read and carry on; it just didn't recognise this kind of problem.
- **`batch` on the command line** stopped the same way.

A video player plays past the same damage. On the test clip (12 seconds,
with a block of the file zeroed), ffmpeg read 319 of its 360 frames.

## What it does now

- **The Video view** says: "Scan failed. e2.mp4 is damaged at 0:06 and
  can't be read past there." The time is where the last readable picture
  was.
- **A folder scan** carries on. The damaged video is listed under the cards,
  like any video it couldn't read: "Could not read 1 video: e2.mp4 (e2.mp4
  is damaged at 0:06 and can't be read past there.)"
- **`batch`** lists it as skipped, with the same reason, and does the rest.

## What it does to your videos and scans

Nothing changes for a video that isn't damaged. No kept scan is touched, and
nothing rescans.

## One thing it doesn't do yet

It still stops at the damage instead of reading past it the way a player
does. So a damaged episode gives you no cards at all, rather than cards from
the parts that can be read. Reading past it is possible, but it's a choice
about what you see, so it's yours to make (see the question in the pull
request).

## How it was checked

- Four new tests: a real damaged clip the test makes itself, the file name
  in the message, a folder scan and a batch carrying on past a damaged
  video. All four fail on the old code and pass now. The full suite passes
  (1010 passed, 3 skipped).
- The real window page, in WebKit (the engine behind the Mac window), against
  the real Python side, on a season folder of three clips with the middle
  one damaged. The messages above are copied from it.

## How to undo

Revert this branch's commit.
