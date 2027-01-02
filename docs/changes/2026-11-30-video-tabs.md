# Every video you scan keeps its cards, in a tab of its own

**Status:** merged into `main` (#72).
Closes [#71](https://github.com/Na-bra/flux-cutter/issues/71). Built from the
design agreed on 29 November, before any code was written.

## What was wrong

In the **Video** view the window held one video's scan at a time. Queue a
scan of a second video and, when it finished, its cards replaced the first
video's: the people you had chosen, your cut-list edits and the file name
went with them. The first scan was still kept on disk, so scanning that video
again brought it back at once, but its cards left the screen and nothing said
where they had gone. The queue (#53) had been built as one gallery with jobs
lined up behind it, not as a batch of videos you could each go back to.

## What you'll see now

Scan a second video and a row of tabs appears above the cards, one per video:

    [ ep1.mp4  12 people  × ]  [ ep2.mp4  40%  × ]  [ ep3.mp4  waiting  × ]

- **The cards on screen stay on screen.** Pressing **Scan for people** on
  another video adds its tab and leaves the cards you're looking at alone;
  the status line says it is queued and that its cards will go in a tab of
  their own. The source box goes back to naming the video whose cards are
  showing.
- **Each tab says where its video is**: *waiting* in the queue, the
  percentage while it is being scanned, and how many people once it is done.
- **A scan that finishes while you're on another tab doesn't pull you
  away.** Its tab gets a red dot, and the status line says it is ready. The
  very first video you scan shows its cards straight away, as it always did.
- **Click a tab and it comes back exactly as you left it**: its cards with
  every name, merge and split; the people you had chosen and their rail;
  the cut list as you edited it; the scene pack length; the file name, even
  one you typed by hand; and the format.
- **× closes a tab.** Closing the tab on screen shows the one beside it.
  If its video is still in the queue to be scanned you're asked first, and
  saying yes takes that scan out of the queue (or stops it, if it is
  running). An export already queued from it still runs.
- **The row stays hidden until there are two videos**, so a session with one
  video looks exactly as it did before.

**Exports.** Press **Export** on any tab. As since #53, the job takes
everything it needs at the moment you press it, so you can switch to another
tab and set up the next export while one runs. Each export in the queue now
names its video as well as its file — `jamie-pack.mp4, from ep2.mp4` — since
three reels queued can now be from three different videos.

**Fixing cards while other videos scan.** **Merge**, **Split…**, **Name…**
and **Not a person** used to be refused while anything at all was in the
queue. Now they wait only for a job on *that* video. So you can tidy episode
1's cards while episode 2 is being scanned and episode 3 is being exported.
They still wait while a **Folder** or **Videos** scan runs, because that
scan could be reading the very video you're correcting.

**Names carry across tabs.** Name someone in episode 1, open episode 2's tab,
and their card there offers the name ("Jamie?"), the same way a video scanned
on another day does.

**How long tabs last.** Until you close the window. Next time, choosing a
video you scanned before still loads its kept scan straight away, as today.

**The Videos and Folder views are unchanged.** They still make one combined
cast across their videos. The tabs are only in the **Video** view.

### Decisions I made inside the design

These follow the agreed design. Tell me if any is wrong for how you work:

- **The scene pack length.** A tab opened for the first time takes the
  length already in use, so typing `1:00` once gives a one-minute pack of
  each episode. After that each tab keeps its own: change it on episode 2
  and episode 1 keeps its length.
- **One scan per video at a time.** Pressing **Scan for people** for a video
  whose scan is already waiting or running says "ep2.mp4 is already being
  scanned." With one tab per video, a second scan queued behind the first
  would only undo the first when it arrived. Until #71 the same video at
  another sampling interval queued as a second job; it can still be scanned
  at another interval once its first scan is done, and that replaces the tab.
- **Scanning a tab's video again.** If you had chosen people or edited the
  cut list there, you're asked first, since the new scan clears both.

## What it does to your videos and your kept scans

Nothing. No scan is made or stored differently, and every scan you have is
used as it was. This change is all in the window: which scans it holds at
once, and what it remembers about each.

## How it was checked

- **Tests.** All 1,028 pass (1,006 before). 24 new tests in
  `tests/test_ui_web.py` cover a second scan
  arriving in its own tab, a tab coming back as it was left (choice, edited
  cuts, file name and format), each tab's pack length, an export from one
  tab cutting that tab's video, closing tabs (the one showing, one behind,
  the last one, and one whose scan is queued, both declined and agreed), a
  scan taken out of the queue taking its empty tab with it, a cancelled
  rescan keeping its cards, edits waiting only for their own video, a name
  offered across tabs, and the page drawing the row. Nine older tests
  described the old behaviour (a second scan replacing the first, edits
  refused while anything was queued, exports named by file alone) and were
  rewritten for the new.
- **In a browser.** The real page, run in headless Chromium with a stand-in
  for the Python side: scan one video, choose someone, queue a second
  video, watch its tab go to 40% and then "2 people" with a dot while the
  first video's three cards and the chosen card stay put; open the second
  tab (two cards, nothing chosen), go back (three cards, the same person
  chosen, the rail back); close the second tab (the row hides). No script
  errors.
- **Memory.** Each open tab keeps its scan in memory. Measured by loading
  the five live-action test videos' saved scans into one process and keeping
  every one, as five open tabs do:

  | Tabs open | Video added | Faces on its cards | Memory held by the tabs |
  |---|---|---|---|
  | 1 | test (1 min) | 33 | 11 MB |
  | 2 | test_2 | 50 | 14 MB |
  | 3 | test_3 (a 600 MB video) | 8,327 | 141 MB |
  | 4 | test_4 | 3,678 | 157 MB |
  | 5 | test_5 | 4,683 | 175 MB |

  So a tab costs from about 3 MB to about 130 MB, depending on how many
  faces its video has; test_3, with 8,327, is the largest in the suite.
  Ten tabs of videos like these come to roughly 350 MB, and even ten videos
  the size of test_3 stay under 1.3 GB. No limit on tabs is needed.

  **The animated episodes**, measured the same way on 16 December, once
  their saved scans existed at the window's default settings:

  | Tabs open | Episode added | Faces on its cards | Memory held by the tabs |
  |---|---|---|---|
  | 1 | animation2 (28 min) | 807 | 22 MB |
  | 2 | animation5 | 1,422 | 45 MB |
  | 3 | animation6 | 1,316 | 69 MB |
  | 4 | animation7 | 484 | 75 MB |
  | 5 | animation8 | 1,013 | 89 MB |
  | 6 | animation9 | 718 | 104 MB |

  A half-hour episode's tab costs 6 to 24 MB, about 17 MB on average, so
  ten of them come to roughly 170 MB. That's a little more per face than
  live action (about 17 KB against 15 KB), because the animation model's
  face fingerprints are larger. But an episode has far fewer faces than
  test_3, so it sits at the small end of the first table.

What I couldn't check: **the real window**. Please try it there — scan two
videos one after the other, choose someone in the first while the second
scans, switch back and forth, and export from each.

## How to undo

Revert this branch's commits. Nothing on disk needs undoing.
