# One Video view for one video or several, and the type asked at Scan

**Status:** on branch `claude/issue-73-one-video-view`, waiting for you to
merge. Closes [#73](https://github.com/Na-bra/flux-cutter/issues/73). Built
from the design agreed on 4 December, before any code was written.

## What changed

**The switch is Video | Folder.** The **Videos** option is gone.

**The Video view takes one video or several.**
- **Choose** opens a file dialog where you can pick one video or several at
  once. The source box says what the next scan will scan: `ep1.mp4`, or
  `3 videos — ep1.mp4, ep2.mp4, ep3.mp4`. Choosing again replaces the list.
- **Scan for people** puts one scan per video in the queue, and each video
  gets its own tab (from #71). Once they're queued, the source box goes back
  to naming the video whose cards are showing, and the status line says
  "3 videos are in the queue. Each one's cards go in a tab of their own."
- **A video already in the queue is skipped**, and the status line says so:
  "ep2.mp4 is already being scanned. Queued the other 2."
- **Videos you've already scanned and worked on** (people chosen or cuts
  edited) are named in one question before any of them is scanned again.

**The queue is unchanged.** Every scan and export still goes through it, and
you can still reorder, cancel or remove jobs.

**"Animation or live action?" is asked when you press Scan**, in the Video
view and the Folder view alike. The **Content type** box has left the
toolbar.

    Animation or live action?
    For all 3 videos: ep1.mp4, ep2.mp4, ep3.mp4.
    [ Live action          ]  [ Animation                          ]
    [ Your last answer     ]  [ Needs the animation face model... ]
                                                 Cancel  [ Confirm ]

- **Clicking a type only chooses it** (changed after you tried it).
  **Confirm** starts the scan, so a slip of the mouse doesn't start an
  hour-long scan of the wrong kind.
- Your last answer starts out chosen, so Enter or Confirm repeats it. The
  arrow keys choose the other one, and Escape or Cancel scans nothing.
- If a type's face model still has to be downloaded, the prompt says so
  under its button.
- The answer applies to everything that press scans. A batch of animation
  and a batch of live action are two presses.
- Each tab remembers what it was scanned as. Hover over a tab to see it:
  `ep1.mp4 — animation`.

**Advanced has its own Live action | Animation switch** at the top, for
which set of settings you're adjusting. They were always kept separately for
each type; the toolbar's box used to choose which set you saw. When you
answer the Scan prompt, the panel follows your answer, so it always shows
the settings the scan is about to use. Like the rest of Advanced, the switch
is locked while a job runs.

**People** now sits beside **Advanced**, above Sampling.

**Folder now has the join order.** Once a folder is scanned, its videos are
listed under the toolbar, numbered, with **↑ ↓** (and the arrow keys) to
change the order a reel or scene pack plays them in. They start in name
order. This is the list from #54, moved from the Videos view.

**Which video you're looking at is now obvious** (added after you tried
it). Episodes of one show have the same people, so switching tabs used to
look like nothing had happened: only the tab's thin outline moved. Now:

- **The tab on screen is filled** in red, not just outlined.
- **The heading names the video**: "Who's in ep2.mp4" instead of "Who's in
  this video". A tab still waiting for its scan is named too.

## What went

- **The Videos view's combined cast of hand-picked videos.** Picked videos
  are now each scanned on their own into a tab. For one reel or scene pack
  across several videos, put them in a folder and use **Folder**.
- **Adding a video to a scanned set, and taking one out with ×.** These only
  existed in the Videos view. A folder's set is the folder.
- The code behind those (`choose_videos`, `start_videos_scan`, the
  add and remove functions and their tests) is removed, not left unused.

## What it does to your videos and your kept scans

Nothing. Scans are made and stored exactly as before, and every scan you
have is used as it was. The answer to the prompt is the same setting the
Content type box used to set, so the same kept scans are found.

## How it was checked

- **Tests.** The window and folder tests pass. New ones cover the dialog
  taking several files, several videos queuing one scan and one tab each at
  the type asked for, a video already queued being skipped while the rest
  are queued, one question for several videos with work on them, the prompt
  saying which types need a download, and the folder's join order (moving
  down and up, the reel cut in the new order, whoever is chosen staying
  chosen, answers following their video, the ends, refusal while a job
  runs, the page drawing the list and the arrow keys). The Videos view's
  tests went with it.
- **In a browser.** The real page in headless Chromium with a stand-in for
  the Python side: the switch shows Video and Folder only, and there's no
  type box. Choosing three videos shows "3 videos — ep1.mp4, ep2.mp4,
  ep3.mp4". Scan opens the prompt with Live action pre-selected and the
  download note under Animation. The right arrow key moved to Animation,
  and Enter queued all three as animation. Three tabs appeared, the source
  box went back to ep1.mp4, and hovering showed "— animation". The next
  Scan pre-selected Animation, and Escape closed it with nothing queued.
  Clicking a type left the prompt open with nothing queued until Confirm was pressed, and only the chosen type was outlined. Advanced showed the Animation settings and switched to Live action once
  the queue was empty. No script errors.

What I couldn't check: **the real window**. Please try choosing several
videos at once, answering the prompt, and a folder's ↑ ↓.

## How to undo

Revert this branch's commits. Nothing on disk needs undoing.
