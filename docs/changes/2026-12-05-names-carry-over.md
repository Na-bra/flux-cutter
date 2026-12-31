# Names carry over between videos by themselves

**Status:** on branch `claude/issue-77-names-carry-over`, waiting for you to
merge. Closes [#77](https://github.com/Na-bra/flux-cutter/issues/77). Built
from the design agreed on 5 December, before any code was written.

## What was wrong

You named someone in one tab, opened the next episode's tab, and nothing
showed on them, not even "Jamie?".

A name was only offered when one card was clearly the best match for it. In
animation, one character is often split over two to four cards, and they
all look like the name about equally. The best card then didn't beat the
next one clearly enough, so nothing was offered at all. The blond boy scored
0.97 on his main card in animation6 and 0.90 on his second, so he got
nothing.

## Why it still didn't carry over when you tried it (16 December)

Two things, neither of them the new rule:

- **The window wasn't running this change.** It runs from the repository
  folder, which was on `main`. This branch isn't merged yet.
- **Three made-up people from my tests were in your People list:** "Jamie",
  "Bald Man" and "Coach". Their faces were three numbers long, where a real
  live-action face is 512. Comparing a card with them failed, and the window
  quietly dropped every suggestion for the video. **So since they got in,
  no name carried over on any live-action video, not even as "Name?".**
  Animation wasn't affected, which is why Roman and D still showed up.

What I did:
- Took the three out of your library. The file before that is kept beside
  it as `people.backup-2026-12-16.json`.
- The library now leaves out any face of the wrong length instead of
  failing on it.
- The tests now point the folders they write (kept scans, People,
  settings, and the development app) at a scratch directory as soon as the
  tests are loaded. Before, a test module imported outside pytest, or work
  left running between two tests, could reach your real folders. I
  couldn't pin down which of those wrote the three. The full suite now
  runs without changing your library. One way in is still open: a test
  file loaded on its own, by its bare name, skips the guard.

**Sam and Sammy.** You named the younger brother "Sam" in S1E1 and "Sammy"
in S1E2. As two names, they compete for his card. On S1E3, "Sammy" wins
narrowly (0.95 against 0.88), so he gets that name. Merge them in **People**
(**Merge into…**) so he has one name everywhere.

## Fixed after a review (30 December)

Before you tried it again, I had the change reviewed from three sides and
replayed on a copy of your own kept scans. That found twelve real problems.
None of them changed what gets named on the test episodes (see "How sure
it is"); they were in the edges. All are fixed on this branch:

- **Opening a tab could undo Folder view work.** It saved the tab's own,
  older copy of the scan, so a card you'd discarded in the Folder view came
  back and a name given there was lost. Now only the names are written, on
  the same cards in the kept scan.
- **Two saves at the same moment could lose one.** A scan finishing in the
  queue and a "Not them" in the window both rewrite the People file. One
  of them was lost, and once in a while the file was left unreadable, which
  emptied your People list at the next save. Saves now take turns.
- **Clearing a wrong name moved it.** It went, by itself, onto the same
  wrong person's other card the next time the tab opened. Now a person is
  only ever named on their best card in the video. If that card is taken,
  cleared, or holds tiny faces, nothing of theirs is named by itself. One
  of their other cards still asks "Name?" if it stands out from the rest;
  if several look equally like them, none asks, as before this change.
  (On Cyberpunk S2E10, clearing Roman on his main card leaves his four
  look-alike cards without a "Roman?".)
- **Opening a tab a second time could name more cards**, with nothing
  changed in between. The rule above fixes that too.
- **Clearing "Sammy" put "Sam" on instead**, since they're one face under
  two names. A name you cleared now counts against any name it's close to.
  The card can still ask "Sam?".
- **A tiny-faces card could block the real one.** When someone's best
  match was a card of background faces, neither card was named and often
  neither was offered. Now the tiny card asks, and so does their real card
  when it stands out from their others.
- **The tiny-faces guard switched itself off** when the video couldn't be
  opened (moved or unplugged). It assumed a 480-line picture, which let
  bigger-looking faces through. Now it looks where the video was found
  since, and if it still can't open it, nothing is named by itself.
- **Merging cards forgot your answers.** A name you'd cleared, or a "Not
  them", came back on the merged card. Merges and splits now keep them.
- **With several videos queued, you never saw who was named.** The next
  scan's "Scanning…" replaced the status line at once. Now the line under
  the cards keeps saying it: "sorted by screen time · Dean and Sammy named
  from your other videos". A tab filled behind another says so when you
  first open it, and the People panel updates.
- **Closing a tab** showed the next one without naming it. It's named now,
  as opening it would.
- **A reused scan looked like a fresh one** ("Scan complete", 0 s) whenever
  a name went on. It says "Reused an earlier scan" again.
- **The merge question in People** said later scans would "offer" the name.
  They put it on now, so it says they'll know the person by that name.

## What you'll see now

- **Clear matches are named for you** in the Video view, when a scan
  arrives, when you open a tab, and when closing one brings another up. The
  status line says who: "Named Jamie and Sam, as in your other videos."
  The line under the cards keeps saying it while the names are on, the
  People panel updates, and the name is saved with the video like a name
  you typed.
- **Their other cards ask.** If the same person is split over more cards,
  those show "Jamie?". **That's them** names it, and then **Merge** joins
  them.
- **Weaker matches still ask**, as before.
- **A wrong name is undone by clearing or renaming the card.** That name
  isn't put back on that card, isn't moved to their other card, and stays
  off after a merge.
- **Cards of tiny faces are never named by themselves**, only offered,
  because tiny blurred faces look alike to the animation model.
- **Names from earlier sessions count.** A name you gave last week goes on
  the right card in a new episode today.

The Folder view is unchanged: names there are still only offered.

## How sure it is

Tested by naming every character in one episode, then opening the next.

**Animation**, five pairs of episodes: **23 cards were named, 22 of them
right.** The wrong one came from a card that mixes two characters. Before,
none were named, and the characters split over several cards were not even
offered.

After the fixes of 30 December I ran the same five pairs and the
live-action pairs through the rule before and after the fixes. **The same
cards are named, by the same names, in every pair.** The one difference is
an extra "?": a card of tiny faces in animation7, which used to block the
offer.

**Live action**, test_4 and test_5, which share their two leads: both were
named, in both directions. A dark second card of one lead was offered as
"?". test_3, a different show, named and offered nothing in the other two.

One thing I added inside the design: **the tiny-faces rule**. The plan said
cards the app marks as "maybe not a face" wouldn't be named, but the app has
no such mark. Measuring showed what to use instead. The two worst wrong
names (one at 0.983) went to cards of background faces about 7% of the
frame high, and every right name went to faces 18% or more. Cards under 10%
are now asked about instead. If you'd rather not have it, it's one number in
`app/modes.py`.

The live-action figure rests on two actors from one show: a clean result,
but a small one.

## What it does to your videos and kept scans

Nothing is rescanned. Opening a tab or a kept scan may now put names on
cards, and those names are saved with that scan, as if you had typed them.

## How it was checked

- **Tests.** New tests cover: a character split over two cards named on the
  best one and offered on the other; several people named at once; a looser
  match only offered; a card two named people both fit, left alone;
  someone not in the video naming nobody; a "not them" kept; tiny faces
  offered, not named; a name already in the video offered on that person's
  other cards. In the window: a scan arriving names and says so, the split
  card asks, a scan finishing behind another tab says who it named, and
  clearing an automatic name keeps it off.
- **Tests for the 30 December fixes**, one for each problem: a tiny card
  not blocking the real one, a cleared name not moving, a second look
  naming nobody new, Sam not replacing a cleared Sammy, twenty saves from
  two threads all kept, the frame height read from where the video is now
  (and every card held back when it can't be read), a reused scan still
  reused, a discarded card staying discarded, two cards named at once (the
  old test named only one), a tab filled behind saying who it named when
  opened, closing a tab naming the next, and a cleared name surviving a
  merge and a restart after it. **Each of these 12 fails on the code
  before the fixes** and passes after. The full suite passes (1034 tests).
- **On a copy of your kept scans**, through the window's own Python side:
  S1E3 gets Dean (0.97) and Sammy (0.95), S1E1's names stay as you typed
  them, other shows get nothing, and nothing outside the copy was touched.
- **In a browser.** The real page in headless Chromium, with a stand-in for
  the Python side. A scan arriving said "Named Jamie and Sam, as in your
  other videos.", showed "Jamie" and "Jamie?" on the cards and refreshed the
  People panel. Opening a tab did the same. No script errors. That was
  on 16 December. The page changes from 30 December (the line under the
  cards, and the People panel redrawing when a tab behind is named) were
  only checked for script errors. There is no browser to drive on this
  Mac now.

What I couldn't check: **the real window**. Please try it there (see the
note on trying it below).

## Trying it

- The window runs whatever branch the repository folder is on. The 2am
  nightly run puts it back on `main` every night, so check it's on this
  branch before you open FluxCutter.
- The Supernatural and Cyberpunk episodes you tried it on aren't on this
  Mac any more, and a kept scan is only found for the file it was made
  from. The test videos work instead, though the window won't find their
  kept scans either, so each one scans from the start: a few minutes per
  episode. Scan `assets/test-videos/animation5.mp4` as animation, name the
  blond boy and the goggles girl, then scan `animation6.mp4`. Their names
  should be on their cards, with "?" on their second cards.
- On S1E2 and Cyberpunk S2E10, the names I quoted on 16 December won't
  show: you'd already typed them there by hand, so nothing is left to name.

## How to undo

Revert this branch's commits. Names already put on cards stay on them; clear
any you don't want, as with a name you typed.
