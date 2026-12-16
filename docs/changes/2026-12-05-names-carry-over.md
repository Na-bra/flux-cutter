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
- The tests now point every FluxCutter folder at a scratch directory as
  soon as they're imported. Before, a test module imported outside pytest,
  or work left running between two tests, could reach your real folders.
  I couldn't pin down which of those wrote the three. The full suite now
  runs without changing your library.

**Sam and Sammy.** You named the younger brother "Sam" in S1E1 and "Sammy"
in S1E2. As two names, they compete for his card. On S1E3, "Sammy" wins
narrowly (0.95 against 0.88), so he gets that name. Merge them in **People**
(**Merge into…**) so he has one name everywhere.

## What you'll see now

- **Clear matches are named for you** in the Video view, when a scan
  arrives and when you open a tab. The status line says who: "Named Jamie
  and Sam, as in your other videos." The People panel updates, and the
  name is saved with the video like a name you typed.
- **Their other cards ask.** If the same person is split over more cards,
  those show "Jamie?". **That's them** names it, and then **Merge** joins
  them.
- **Weaker matches still ask**, as before.
- **A wrong name is undone by clearing or renaming the card.** That name
  isn't put back on that card, and it isn't offered there either.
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
  clearing an automatic name keeps it off. The full suite passes.
- **In a browser.** The real page in headless Chromium, with a stand-in for
  the Python side. A scan arriving said "Named Jamie and Sam, as in your
  other videos.", showed "Jamie" and "Jamie?" on the cards and refreshed the
  People panel. Opening a tab did the same. No script errors.

What I couldn't check: **the real window**. Please name someone in one tab
and open another episode's tab.

## How to undo

Revert this branch's commits. Names already put on cards stay on them; clear
any you don't want, as with a name you typed.
