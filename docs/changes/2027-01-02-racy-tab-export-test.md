# A second test that failed now and then on a busy machine no longer does

**Status:** waiting for review.

## What was wrong

A test checks that an export asked for in one tab cuts that tab's video,
even when you switch to another tab while it runs. It sometimes failed when
the computer was busy. Nothing was broken in FluxCutter. The fake export in
the test finishes at once, and on a busy machine it could finish before
FluxCutter had written its reply saying what was queued. The reply then
listed nothing, and the test tripped over the empty list.

On `main`, with six copies of the tests running at once, it failed 4 runs
in 18. It had also failed in the full runs on three of the bug-fix
branches.

## What it does now

The test holds the export until it has switched to the other tab, then lets
it finish. That is also closer to what the test is about: switching tabs
while an export runs. It now also checks which video the export was handed
(ep2, the tab it was asked for in), not just what the queue called it.

## What it does to your videos and scans

Nothing. Only a test changed.

## How it was checked

With six copies running at once, it passed 24 runs in 24. The window and
queue tests all pass (247).

## How to undo

Revert this branch's commit.
