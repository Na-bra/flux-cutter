# A test that failed now and then on a busy machine no longer does

**Status:** waiting for review.

## What was wrong

One test, the one checking that two exports to the same file name are
refused, sometimes failed when the computer was busy. It didn't mean
anything was broken in FluxCutter: the test asked how many jobs were
waiting before the queue had got round to starting the first export. On a
busy machine that first export could still be counted as waiting.

On `main`, with four copies of the tests running at once, it failed 3 runs
in 8. It had also failed once in a full run of the tests for the
damaged-video change.

## What it does now

The test waits for the first export to start before asking, as the other
queue tests already do. At the end it lets that export finish and checks
that it was written.

## What it does to your videos and scans

Nothing. Only a test changed.

## How it was checked

With four copies running at once, it passed 12 runs in 12. It also takes
under a second now rather than seven, because the held export is let go
instead of timing out.

## How to undo

Revert this branch's commit.
