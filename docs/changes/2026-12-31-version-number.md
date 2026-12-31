# The app says its real version again

**Status:** waiting for review.

## What changed

`app/__init__.py` now says **1.20.0**, the version you released on
5 December. It had said **1.15.1** since 28 September. The version was never
raised for v1.16.0, v1.17.0, v1.18.0, v1.19.0 or v1.20.0. I checked the
file at each of those tags, and every one says 1.15.1.

This is the only place the version is written down. Two things read it:

- **The Mac app's version**, shown in **About FluxCutter** and in Finder's
  **Get Info**. The builds attached to v1.16.0 through v1.20.0 all call
  themselves 1.15.1.
- **A note in each kept scan** of which version made it. Nothing reads the
  note back: it's there for working out problems later.

## What it does to your videos and scans

Nothing. Since 1.9.x the version is no longer part of a kept scan's key, so
changing it doesn't make anything rescan
(`tests/test_scans.py::test_the_app_version_no_longer_decides_the_key`). New
scans will note 1.20.0, and scans you already have keep the note they have.

## The next release

Raise the version in `app/__init__.py` before you tag. Whether a release is
a patch or a minor is your call, so no test checks the number itself.

**An idea, not done:** the build that runs when you push a tag could stop
if the tag and `app/__init__.py` disagree, so this can't happen silently
again. The catch is that a release you forgot to bump wouldn't build until
you fixed it. Tell me if you want that.

## How to undo

Revert this branch's commit.
