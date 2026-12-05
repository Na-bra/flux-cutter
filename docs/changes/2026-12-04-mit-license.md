# FluxCutter is under the MIT License

**Status:** on branch `chore/mit-license`, waiting for you to merge.

## What changed

- **`LICENSE`** at the top of the repository: the standard MIT License,
  copyright 2026 Oluwajomiloju Ajani. Anyone may use, copy, change and share
  FluxCutter's code, including commercially, as long as the notice stays
  with it. It comes with no warranty.
- **A License section at the end of `README.md`**, saying so and pointing at
  the file. GitHub also shows the license on the repository page once this
  is on `main`.

## One thing the license doesn't cover

The face models aren't part of FluxCutter's code. They're downloaded the
first time they're needed (`app/models.py`), and each keeps its authors' own
license. The one to know about is **InsightFace's** (the live-action face
recogniser): its models are released for **non-commercial research use
only**. The MIT License on your code doesn't change that, so if FluxCutter is
ever sold or used commercially, that model's terms need checking first, or
the model replacing. The README says this too.

## How to undo

Revert this branch's commit.
