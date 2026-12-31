"""Tests imported as this package never reach the user's own FluxCutter folders.

conftest.py gives every test fresh folders of its own, but only while a test
runs: between tests, in a thread a test left behind, or when a test module
is imported outside pytest, the folders fell back to the real ones. Three
made-up people with three-number faces reached a real people library that
way, and every live-action suggestion failed on them (#77). So the moment
this package is imported, the folders a test writes -- scans (with their
shots, fingerprints and folder answers), the people library, the window's
settings and the macOS development bundle -- point at a scratch directory.

What it cannot cover: a test file imported by its bare name, with `tests/`
itself on the path, never imports this package. The model cache is left
alone on purpose: it is a download cache, and the tests that touch it
choose their own folder.
"""

import os
import tempfile

_SCRATCH = tempfile.mkdtemp(prefix="fluxcutter-tests-")
for _name in (
    "FLUXCUTTER_SCAN_DIR",
    "FLUXCUTTER_PEOPLE_DIR",
    "FLUXCUTTER_SETTINGS_DIR",
    "FLUXCUTTER_DEV_BUNDLE_DIR",
):
    os.environ[_name] = os.path.join(_SCRATCH, _name.removeprefix("FLUXCUTTER_").lower())
