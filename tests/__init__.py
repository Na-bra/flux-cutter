"""Nothing imported from here reaches the user's own FluxCutter folders.

conftest.py gives every test fresh folders of its own, but only while a test
runs: between tests, in a thread a test left behind, or when a test module
is imported outside pytest, the folders fell back to the real ones. Three
made-up people with three-number faces reached a real people library that
way, and every live-action suggestion failed on them (#77). So the moment
anything here is imported, the folders point at a scratch directory.
"""

import os
import tempfile

_SCRATCH = tempfile.mkdtemp(prefix="fluxcutter-tests-")
for _name in ("FLUXCUTTER_SCAN_DIR", "FLUXCUTTER_PEOPLE_DIR", "FLUXCUTTER_SETTINGS_DIR"):
    os.environ[_name] = os.path.join(_SCRATCH, _name.rsplit("_", 2)[1].lower())
