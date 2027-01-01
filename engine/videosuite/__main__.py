"""``python -m videosuite``: run the VideoSuite command line (see videosuite.cli)."""

import os
import sys

# ``python -m`` puts the caller's current folder first on the import path; the engine modules (remux_planner, axis_scoring,
# dolby_vision_analyzer) are imported lazily, so the package root must win over whatever folder the user happens to be in.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from videosuite.cli import main

sys.exit(main())
