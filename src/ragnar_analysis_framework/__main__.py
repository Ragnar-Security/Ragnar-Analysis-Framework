"""`python -m ragnar_analysis_framework` shim.

Delegates to `headless.cli.main`, which today dispatches to the
`features` subcommand. Additional subcommands belong there.
"""

from __future__ import annotations

import sys

from ragnar_analysis_framework.headless.cli import main

if __name__ == "__main__":
    sys.exit(main())
