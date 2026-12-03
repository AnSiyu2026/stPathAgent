"""Source-checkout entry point. Installed packages also provide `stpathagent`."""
from pathology_agent.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
