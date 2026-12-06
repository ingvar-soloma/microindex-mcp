"""Allow running `python3 -m tools.ag_analytics`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
