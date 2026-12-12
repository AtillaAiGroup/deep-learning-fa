"""Allow ``python -m deep_learning_fa`` as an alias for ``atillai-dl``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
