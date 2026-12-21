import asyncio
import sys

import psycopg

from packages.core.settings import load_environment
from packages.observability.store import TraceStore


def main() -> int:
    try:
        store = TraceStore(load_environment())
        asyncio.run(store.migrate())
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 1
    except (OSError, psycopg.Error):
        print("Cannot apply migrations. Check PostgreSQL readiness and database configuration.", file=sys.stderr)
        return 1
    print("PostgreSQL migrations are current.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())