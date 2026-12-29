"""Command-line protocol self-check (`opentrade-verify`)."""

from __future__ import annotations

import json
import sys

from .interfaces import FlatPolicy, RandomControlPolicy
from .schema import SCHEMA_VERSION
from .verify import verify_policy_compliance


def main() -> int:
    results = []
    ok = True
    for pol in (FlatPolicy(), RandomControlPolicy(seed=7)):
        rep = verify_policy_compliance(pol)
        results.append(
            {
                "model_id": rep.model_id,
                "passed": rep.passed,
                "tested_universes": list(rep.tested_universes),
                "max_future_corruption_diff": rep.max_future_corruption_diff,
                "errors": rep.errors,
            }
        )
        ok = ok and rep.passed

    print(json.dumps({"schema_version": SCHEMA_VERSION, "passed": ok, "reports": results}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
