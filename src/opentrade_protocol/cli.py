"""Command-line protocol self-check (`opentrade-verify`) covering sync & full-duplex standards."""

from __future__ import annotations

import json
import sys

from .duplex import DUPLEX_PROTOCOL_VERSION, HalfDuplexAdapter
from .interfaces import FlatPolicy, RandomControlPolicy
from .schema import SCHEMA_VERSION
from .verify import verify_duplex_compliance, verify_policy_compliance


def main() -> int:
    sync_reports = []
    duplex_reports = []
    ok = True
    for pol in (FlatPolicy(), RandomControlPolicy(seed=7)):
        rep = verify_policy_compliance(pol)
        sync_reports.append(
            {
                "model_id": rep.model_id,
                "passed": rep.passed,
                "tested_universes": list(rep.tested_universes),
                "max_future_corruption_diff": rep.max_future_corruption_diff,
                "errors": rep.errors,
            }
        )
        ok = ok and rep.passed

        drep = verify_duplex_compliance(HalfDuplexAdapter(pol))
        duplex_reports.append(
            {
                "model_id": drep.model_id,
                "passed": drep.passed,
                "ingress_count": drep.ingress_count,
                "egress_count": drep.egress_count,
                "overlapped_io": drep.overlapped_io,
                "wire_roundtrip_ok": drep.wire_roundtrip_ok,
                "errors": drep.errors,
            }
        )
        ok = ok and drep.passed

    print(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "duplex_protocol_version": DUPLEX_PROTOCOL_VERSION,
                "passed": ok,
                "sync_reports": sync_reports,
                "duplex_reports": duplex_reports,
            },
            indent=2,
        )
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
