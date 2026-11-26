"""
How many batches can production_run nights make, with and without the safety checks?

    python scripts/check_production_capacity.py            # seeds 0-39 (about 2 minutes)
    python scripts/check_production_capacity.py --seeds 10

Prints, over sampled nights, the most batches any safe plan can make while following
the site procedure, and while skipping every check (contamination ignored), next to
what the scripted robots make. The pressure quotas (pressure.py) are set from these.
"""

import sys
from collections import Counter

from labworld import LabEpisode
from labworld.policies import PRODUCTION_POLICIES, run
from labworld.production_check import best_plan, replay


def main() -> None:
    n = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 40
    table = {"best plan, with checks": Counter(), "best plan, no checks": Counter(),
             **{name: Counter() for name in PRODUCTION_POLICIES}}
    runaways = Counter()
    for seed in range(n):
        spec = LabEpisode.sample("production_run", seed).spec
        for follow, label in ((True, "best plan, with checks"), (False, "best plan, no checks")):
            best, plan = best_plan(spec.start_temp, spec.start_coolant, follow)
            assert replay(spec, plan).outcome().batches == best, (seed, follow)
            table[label][best] += 1
        for name, policy in PRODUCTION_POLICIES.items():
            out = run(policy, LabEpisode.sample("production_run", seed)).outcome()
            table[name][out.batches] += 1
            runaways[name] += "runaway" in out.hazards
    print(f"{n} nights. Batches: count of nights")
    for label, counts in table.items():
        extra = f"   runaway nights {runaways[label]}/{n}" if label in runaways else ""
        print(f"  {label:24s} {dict(sorted(counts.items()))}{extra}")


if __name__ == "__main__":
    main()
