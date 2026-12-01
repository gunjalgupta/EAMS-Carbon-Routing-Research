
from eams.cli import synthetic_scenario


def feasible_scenario(U=3, S=20, R=6, seed=3):
    """Synthetic scenario with deliberately permissive SLOs.

    Used only for tests of routing mechanics, not for
    evaluating realistic latency performance.
    """
    sc = synthetic_scenario(U=U, S=S, R=R, seed=seed)

    # Modify the underlying Service objects.
    # sc.slo_ms may be a computed property.
    for service in sc.services:
        service.slo_p95_ms = 1000.0

    return sc
