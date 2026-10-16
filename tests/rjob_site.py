"""Explicit rjob deployment values for tests; the backend has no defaults for them."""

RJOB_SITE = {
    "charged_group": "fixture_gpu",
    "image": "registry.example.test/fixture/rjob-worker:1",
    "ssh_gateway": "gateway.example.test",
    "ssh_namespace": "fixture-namespace",
    "ssh_cluster_user": "fixture-user",
    "rsi_host_root": "/nonexistent/rsi-fixture/runs",
    "rsi_gpfs_prefix": "gpfs://fixture/rsi/runs",
}


def rjob_site(**options):
    """Backend options: the fixture deployment values, overridden by ``options``."""
    return {**RJOB_SITE, **options}
