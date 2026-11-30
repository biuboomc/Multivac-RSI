"""Explicit operator CPU integration validation, separate from research tasks."""
import argparse
import json
import os
from pathlib import Path
import time

from multivac_rsi.compute.backend import BackendState, BackendObservationError, Policy, ResolvedLease, NetworkMode
from multivac_rsi_runtime_rjob.rjob_rlaunch import RjobRlaunchBackend
from multivac_rsi.compute.lease import LeaseSpec, Role, Requester, new_lease_id
from multivac_rsi.protected_runtime import build_protected_runtime
from multivac_rsi.site_profile import load_site
from multivac_rsi_runtime_rjob.deployment import rjob_options


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--image', required=True)
    parser.add_argument('--site', required=True, help='site profile supplying rjob deployment values')
    args = parser.parse_args()
    run = Path(args.run_dir)
    run.mkdir(mode=0o700)  # Refuse overwriting any prior validation/run.
    document = {'kind': 'operator-cpu-boundary-validation', 'gpu_requests': 0,
        'paid_api_requests': 0, 'image': args.image, 'queue_timeout_s': 172800,
        'execution_timeout_s': 7200, 'stage': 'preparing'}
    def record(**values):
        document.update(values)
        temporary = run/'status.tmp'
        temporary.write_text(json.dumps(document, indent=2)+'\n')
        os.replace(temporary, run/'status.json')
    backend = RjobRlaunchBackend(**{**rjob_options(load_site(args.site)), 'image': args.image},
        rsi_host_root=run, ready_timeout_s=172800, worker_python='/usr/bin/python3',
        max_gpu_per_lease=0, worker_bootstrap_capabilities=['SYS_ADMIN'])
    request = ResolvedLease(new_lease_id(), LeaseSpec(Role.ENV,args.image,7200,gpu=0,cpu=2,mem_gb=4),
        Policy(NetworkMode.OPEN), Requester.HOST, 'worker-boundary-validation', run.name)
    source_root = Path(__file__).parents[2]/'src'/'multivac_rsi'
    files = {'src/multivac_rsi/'+path.relative_to(source_root).as_posix():path.read_bytes()
        for path in source_root.rglob('*.py')}
    bundle = build_protected_runtime(files)
    archive = run/(bundle.sha256+'.tar.gz')
    archive.write_bytes(bundle.payload)
    probe_source = Path(__file__).with_name('worker_node_boundary_probe.py').read_text()
    record(runtime_sha256=bundle.sha256)
    handle = None
    try:
        handle = backend.provision(request)
        record(stage='queued', handle=str(handle), controller_pid=os.getpid())
        deadline = time.monotonic()+172800
        while time.monotonic()<deadline:
            try:
                state = backend.status(handle)
            except BackendObservationError:
                record(observation='temporarily-unavailable')
                time.sleep(5)
                continue
            record(observation=state.value)
            if state==BackendState.RUNNING:
                break
            if state in {BackendState.EXITED,BackendState.GONE,BackendState.PREEMPTED}:
                raise RuntimeError('original validation resource ended before readiness')
            time.sleep(5)
        else:
            raise TimeoutError('48h validation queue deadline reached')
        job = backend._job(handle)
        backend._check_credential_boundary(job)
        remote = '/tmp/multivac-rsi-runtime-'+bundle.sha256[:16]+'.tar.gz'
        backend.copy_in(handle,str(archive),remote)
        installed = backend.install_platform_runtime(handle,remote,bundle.sha256,bundle.root)
        assert installed.ok, 'protected validation runtime installation failed'
        record(stage='probing', runtime_sha256=bundle.sha256, replica=job.replica)
        channel = backend._channel_for(job)
        raw = getattr(channel,'inner',channel)
        try:
            result = raw.run([job.boundary_python,'-I','-S','-c',probe_source,bundle.root],120)
            record(probe_exit_code=result.exit_code, probe_stdout=result.stdout, probe_stderr=result.stderr)
            assert result.ok, 'native worker boundary probe failed'
            record(stage='passed', native=json.loads(result.stdout))
        finally:
            channel.close()
    except Exception as error:
        record(stage='failed', error_type=type(error).__name__)
        raise
    finally:
        if handle is not None:
            released = backend.destroy(handle)
            record(released=True, release_state=released.final_state.value)


if __name__ == '__main__':
    main()
