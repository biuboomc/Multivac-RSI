"""Scope receipts to a request; unknown measurements remain unknown."""
from concurrent.futures import ThreadPoolExecutor
from multivac_rsi.compute.lease import LeaseReceipt,LeaseId,Role,LeaseState,Usage
from multivac_rsi.service_receipts import ReceiptCapture


def receipt(name,usage):
    return LeaseReceipt(LeaseId(name),Role.INFER,LeaseState.RELEASED,0,0,1,0,usage,False)


def test_parallel_scopes_do_not_mix_and_duplicate_release_is_not_double_counted():
    class Compute:
        def release(self,lease):return receipt(lease,Usage(wall_s=1,gpu_s=0,peak_mem_gb=2))
    one,two=ReceiptCapture(Compute()),ReceiptCapture(Compute())
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda pair:pair[0].compute.release(pair[1]),[(one,'one'),(two,'two')]))
    one.compute.release('one')
    assert one.project()['usage']['wall_s']==1
    assert [r['lease'] for r in one.project()['resource_receipts']]==['one']
    assert [r['lease'] for r in two.project()['resource_receipts']]==['two']


def test_usage_sums_durations_takes_peaks_and_preserves_missing_measurements():
    capture=ReceiptCapture(None)
    assert capture.project()=={'usage':None,'resource_receipts':[]}
    capture.record(receipt('one',Usage(wall_s=2,gpu_s=None,peak_mem_gb=4)))
    capture.record(receipt('two',Usage(wall_s=3,gpu_s=0,peak_mem_gb=2)))
    result=capture.project()
    assert result['usage']['wall_s']==5 and result['usage']['peak_mem_gb']==4
    assert result['usage']['gpu_s'] is None and result['usage']['gpu_idle_s'] is None
