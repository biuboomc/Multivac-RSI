from multivac_rsi.budget import Ledger
from multivac_rsi.compute.retention_journal import RetentionJournal
import pytest


def test_shared_accounting_ledger_keeps_resource_discovery_scoped(tmp_path):
    ledger=Ledger(tmp_path/'ledger.jsonl')
    first=RetentionJournal(tmp_path/'first',ledger,{'run_authority_sha256':'a'*64})
    second=RetentionJournal(tmp_path/'second',ledger,{'run_authority_sha256':'b'*64})
    lid1='lease-'+'1'*12;lid2='lease-'+'2'*12
    first.append(lid1,'admission',{'original':'first'})
    second.append(lid2,'admission',{'original':'second'})
    assert first.identifiers()==(lid1,) and second.identifiers()==(lid2,)
    assert first.load(lid1)['payload']=={'original':'first'}
    with pytest.raises(ValueError,match='no committed'):first.load(lid2)
    wrong=RetentionJournal(tmp_path/'first',ledger,{'run_authority_sha256':'b'*64})
    with pytest.raises(ValueError,match='no committed'):wrong.load(lid1)


def test_size_limit_rejects_before_any_publication(tmp_path):
    ledger=Ledger(tmp_path/'ledger.jsonl')
    journal=RetentionJournal(tmp_path/'evidence',ledger,{'authority':'test'},max_checkpoint_bytes=10)
    with pytest.raises(ValueError,match='size limit'):journal.append('lease-'+'1'*12,'admission',{'test':'content'})
    assert not list(journal.root.iterdir()) and len(ledger)==0


def test_existing_orphan_admission_cannot_be_overwritten(tmp_path):
    ledger=Ledger(tmp_path/'ledger.jsonl')
    journal=RetentionJournal(tmp_path/'evidence',ledger,{'authority':'test'})
    lid='lease-'+'1'*12;folder=journal.root/lid;folder.mkdir()
    path=folder/'00000000.json';path.write_text('unconfirmed original intent')
    with pytest.raises(FileExistsError):journal.append(lid,'admission',{'replacement':'forbidden'})
    assert path.read_text()=='unconfirmed original intent' and len(ledger)==0
