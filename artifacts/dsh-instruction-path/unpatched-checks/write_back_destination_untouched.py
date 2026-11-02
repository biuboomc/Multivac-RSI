"""Against the unpatched write_back: does a refused write-back leave the destination alone?"""
import sys, tempfile, shutil
from pathlib import Path
sys.path.insert(0, "src")
from rsiplat.improvement_object import (ObjectDeclaration, ObjectKind, ObjectPart,
                                        PartRole, VersionLedger)
from rsiplat.write_back import WriteBackError, WriteBackTarget, write_back

tmp = Path(tempfile.mkdtemp())
run = tmp / "run"
(run / "skills").mkdir(parents=True)
(run / "skills" / "lut6.md").write_text("first\n", encoding="utf-8")
(run / "runtime.json").write_text("{}", encoding="utf-8")
decl = ObjectDeclaration(object_id="h", kind=ObjectKind.HARNESS, parts=(
    ObjectPart(name="skills", role=PartRole.SKILL, location="skills", mutable=True),
    ObjectPart(name="runtime", role=PartRole.RUNTIME, location="runtime.json")))
version = VersionLedger(run / "objects").commit_boundary(decl, run, produced_by="round/1/change/0")

real = tmp / "real"
(real / "skills").mkdir(parents=True)
(real / "skills" / "shipping.md").write_text("what the harness ships today\n", encoding="utf-8")
(run / "skills" / "lut6.md").write_text("changed after the version\n", encoding="utf-8")
try:
    write_back(version, WriteBackTarget(object_id="h", destination=str(real), parts=("skills",)))
    print("UNEXPECTED: no refusal")
except WriteBackError as e:
    print("refused:", str(e)[:70])
listing = sorted(p.name for p in (real / "skills").iterdir())
print("destination now holds:", listing)
print("VERDICT:", "destination untouched" if listing == ["shipping.md"]
      else "DESTINATION WAS MODIFIED BY A REFUSED WRITE-BACK")
shutil.rmtree(tmp, ignore_errors=True)
