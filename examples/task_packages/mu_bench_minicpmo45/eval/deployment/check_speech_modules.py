"""Check the actual model YAML's Python references without loading tensors or running YAML."""
import argparse
import hashlib
import json
import pydoc
from pathlib import Path
import re
import sys


def inspect(config, source):
    sys.path[:0] = [str(source), str(source/'third_party/Matcha-TTS')]
    raw = config.read_bytes()
    names = sorted(set(re.findall(r'!(?:new|name|apply):([\w.]+)', raw.decode('utf-8'))))
    if not names:
        raise ValueError('No Python symbols found in the CosyVoice model configuration')
    failures = {}
    for name in names:
        try:
            if pydoc.locate(name) is None:
                failures[name] = 'unresolved symbol'
        except pydoc.ErrorDuringImport as exc:
            failures[name] = str(exc)
    return {'yaml_sha256': hashlib.sha256(raw).hexdigest(), 'symbols': len(names), 'failures': failures}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--source', type=Path, default=Path('/opt/mu-bench/third_party/models/CosyVoice/source'))
    args = parser.parse_args()
    report = inspect(args.config, args.source)
    print(json.dumps(report, indent=2))
    raise SystemExit(1 if report['failures'] else 0)
