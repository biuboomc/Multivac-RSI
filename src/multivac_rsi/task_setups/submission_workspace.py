"""Public Compute workspace binding and safe Agent-facing staging metadata."""
import json
from pathlib import Path,PurePosixPath


def resolve_submission_workspace(host,compute,lease):
    root=Path(compute.host_mount_path(lease)).resolve(strict=True)
    if not root.is_dir() or root.parent!=host.run_dir.resolve():
        raise ValueError('evaluation workspace must be a separate direct run child')
    public=compute.agent_mount_path(lease)
    if (not isinstance(public,str) or not public or public=='/' or public.startswith('//')
        or not PurePosixPath(public).is_absolute() or public!=PurePosixPath(public).as_posix()
        or '..' in PurePosixPath(public).parts
        or any(char in public for char in ('\\','\0','\n','\r'))):
        raise ValueError('invalid Agent submission workspace mapping')
    return root,public


def publish_submission_workspace(stage,public,*,staging_prefix=None):
    """Remap adapter-owned path hints; never rewrite published source rules."""
    rsi=Path(stage)/'.rsi';rsi.mkdir(parents=True,exist_ok=True)
    brief=rsi/'opening_brief.md'
    text=brief.read_text(encoding='utf-8') if brief.is_file() else ''
    if staging_prefix:
        text=text.replace(staging_prefix,public)
        inventory=rsi/'inventory.json'
        if inventory.is_file():
            def remap(value):
                if isinstance(value,str) and (value==staging_prefix or value.startswith(staging_prefix+'/')):
                    return public+value[len(staging_prefix):]
                if isinstance(value,dict):return {key:remap(item) for key,item in value.items()}
                if isinstance(value,list):return [remap(item) for item in value]
                return value
            inventory.write_text(json.dumps(remap(json.loads(inventory.read_text())),indent=2)+'\n',encoding='utf-8')
    brief.write_text(text+'\n\nSubmission workspace: '+json.dumps(public)+
        '. Write candidate files under this directory. Submit paths relative to this directory, '
        'without its prefix. The harness current directory can differ.\n',encoding='utf-8')
    (rsi/'submission_workspace.json').write_text(json.dumps({
        'schema_version':'multivac_rsi.submission_workspace.v1','workspace':public,
        'path_mode':'workspace_relative'},indent=2)+'\n',encoding='utf-8')
