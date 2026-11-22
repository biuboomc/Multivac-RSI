"""Bounded workspace input snapshots shared by Agent operation services."""
from pathlib import Path, PurePosixPath
from multivac_rsi.task_actions import TaskActionError


def workspace_relative(value):
    if (not isinstance(value,str) or not value or '\\' in value or ':' in value or '\0' in value
            or PurePosixPath(value).is_absolute() or '..' in PurePosixPath(value).parts
            or value!=PurePosixPath(value).as_posix() or value=='.'):
        raise TaskActionError('input paths must be canonical workspace-relative paths')
    return PurePosixPath(value)


def snapshot_workspace_input(artifacts,workroot,value,max_bytes):
    relative=workspace_relative(value);root=Path(workroot).resolve(strict=True);path=root/str(relative)
    current=root
    for part in relative.parts:
        current=current/part
        if current.is_symlink():raise TaskActionError('input cannot contain links')
    if not path.exists() or not path.resolve().is_relative_to(root):raise TaskActionError('input is outside its workspace or missing')
    return artifacts.add_path(path,source_root=root,max_bytes=max_bytes)
