"""Isolated loading of a trusted, digest-bound task plugin module set.

Selected intra-plugin imports are rebound to an isolated namespace. Shared
platform imports remain current; no public module or backend registry changes.
This loads executable Host plugins, never Agent candidate code.
"""
import ast
import hashlib
import importlib
import importlib.abc
import importlib.util
import json
from pathlib import Path
import re
import sys
import threading
from types import MappingProxyType,ModuleType

_LOCK=threading.RLock()


def load_plugin_snapshot(root,*,public_package,expected_hashes,entry_modules=None):
    root=Path(root)
    if root.is_symlink() or not root.is_dir():raise ValueError('invalid plugin snapshot directory')
    if not isinstance(public_package,str) or not re.fullmatch(r'[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*',public_package):
        raise ValueError('invalid plugin namespace')
    if not isinstance(expected_hashes,dict) or not expected_hashes:raise ValueError('plugin snapshot needs module digests')
    blobs={}
    for name,digest in expected_hashes.items():
        if not re.fullmatch(r'[A-Za-z_]\w*',name) or not isinstance(digest,str) or not re.fullmatch(r'[0-9a-f]{64}',digest):
            raise ValueError('invalid plugin snapshot identity')
        file=root/(name+'.py')
        if file.is_symlink() or not file.is_file():raise ValueError('plugin snapshot member is missing or linked')
        data=file.read_bytes()
        if hashlib.sha256(data).hexdigest()!=digest:raise ValueError('plugin snapshot content differs')
        blobs[name]=data
    identity=hashlib.sha256(json.dumps({'root':str(root.resolve()),'package':public_package,'modules':expected_hashes},sort_keys=True).encode()).hexdigest()
    namespace='_rsiplat_plugin_'+identity[:24]
    entries=tuple(expected_hashes if entry_modules is None else entry_modules)
    if not entries or any(name not in blobs for name in entries):raise ValueError('snapshot entry module is not declared')
    replacements={public_package+'.'+name:namespace+'.'+name for name in blobs}
    class Rebind(ast.NodeTransformer):
        def visit_ImportFrom(self,node):
            if node.level==0 and node.module in replacements:node.module=replacements[node.module]
            return node
        def visit_Import(self,node):
            for entry in node.names:
                if entry.name in replacements:
                    if not entry.asname:raise ValueError('pinned dotted imports require an explicit alias')
                    entry.name=replacements[entry.name]
            return node
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,module):
            name=module.__name__.rsplit('.',1)[1];file=root/(name+'.py')
            module.__file__=str(file);module.__snapshot_sha256__=expected_hashes[name]
            tree=Rebind().visit(ast.parse(blobs[name],filename=str(file)))
            exec(compile(ast.fix_missing_locations(tree),str(file),'exec'),module.__dict__)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,fullname,path=None,target=None):
            if fullname.startswith(namespace+'.') and fullname.rsplit('.',1)[1] in blobs:
                return importlib.util.spec_from_loader(fullname,Loader())
            return None
    with _LOCK:
        if namespace in sys.modules and all(namespace+'.'+name in sys.modules for name in entries):
            return MappingProxyType({name:sys.modules[namespace+'.'+name] for name in entries})
        before={name for name in sys.modules if name==namespace or name.startswith(namespace+'.')}
        if namespace not in sys.modules:
            package=ModuleType(namespace);package.__path__=[];sys.modules[namespace]=package
        finder=Finder();sys.meta_path.insert(0,finder)
        try:
            modules={name:importlib.import_module(namespace+'.'+name) for name in entries}
        except BaseException:
            for name in list(sys.modules):
                if name not in before and (name==namespace or name.startswith(namespace+'.')):sys.modules.pop(name,None)
            raise
        finally:sys.meta_path.remove(finder)
    return MappingProxyType(modules)
