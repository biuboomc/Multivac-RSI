"""Run-scoped, Host-bound model names; raw references are not public selectors."""
from rsiplat.task_actions import TaskActionError


class CandidateCatalog:
    def __init__(self,models=None,resolvers=None):
        self._models=dict(models or {});self._resolvers=dict(resolvers or {})
        if not self._models and not self._resolvers:raise ValueError('candidate catalog must declare sources')
        if any(not isinstance(key,str) or not key or '/' in key or '\\' in key or key in {'.','..'} for key in (*self._models,*self._resolvers)):
            raise ValueError('candidate source names must be single identifiers')
        if any(not callable(value) for value in self._resolvers.values()):raise TypeError('candidate resolvers must be callable')

    def describe(self):return {'models':sorted(self._models),'source_prefixes':sorted(self._resolvers)}

    def resolve(self,identifier):
        if not isinstance(identifier,str):raise TaskActionError('model source must be a declared name')
        if identifier in self._models:return self._models[identifier]
        prefix,separator,name=identifier.partition('/')
        if not separator or not name or '/' in name or '\\' in name or name in {'.','..'} or prefix not in self._resolvers:
            raise TaskActionError('model source is not authorized in this run')
        return self._resolvers[prefix](name)
