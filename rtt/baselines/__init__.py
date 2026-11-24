from .predictors import build  # noqa: F401


class _Registry:
    def __getitem__(self, spec):
        return lambda: build(spec)


REGISTRY = _Registry()
