"""Identity of a vector space, independent of its on-disk container format."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields


class UnidentifiedModelError(ValueError):
    """The model can embed in memory but cannot identify persisted vectors."""


@dataclass(frozen=True)
class FeatureManifest:
    feature_schema: str
    representation: str
    preprocessing: str
    model: str
    model_version: str
    seed: int | None
    dim: int

    def __post_init__(self) -> None:
        for key in ('feature_schema', 'representation', 'preprocessing', 'model', 'model_version'):
            value = getattr(self, key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'feature manifest requires a nonempty {key}')
        if type(self.dim) is not int or self.dim <= 0:
            raise ValueError('feature manifest dim must be a positive integer')
        if self.seed is not None and type(self.seed) is not int:
            raise ValueError('feature manifest seed must be an integer or null')

    @classmethod
    def for_model(cls, model) -> FeatureManifest:
        from .embeddings import FeatureHashEmbedding

        # A subclass can override embed_one while inheriting name, seed and dim.
        # Only the actual baseline gets its manifest without an explicit declaration.
        if type(model) is FeatureHashEmbedding:
            return cls('function-features-v1', 'vector', 'blake2b-scalar-op-histograms-l2-v1',
                       model.name, '1', model.seed, model.dim)
        describe = getattr(model, 'artifact_manifest', None)
        if not callable(describe):
            raise UnidentifiedModelError('persisted embeddings require an explicit artifact_manifest()')
        manifest = describe()
        if (not isinstance(manifest, cls) or manifest.model != model.name
                or manifest.dim != model.dim):
            raise ValueError('artifact manifest does not describe the active model')
        return manifest

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping) -> FeatureManifest:
        if not isinstance(data, Mapping) or set(data) != {f.name for f in fields(cls)}:
            raise ValueError('missing or unexpected feature manifest fields; rebuild the artifact')
        return cls(**data)

    def require_match(self, other: FeatureManifest) -> None:
        """Reject incompatible persisted vectors before scoring or prediction."""
        for field in fields(self):
            name = field.name
            expected, actual = getattr(self, name), getattr(other, name)
            if expected != actual:
                raise ValueError(f'incompatible feature manifest: {name} expected {expected!r}, got {actual!r}')
