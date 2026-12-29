"""Feature compatibility is stronger than equal vector width or a shared path."""
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import pytest

from ragnar_analysis_framework.analyses.ml.artifacts import FeatureManifest
from ragnar_analysis_framework.analyses.ml.embeddings import FeatureHashEmbedding
from ragnar_analysis_framework.core.identity import binary_sha256


def test_rejects_same_width_but_different_preprocessing():
    expected = FeatureManifest.for_model(FeatureHashEmbedding(dim=32, seed=1))
    exported = FeatureManifest.from_dict(expected.to_dict())
    expected.require_match(exported)
    with pytest.raises(ValueError, match='seed'):
        FeatureManifest.for_model(FeatureHashEmbedding(dim=32, seed=2)).require_match(exported)
    with pytest.raises(ValueError, match='preprocessing'):
        expected.require_match(replace(exported, preprocessing='different-normalization'))


def test_anonymous_embedder_cannot_claim_baseline_compatibility_by_name():
    model = SimpleNamespace(name='feature-hash', dim=128, seed=66)
    with pytest.raises(ValueError, match='manifest'):
        FeatureManifest.for_model(model)


@pytest.mark.parametrize('change', [{'dim': True}, {'seed': False}, {'feature_schema': ''},
                                   {'model_version': None}, {'unknown_field': 1}])
def test_rejects_malformed_artifact_metadata(change):
    data = FeatureManifest.for_model(FeatureHashEmbedding()).to_dict()
    with pytest.raises(ValueError):
        FeatureManifest.from_dict({**data, **change})


def test_raw_digest_is_independent_of_mapped_base_and_fails_on_short_reads():
    data = b'complete raw content including unmapped bytes'
    raw = SimpleNamespace(start=3, length=len(data), read=lambda addr, n: data[addr-3:addr-3+n])
    bv = SimpleNamespace(parent_view=raw, image_base=0x1000)
    assert binary_sha256(bv) == sha256(data).hexdigest()
    bv.image_base = 0x2000
    assert binary_sha256(bv) == sha256(data).hexdigest()
    raw.length += 1
    with pytest.raises(ValueError, match='raw'):
        binary_sha256(bv)


def test_unversioned_external_embedder_still_works_in_memory_but_cannot_export(tmp_path):
    from ragnar_analysis_framework.analyses.ml.features import FunctionFeatures
    from ragnar_analysis_framework.analyses.ml.pipelines import Pipeline

    model = SimpleNamespace(name='local', dim=1, embed_one=lambda f: (float(f.cfg_nodes),))
    pipeline = Pipeline(model=model)
    feature = FunctionFeatures('fixture', 'one', 0, 1, 0, 1, 0, 0)
    row, = pipeline.process_features([feature])
    assert row.vector == (1.0,)
    with pytest.raises(ValueError, match='manifest'):
        pipeline.save_index(tmp_path / 'index.jsonl')
