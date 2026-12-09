"""transformers 5.x parity pins: every load runs eager attention and the PIL image processor, as 4.57.6 did.

No network and no weights: the snapshot is the repository's committed config.json and
preprocessor_config.json, and the model load builds the architecture from that config instead of
reading model.safetensors.
"""

import hashlib
import json
import shutil

import pytest

from conditional_detr_detection_pipeline import pipeline as pipeline_module
from conditional_detr_detection_pipeline.pipeline import (
    DEFAULT_WEIGHTS_DIR,
    MANIFEST_NAME,
    MODEL_ID,
    ConditionalDetrDetectionPipeline,
    load_image_processor,
)

pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

CONFIG_FILES = ("config.json", "preprocessor_config.json")
TRANSFORMERS_5 = int(transformers.__version__.split(".", 1)[0]) >= 5
LOAD_ONLY_KWARGS = ("ignore_mismatched_sizes", "trust_remote_code", "local_files_only")


@pytest.fixture
def config_snapshot(tmp_path, pinned):
    """A pinned, digest-verified snapshot of the committed config files only."""
    files = []
    for name in CONFIG_FILES:
        shutil.copyfile(DEFAULT_WEIGHTS_DIR / name, tmp_path / name)
        data = (tmp_path / name).read_bytes()
        files.append({"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    manifest = {"modelId": MODEL_ID, "revision": pinned, "files": files}
    (tmp_path / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path


@pytest.fixture
def model_from_config(monkeypatch):
    """Replace the checkpoint read with a build from config: the same kwargs, no model.safetensors."""
    from transformers import ConditionalDetrConfig, ConditionalDetrForObjectDetection

    seen = []

    def from_pretrained(cls, location, **kwargs):
        seen.append(dict(kwargs))
        for key in LOAD_ONLY_KWARGS:
            kwargs.pop(key, None)
        return cls(ConditionalDetrConfig.from_pretrained(location, **kwargs))

    monkeypatch.setattr(ConditionalDetrForObjectDetection, "from_pretrained", classmethod(from_pretrained))
    return seen


@pytest.mark.parametrize("class_names", [None, ["sign", "light"]], ids=["coco-head", "re-headed"])
def test_every_model_load_runs_eager_attention(config_snapshot, model_from_config, class_names):
    pipe = ConditionalDetrDetectionPipeline.from_pretrained(
        device="cpu", weights_dir=config_snapshot, class_names=class_names
    )
    assert pipe.model.config._attn_implementation == "eager"
    assert [kw.get("attn_implementation") for kw in model_from_config] == ["eager"]


def test_the_loaded_image_processor_is_the_pil_backend(config_snapshot, model_from_config):
    pipe = ConditionalDetrDetectionPipeline.from_pretrained(device="cpu", weights_dir=config_snapshot)
    expected = "ConditionalDetrImageProcessorPil" if TRANSFORMERS_5 else "ConditionalDetrImageProcessor"
    assert type(pipe.processor).__name__ == expected


@pytest.mark.skipif(not TRANSFORMERS_5, reason="transformers 4.x has only the PIL image processor")
def test_load_image_processor_refuses_a_non_pil_backend(monkeypatch):
    from transformers import AutoImageProcessor, ConditionalDetrImageProcessor

    monkeypatch.setattr(
        AutoImageProcessor,
        "from_pretrained",
        classmethod(lambda cls, location, **kwargs: ConditionalDetrImageProcessor()),
    )
    with pytest.raises(RuntimeError, match="ConditionalDetrImageProcessorPil"):
        load_image_processor(DEFAULT_WEIGHTS_DIR, local_files_only=True)


def test_pins_are_module_constants():
    assert pipeline_module.MODEL_ATTN_IMPLEMENTATION == "eager"


@pytest.mark.parametrize("class_names", [None, ["sign", "light"]], ids=["coco-head", "re-headed"])
def test_use_pretrained_backbone_is_passed_only_on_transformers_4(
    config_snapshot, model_from_config, class_names
):
    # transformers 5.x raises TypeError on this keyword at the real checkpoint load (the config-only build
    # used here accepts any keyword, so the check is on the kwargs the pipeline passes).
    ConditionalDetrDetectionPipeline.from_pretrained(
        device="cpu", weights_dir=config_snapshot, class_names=class_names
    )
    (kwargs,) = model_from_config
    if TRANSFORMERS_5:
        assert "use_pretrained_backbone" not in kwargs
    else:
        assert kwargs["use_pretrained_backbone"] is False

