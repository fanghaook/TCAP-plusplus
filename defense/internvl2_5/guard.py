"""ms-swift plugin for the TCAP++ trainer."""

import sys
from pathlib import Path

from swift.llm import MODEL_MAPPING
from swift.llm.model.model import internlm as _internlm_loader
from transformers import GenerationConfig, GenerationMixin

from swift.trainers.trainer_factory import TrainerFactory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tcappp.trainer import GuardedAttentionTrainer as BaseTrainer


def _patch_legacy_generate(model):
    """Expose generate before ms-swift proxies InternVL's language model."""
    language_model = model.language_model
    cls = language_model.__class__
    if not issubclass(cls, GenerationMixin):
        cls.__bases__ = cls.__bases__ + (GenerationMixin,)
    if getattr(language_model, "generation_config", None) is None:
        language_model.generation_config = GenerationConfig.from_model_config(language_model.config)


_original_use_submodel_func = _internlm_loader.use_submodel_func
if not getattr(_original_use_submodel_func, "_guard_generation_compat", False):

    def _compatible_use_submodel_func(model, submodel_name, func_list=None):
        _patch_legacy_generate(model)
        return _original_use_submodel_func(model, submodel_name, func_list)

    _compatible_use_submodel_func._guard_generation_compat = True
    _internlm_loader.use_submodel_func = _compatible_use_submodel_func


# InternVLChatModel.__init__ defaults to use_flash_attn=True and overwrites the
# nested InternLM2 config. In ms-swift 3.12, --attn_impl eager updates only the
# config, so pass the remote-code constructor flag explicitly during training.
_internvl_model_meta = MODEL_MAPPING.get("internvl2_5")
if _internvl_model_meta is None:
    raise RuntimeError("ms-swift does not register the internvl2_5 model type")
_original_internvl_loader = _internvl_model_meta.get_function
if not getattr(_original_internvl_loader, "_guard_forces_eager", False):

    def _load_internvl_eager(model_dir, model_info, model_kwargs, load_model=True, **kwargs):
        model_kwargs = dict(model_kwargs)
        model_kwargs["use_flash_attn"] = False
        return _original_internvl_loader(
            model_dir, model_info, model_kwargs, load_model=load_model, **kwargs)

    _load_internvl_eager._guard_forces_eager = True
    _internvl_model_meta.get_function = _load_internvl_eager

class GuardedAttentionTrainer(BaseTrainer):
    image_token = "<IMG_CONTEXT>"
    image_end_token = "</img>"
    legacy_attention = True


TrainerFactory.TRAINER_MAPPING["causal_lm"] = "guard.GuardedAttentionTrainer"
