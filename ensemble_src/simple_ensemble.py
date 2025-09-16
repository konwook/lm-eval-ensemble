from typing import List
import torch
from transformers import (
    AutoModelForCausalLM, AutoConfig,
    PreTrainedModel, PretrainedConfig,
    GenerationMixin
)
from transformers.modeling_outputs import CausalLMOutputWithPast

from typing import Any
try:
	from transformers.cache_utils import DynamicCache
except Exception:
	DynamicCache = None

def _to_cache(pkv: Any):
    if pkv is None or DynamicCache is None:
        return pkv
    if not isinstance(pkv, tuple):
        return pkv
    if len(pkv) == 0 or all(layer is None for layer in pkv):
        return None
    # Some models return tuples where some layers are None during prefill;
    # build a DynamicCache layer-by-layer, skipping Nones.
    cache = DynamicCache()
    for layer_idx, layer in enumerate(pkv):
        if layer is None:
            continue
        k, v = layer  # must be a (key, value) tuple
        cache.update(k, v, layer_idx=layer_idx)
    return cache


class EnsembleConfig(PretrainedConfig):
    model_type = "ensemble"

    def __init__(self, sub_models: List[str] | None = None, reference_config=None, **kw):
        super().__init__(**kw)
        self.sub_models = list(sub_models or [])
        if reference_config:
            self.__dict__.update(reference_config.to_dict())


class EnsembleForCausalLM(GenerationMixin, PreTrainedModel):
    config_class = EnsembleConfig

    def __init__(self, cfg):
        super().__init__(cfg)
        self.models = torch.nn.ModuleList(
            [AutoModelForCausalLM.from_pretrained(p, torch_dtype=torch.bfloat16, trust_remote_code=True) for p in cfg.sub_models]
        )

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        past_key_values=None,
        use_cache=True,
        **kwargs,
    ):
        # hacky fix to check if past_key_values is None or empty DynamicCache
        if past_key_values is None or len(past_key_values) == 0:
            past_key_values = [None] * len(self.models)

        outputs, next_pasts = [], []
        for m, pkv in zip(self.models, past_key_values):
            o = m(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=_to_cache(pkv),
                use_cache=use_cache,
                **kwargs,
            )
            outputs.append(o)
            if use_cache:
                next_pasts.append(o.past_key_values)

        return CausalLMOutputWithPast(
            logits=torch.stack([o.logits for o in outputs], 0).mean(0),
            past_key_values=next_pasts if use_cache else None,
        )

    @classmethod
    def from_pretrained(cls, pretrained, *args, **kw):
        # CASE 1 ───────── list/tuple of seed dirs (manual call)
        if isinstance(pretrained, (list, tuple)):
            paths = list(map(str, pretrained))
            ref = AutoConfig.from_pretrained(paths[0], trust_remote_code=True)
            return cls(EnsembleConfig(sub_models=paths, reference_config=ref))

        # CASE 2 ───────── single dir produced by build_ensemble.py
        cfg = AutoConfig.from_pretrained(pretrained, trust_remote_code=True)
        assert hasattr(cfg, "sub_models") and cfg.sub_models, f"{pretrained} lacks `sub_models` list"
        return cls(cfg)
