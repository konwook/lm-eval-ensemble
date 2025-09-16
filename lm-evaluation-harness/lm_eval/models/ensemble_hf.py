# lm_eval/models/ensemble_hf.py
from .huggingface import HFLM            
from ..ensemble_utils.build_ensemble import build 
from ..api.registry import register_model 

@register_model("ensemble_hf")  
class EnsembleHF(HFLM):
    """
    Wrapper that bundles N checkpoints into one temp HF model dir.

    model_args example:
        root=/path/to/runs/300m-data200m
        k=2
        dtype=bfloat16          # any HFLM arg is forwarded
        device=cuda             # idem
    """
    def __init__(self, root, k=2, **hf_kwargs):
        # 1. materialise the ensemble dir
        tmp_dir = build(root, int(k))

        # 2. ensure HF will import our custom class
        hf_kwargs.setdefault("trust_remote_code", True)

        # 3. call the real Hugging-Face adapter with a proper 'pretrained'
        super().__init__(pretrained=tmp_dir, **hf_kwargs)

