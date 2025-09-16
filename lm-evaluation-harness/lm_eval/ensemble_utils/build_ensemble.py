import json
import shutil
import tempfile
from pathlib import Path
from transformers import AutoConfig

def build(root: str, k: int) -> str:
    """
    Materialize an ensemble as a temporary local HF model directory.
    """
    tmp_dir_path = Path(tempfile.mkdtemp(prefix="ensemble_"))
    seed_paths = [Path(root) / f"seed{i}" for i in range(k)]

    # Start from reference config to inherit tokenizer/model attrs
    reference_config = AutoConfig.from_pretrained(seed_paths[0])
    cfg = reference_config.to_dict()

    # Inject our custom config fields
    cfg.update({
        "model_type": "ensemble",
        "sub_models": [str(p) for p in seed_paths],
        "architectures": ["EnsembleForCausalLM"],
        "auto_map": {
            "AutoConfig": "simple_ensemble.EnsembleConfig",
            "AutoModelForCausalLM": "simple_ensemble.EnsembleForCausalLM",
        },
    })

    (tmp_dir_path / "config.json").write_text(json.dumps(cfg))

    # Copy the implementation file into the temp model dir.
    # The file is expected at repo_root/ensemble_src/simple_ensemble.py
    repo_root = Path(__file__).resolve().parents[3]
    src_simple = repo_root / "ensemble_src" / "simple_ensemble.py"
    if not src_simple.exists():
        # Fallback: allow colocating next to this file if desired.
        alt_simple = Path(__file__).resolve().parent / "simple_ensemble.py"
        src_simple = alt_simple if alt_simple.exists() else src_simple
    shutil.copy(src_simple, tmp_dir_path / "simple_ensemble.py")

    # Propagate tokenizer artifacts from the reference model if present
    for filename in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src = seed_paths[0] / filename
        if src.exists():
            shutil.copy(src, tmp_dir_path / filename)

    return str(tmp_dir_path)

