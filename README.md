# lm-eval-ensemble

Simple modification of `lm-evaluation-harness` to support evaluating ensembles of Huggingface models. 

## Setup
```
uv sync
source .venv/bin/activate
```

## Changes
```
Adds 3 main files under lm-evaluation-harness:

|-- ensemble_src/
|   |-- simple_ensemble.py
|-- lm-eval/
|   |-- ensemble_utils/
|   |   |-- build_ensemble.py
|   |-- models/
|   |   |-- ensemble_hf.py 
```

## Usage
```
# Pre-trained ensemble eval
./scripts/eval_pt_ensemble.sh [path to ensemble] [# of members]

# OctoThinker ensemble eval
./scripts/eval_octo_ensemble.sh [path to ensemble] [# of members]

# Reproducing downstream ensemble evals (Figure 10, left)
python scripts/eval_200m_models.py --mode all
```


