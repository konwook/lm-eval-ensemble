#!/bin/bash
root=$1 
k=$2    
lm_eval --model ensemble_hf \
    --model_args "root=${root},k=${k},trust_remote_code=True" \
    --tasks arc_easy,piqa,sciq,arc_challenge,lambada_openai,hellaswag,winogrande \
    --batch_size auto \
    --output_path results
