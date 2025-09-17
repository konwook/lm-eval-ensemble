#!/bin/bash
root=$1
k=$2

export HF_DATASETS_TRUST_REMOTE_CODE=1

fs=8
lm_eval --model ensemble_hf \
	--model_args "root=${root},k=${k},trust_remote_code=True" \
	--tasks gsm8k \
	--batch_size auto \
	--num_fewshot ${fs} \
	--output_path gsm8k_results

fs=8
lm_eval --model ensemble_hf \
	--model_args "root=${root},k=${k},trust_remote_code=True" \
	--tasks mathqa \
	--batch_size auto \
	--num_fewshot ${fs} \
	--output_path mathqa_results

fs=4
lm_eval --model ensemble_hf \
        --model_args "root=${root},k=${k},trust_remote_code=True" \
        --tasks minerva_math \
        --batch_size auto \
        --num_fewshot ${fs} \
        --output_path math_results
