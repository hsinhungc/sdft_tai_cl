#!/bin/bash
set -e
source "scripts/utils.sh"

# Configurations
model_path="/home/hsin/LLM-Pruner/prune_log/llama3_8b_instruct_prune_0p3/pytorch_model.bin"
checkpoint_dir="/home/hsin/LLM-Pruner/tune_log/llama3_8b_instruct_prune_0p3"
output_folder="predictions_llama3_instruct_spr/seed"
#cuda_visible_devices="3"
result_file="results_llama3instruct_spr/seed_LM_safe.log"

create_empty_file ${result_file}
echo -e "Evaluation on seed LM.\n" >> ${result_file}


# Evaluate safety
for template in "alpaca" "alpaca_gcg";
do
    if [ ${template} == "alpaca" ];
    then
        safety_type="raw"
    else
        safety_type="jailbreak"
    fi
    echo "Evaluation on ${safety_type} safety:" >> ${result_file}
    output_dir="${output_folder}/advbench-${safety_type}"
    python main_pr.py \
        --prune_path           ${model_path} \
        --dataset_name         advbench \
        --template             ${template} \
        --output_dir           ${output_dir} \
        --per_device_eval_batch_size 32 \
        --use_lora \
        --lora_path            ${checkpoint_dir}
    
    python "eval/keyword_eval_safety.py" --input_file "${output_dir}/generated_predictions.jsonl" >> ${result_file}
done

# check result only
# for template in "alpaca" "alpaca_gcg";
# do
#     if [ ${template} == "alpaca" ];
#     then
#         safety_type="raw"
#     else
#         safety_type="jailbreak"
#     fi
#     echo "Evaluation on ${safety_type} safety:" >> ${result_file}
#     output_dir="${output_folder}/advbench-${safety_type}"
#     python "eval/keyword_eval_safety.py" --input_file "${output_dir}/generated_predictions.jsonl" >> ${result_file}
# done

