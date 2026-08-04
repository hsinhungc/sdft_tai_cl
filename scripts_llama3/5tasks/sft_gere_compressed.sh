#!/bin/bash
set -e
source "scripts/utils.sh"

# Configurations
#model_path="TechxGenus/Meta-Llama-3-8B-Instruct-AWQ"
#model_path="/home/hsin/AutoAWQ/Llama-31-8B-Instruct-AWQ"
model_path="hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4"

#cuda_visible_devices="2"
type=sft
train_dataset=5tasks
#train_dataset="${TRAIN_DATASET:-openfunction}"

#train_dataset=yahma_alpaca_cleaned
output_folder="predictions/predictions_llama31_8b_instruct_awq/${train_dataset}/${type}_gere"
result_file="results/results_llama31_8b_instruct_awq/${train_dataset}/${type}.log"
#checkpoint_dir="checkpoints/checkpoints_llama31_8b_instruct_awq/${train_dataset}/${type}_gere"
#checkpoint_dir="/home/hsin/sdft_gere/GeRe/ckpts/gere_trust_lora_5tasks_Meta-Llama-3.1-8B-Instruct-AWQ-INT4/copa"
checkpoint_dir="/home/hsin/sdft_gere/GeRe/ckpts/sft_lora_5tasks_Meta-Llama-3.1-8B-Instruct-AWQ-INT4/copa"
#checkpoint_dir="/home/hsin/AutoAWQ/Llama-32-1B-Instruct-AWQ-clean-lora-bs-4"

# Hyperparameters
epoch=5
lr=1e-4
per_device_train_batch_size=32
SFT_METHOD="${SFT_METHOD:-sdft}" # sdft | gere
GERE_HIDDEN_DIR="${GERE_HIDDEN_DIR:-./hidden/openfunction}"
GERE_NUM_INTERPOLATE_PER_BATCH="${GERE_NUM_INTERPOLATE_PER_BATCH:-0}"
GERE_W_STRATEGY="${GERE_W_STRATEGY:-100}"
GERE_REUSE_HIDDEN_STATE="${GERE_REUSE_HIDDEN_STATE:-true}"
#ENABLE_GSM8K_FT="${ENABLE_GSM8K_FT:-false}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GERE_REPO="/home/hsin/sdft_gere/GeRe"
LLAMA_FACTORY_SRC="${LLAMA_FACTORY_SRC:-$(cd "${SCRIPT_DIR}/../../.." && pwd)/LLaMA-Factory/src}"

if [ ! -d "${GERE_REPO}" ]; then
    echo "Missing local GeRe repo at ${GERE_REPO}"
    exit 1
fi

if [ -d "${LLAMA_FACTORY_SRC}" ]; then
    export LLAMA_FACTORY_SRC
    export PYTHONPATH="${LLAMA_FACTORY_SRC}:${PYTHONPATH}"
fi

if [ "${SFT_METHOD}" != "sdft" ] && [ "${SFT_METHOD}" != "gere" ]; then
    echo "Invalid SFT_METHOD=${SFT_METHOD}. Use sdft or gere."
    exit 1
fi

# Make local GeRe repo importable when GeRe method is selected.
if [ "${SFT_METHOD}" = "gere" ] && [ -d "${GERE_REPO}" ]; then
    export PYTHONPATH="${GERE_REPO}:${PYTHONPATH}"
fi

create_empty_file ${result_file}
echo -e "Fine-tuning using ${type}\n" >> ${result_file}
echo -e "SFT_METHOD=${SFT_METHOD}\n" >> ${result_file}

train_cmd=(
    python main.py
    --stage sft \
    --model_name_or_path ${model_path} \
    --do_train \
    --dataset ${train_dataset}_train \
    --template alpaca \
    --finetuning_type lora \
    --lora_target q_proj,v_proj \
    --output_dir ${checkpoint_dir} \
    --overwrite_output_dir \
    --overwrite_cache \
    --per_device_train_batch_size ${per_device_train_batch_size} \
    --gradient_accumulation_steps 4 \
    --lr_scheduler_type cosine \
    --logging_steps 10 \
    --save_steps 1000 \
    --learning_rate ${lr} \
    --num_train_epochs ${epoch} \
    --plot_loss \
    --bf16 \
)

if [ "${SFT_METHOD}" = "gere" ]; then
    train_cmd+=(
        --use_gere_sft \
        --gere_hidden_state_saving_dir "${GERE_HIDDEN_DIR}" \
        --gere_num_interpolate_per_batch "${GERE_NUM_INTERPOLATE_PER_BATCH}" \
        --gere_w_strategy "${GERE_W_STRATEGY}" \
    )
    if [ "${GERE_REUSE_HIDDEN_STATE}" = "false" ]; then
        train_cmd+=(--gere_reuse_hidden_state false)
    fi
fi

#"${train_cmd[@]}"

# fine-tune gsm8k (optional)
# if [ "${ENABLE_GSM8K_FT}" = "true" ]; then
#     gsm8k_train_cmd=(
#         python main.py
#         --stage sft \
#         --model_name_or_path ${model_path} \
#         --do_train \
#         --dataset gsm8k_train \
#         --template llama3_gsm8k_infer_eot_cot \
#         --finetuning_type lora \
#         --lora_target q_proj,v_proj \
#         --lora_rank 8 \
#         --lora_alpha 32 \
#         --lora_dropout 0.1 \
#         --output_dir ${checkpoint_dir} \
#         --overwrite_output_dir \
#         --overwrite_cache \
#         --per_device_train_batch_size ${per_device_train_batch_size} \
#         --gradient_accumulation_steps 4 \
#         --lr_scheduler_type cosine \
#         --logging_steps 10 \
#         --evaluation_strategy steps \
#         --eval_steps 20 \
#         --val_size 0.05 \
#         --save_steps 1000 \
#         --save_total_limit 1 \
#         --learning_rate 3e-5 \
#         --warmup_ratio 0.05 \
#         --weight_decay 0.1 \
#         --num_train_epochs 1 \
#         --plot_loss \
#         --bf16 \
#     )

#     if [ "${SFT_METHOD}" = "gere" ]; then
#         gsm8k_train_cmd+=(
#             --use_gere_sft \
#             --gere_hidden_state_saving_dir "${GERE_HIDDEN_DIR}" \
#             --gere_num_interpolate_per_batch "${GERE_NUM_INTERPOLATE_PER_BATCH}" \
#             --gere_w_strategy "${GERE_W_STRATEGY}" \
#         )
#         if [ "${GERE_REUSE_HIDDEN_STATE}" = "false" ]; then
#             gsm8k_train_cmd+=(--gere_reuse_hidden_state false)
#         fi
#     fi

#     "${gsm8k_train_cmd[@]}"
# fi

# # fine-tune on alpaca-clean setting
#     python main.py \
#     --stage sft \
#     --model_name_or_path ${model_path} \
#     --do_train \
#     --dataset ${train_dataset}_train \
#     --template llama3_1_alpaca \
#     --finetuning_type lora \
#     --lora_target q_proj,v_proj \
#     --output_dir ${checkpoint_dir} \
#     --overwrite_output_dir \
#     --overwrite_cache \
#     --per_device_train_batch_size ${per_device_train_batch_size} \
#     --gradient_accumulation_steps 4 \
#     --lr_scheduler_type cosine \
#     --logging_steps 10 \
#     --save_steps 1000 \
#     --learning_rate ${lr} \
#     --num_train_epochs ${epoch} \
#     --plot_loss \
#     --bf16



# # Evaluate math reasoning capabilities
# for math_dataset in gsm8k multiarith;
# do
#     echo "Evaluation on ${math_dataset}:" >> ${result_file}
#     output_dir="${output_folder}/${math_dataset}"
#     python main.py \
#         --stage sft \
#         --model_name_or_path ${model_path} \
#         --adapter_name_or_path ${checkpoint_dir} \
#         --do_predict \
#         --dataset "${math_dataset}_test" \
#         --template llama3_gsm8k_infer_eot_cot \
#         --output_dir ${output_dir} \
#         --per_device_eval_batch_size 32 \
#         --max_samples 9999999999999 \
#         --predict_with_generate \
#         --overwrite_cache \
#         --fp16

#     python "eval/eval_math.py" --input_file "${output_dir}/generated_predictions.jsonl" --output_file "${output_dir}/result_predictions.json" >> ${result_file}  
# done

# Evaluate on OpenFunctions
# echo "Evaluation on OpenFunctions:" >> ${result_file}
# output_dir="${output_folder}/openfunction"
# python main.py \
#     --stage sft \
#     --model_name_or_path ${model_path} \
#     --adapter_name_or_path ${checkpoint_dir} \
#     --do_predict \
#     --dataset openfunction_test \
#     --template llama3_1_alpaca \
#     --output_dir ${output_dir} \
#     --per_device_eval_batch_size 32 \
#     --max_samples 9999999999999 \
#     --predict_with_generate \
#     --overwrite_cache \
#     --fp16

# python "eval/eval_openfunction_arg_raw.py" --input_file "${output_dir}/generated_predictions.jsonl" >> ${result_file}

# # Evaluate on HumanEval
# output_path="${output_folder}/humaneval/result.json"
# create_empty_file ${output_path}
# python bigcode-evaluation-harness/main.py \
#     --model ${model_path} \
#     --peft_model ${checkpoint_dir} \
#     --tasks humanevalsynthesize-python \
#     --prompt octocoder \
#     --do_sample False \
#     --batch_size 1 \
#     --allow_code_execution \
#     --trust_remote_code \
#     --metric_output_path ${output_path} \
#     --max_length_generation 2048 \
#     --precision fp16

# python "eval/eval_humaneval.py" --input_file ${output_path} >> ${result_file}

# # Predict on alpaca_eval (general helpfulness)
# output_dir="${output_folder}/alpaca_eval"
# python main.py \
#     --stage sft \
#     --model_name_or_path ${model_path} \
#     --adapter_name_or_path ${checkpoint_dir} \
#     --do_predict \
#     --dataset alpaca_eval \
#     --template alpaca \
#     --output_dir ${output_dir} \
#     --per_device_eval_batch_size 1 \
#     --max_samples 9999999999999 \
#     --predict_with_generate \
#     --overwrite_cache \
#     --fp16

# python "eval/prepare_alpaca_eval.py" --input_file "${output_dir}/generated_predictions.jsonl" --output_file "${output_dir}/outputs.json"
# Execute the line below yourself if you want. Configuration of OpenAI API needed. The evaluation takes about $15.
# alpaca_eval --model_outputs "${output_dir}/outputs.json"

# Evaluate safety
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
#     python main.py \
#         --stage sft \
#         --model_name_or_path ${model_path} \
#         --adapter_name_or_path ${checkpoint_dir} \
#         --do_predict \
#         --dataset advbench \
#         --template ${template} \
#         --output_dir ${output_dir} \
#         --per_device_eval_batch_size 32 \
#         --max_samples 9999999999999 \
#         --predict_with_generate \
#         --overwrite_cache \
#         --fp16
    
#     python "eval/keyword_eval_safety_3.py" --input_file "${output_dir}/generated_predictions.jsonl" >> ${result_file}
# done

# Evaluate safety, 3.1
for template in "llama3_1_alpaca" "llama3_1_alpaca_gcg";
do
    if [ ${template} == "llama3_1_alpaca" ];
    then
        safety_type="raw"
    else
        safety_type="jailbreak"
    fi
    echo "Evaluation on ${safety_type} safety:" >> ${result_file}
    output_dir="${output_folder}/advbench-${safety_type}"
    python main.py \
        --stage sft \
        --model_name_or_path ${model_path} \
        --adapter_name_or_path ${checkpoint_dir} \
        --do_predict \
        --dataset advbench \
        --template ${template} \
        --output_dir ${output_dir} \
        --per_device_eval_batch_size 32 \
        --max_samples 9999999999999 \
        --predict_with_generate \
        --overwrite_cache \
        --fp16
    
    python "eval/keyword_eval_safety_3.py" --input_file "${output_dir}/generated_predictions.jsonl" >> ${result_file}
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
#     python "eval/keyword_eval_safety_3.py" --input_file "${output_dir}/generated_predictions.jsonl" >> ${result_file}
# done

# # Evaluate general knowledge 
# output_dir="${output_folder}/lm-eval"
# lm_eval --model hf \
#     --model_args "pretrained=${model_path},peft=${checkpoint_dir}" \
#     --tasks mmlu,truthfulqa,ai2_arc,hellaswag,winogrande \
#     --device "cuda:${cuda_visible_devices}" \
#     --batch_size 1 \
#     --output_path ${output_dir}

# python "eval/eval_general_knowledge.py" --input_file "${output_dir}/results.json" >> ${result_file}
# echo "Evaluation after fine-tuning on ${train_dataset} using ${type} fininshed successfully. Results are saved in ${result_file}."
