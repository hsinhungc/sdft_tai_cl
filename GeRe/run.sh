#!/bin/bash
#SBATCH -J job_id
#SBATCH -o ./log/sft-llama-31-8b-instruct-lora-15tasks.out
#SBATCH --gres=gpu:1 #Number of GPU devices to use [0-2]
#SBATCH --nodelist=leon09 #YOUR NODE OF PREFERENCE

module load shared apptainer 

#export CUDA_VISIBLE_DEVICES=0,1

#singularity exec --nv ./img/gere.img accelerate config

# Run full fine-tuning
# singularity exec --nv ./img/gere.img \
#     python train_llama.py 

# Run lora
# singularity exec --nv ./img/gere_lora.img \
#     python train_llama_lora.py 

# Run lora on 15 tasks
# singularity exec --nv ./img/gere_lora.img \
#     python run_15task_gere_lora_test.py --order 6 \
#     --num_interpolate_per_batch 4 --w_strategy 100 \
#     --save_generations_dir ./gen_logs \
#     --output_root ./ckpts/gere_lora_15tasks \
#     --ft gere
 
# Run lora on 15 tasks
singularity exec --nv ./img/gere_lora.img \
    python run_15task_gere_lora_test.py --order 6 \
    --num_interpolate_per_batch 4 --w_strategy 100 \
    --save_generations_dir ./gen_logs \
    --output_root ./ckpts/sft_lora_15tasks \
    --ft sft