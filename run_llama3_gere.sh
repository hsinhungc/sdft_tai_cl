#!/bin/bash
#SBATCH -J job_id
#SBATCH -o ./log/gere/sft_llama31_8b_instruct_awq_5tasks.out
#SBATCH --gres=gpu:1 #Number of GPU devices to use [0-2]
#SBATCH --nodelist=leon08 #YOUR NODE OF PREFERENCE

# Set Hugging Face token
#export HUGGINGFACE_TOKEN=

module load shared apptainer 

# Unset so HTTPX/ssl.create_default_context falls back to system defaults (certificates installed via ca-certificates)
unset SSL_CERT_FILE
unset REQUESTS_CA_BUNDLE

# Path to your Apptainer/Singularity image (SIF)
SIF_PATH="./img/sdft_gere.img"  # or .img if that's your extension
SIF_PATH="/home/hsin/sdft/img/sdft_awq.img"
# Working directory on the host where your sdft repository (or data) resides
# If your container already baked in /opt/sdft and you don't need host code, you can skip cd/bind.
HOST_WORKDIR="/home/hsin/sdft_gere"
cd "$HOST_WORKDIR" || exit 1

#echo "CUDA_VISIBLE_DEVICES in job: $CUDA_VISIBLE_DEVICES"
singularity exec --nv "$SIF_PATH" nvidia-smi
#singularity exec --nv "$SIF_PATH" bash -lc "cd /opt/sdft && bash scripts_llama3/test_seed_LM.sh"


# test compressed seed lm
#singularity exec --nv "$SIF_PATH" bash scripts_llama3/test_seed_compressed_LM.sh

# vanilla ft/gere compresssed (GSM8K)
#singularity exec --nv "$SIF_PATH" bash scripts_llama3/gsm8k/sft_gere_compressed.sh
# singularity exec --nv \
#   --env SFT_METHOD=gere \
#   --env GERE_NUM_INTERPOLATE_PER_BATCH=4 \
#   --env GERE_W_STRATEGY=100 \
#   --env GERE_HIDDEN_DIR=./hidden/openfunction/llama31-8b \
#   ../sdft/img/sdft_awq.img \
#   bash scripts_llama3/openfunction/sft_gere_compressed.sh

# singularity exec --nv \
#   --env SFT_METHOD=gere \
#   --env GERE_NUM_INTERPOLATE_PER_BATCH=4 \
#   --env GERE_W_STRATEGY=100 \
#   --env GERE_HIDDEN_DIR=./hidden/gsm8k/llama31-8b \
#   ../sdft/img/sdft_awq.img \
#   bash scripts_llama3/gsm8k/sft_gere_compressed.sh

singularity exec --nv "$SIF_PATH" bash scripts_llama3/5tasks/sft_gere_compressed.sh


# sdft 
#singularity exec --nv "$SIF_PATH" bash scripts_llama3/openfunction/sdft_compressed.sh
