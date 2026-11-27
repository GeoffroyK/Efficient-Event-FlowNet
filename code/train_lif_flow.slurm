#!/bin/bash
# Plain LIF, fully spiking flow networks (models/lif_flownet.py). Array run ONE task at a time (%1):
#   0: L (722k), then INT8 QAT
#   1: S (207k) distilled from L (task 0; teacher flow averaged over flips x polarity), then INT8 QAT
#   2: S (207k), same recipe as L, then INT8 QAT
#   sbatch train_lif_flow.slurm                       (voxel grid input)
#   sbatch --array=0-1%1 train_lif_flow.slurm hist    (event histograms, 5 time bins x ON/OFF: L and S distilled, *_hist)
#SBATCH --job-name=lif_flow
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --array=0-2%1
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

source /home/geoffroyk/miniconda3/etc/profile.d/conda.sh
conda activate eventvpr
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
cd /home/geoffroyk/StateSpace_SNN
export MLFLOW_TRACKING_URI=file:$PWD/mlruns
export PYTHONUNBUFFERED=1
echo "Job $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID on $SLURMD_NODENAME, GPU $CUDA_VISIBLE_DEVICES, start $(date)"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv

export SLURM_JOB_ID=$SLURM_ARRAY_JOB_ID      # same suffix in the run / checkpoint names of all tasks
CK=checkpoints/fast_flow
J=$SLURM_ARRAY_JOB_ID
IN=${1:-voxel}
SFX=$([ "$IN" = hist ] && echo _hist)
COMMON="--arch lif --input $IN --T 5 --in_steps 5 --amp --vflip --strong_aug --gpu_data --num_workers 14 --rate_penalty 0.5"
L="--channels 48 64 96 96"
S="--channels 24 32 48 56"
TRAIN="--opt muon --ema 0.999 --epochs 600 --lr 4e-3 --warmup_epochs 3"
QAT="--epochs 20 --lr 1e-4 --warmup_epochs 0 --qat_bits 8"

case $SLURM_ARRAY_TASK_ID in
    0) name=lif_L$SFX;         cfg="$L"; kd="" ;;
    1) name=lif_S_distill$SFX; cfg="$S"; kd="--teacher $CK/lif_L${SFX}_j$J.pt --teacher_avg --distill_weight 0.5" ;;
    2) name=lif_S$SFX;         cfg="$S"; kd="" ;;
esac
python train_fast_flow.py $COMMON $cfg $TRAIN $kd --run_name $name || exit 1
python train_fast_flow.py $COMMON $cfg $QAT $kd --init $CK/${name}_j$J.pt --run_name int8_$name
echo "End $(date)"
