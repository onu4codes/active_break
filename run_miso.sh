#!/bin/bash
#SBATCH -p general
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=150G
#SBATCH -t 12:00:00
#SBATCH --output=logs/miso_imerg_%j.out
#SBATCH --error=logs/miso_imerg_%j.err

# No login profile and no conda commands: the job sets its own PATH.
REPO_ROOT="/net/spaces/monsoon/anustup/active_break"
ENV_PATH="/net/spaces/scratch/marchakitus-scratch2/conda-envs/operational"
INPUT_DIR="/net/spaces/monsoon/anustup/IMERG_RAW"

export PATH="$ENV_PATH/bin:$PATH"
export SSL_CERT_FILE="$ENV_PATH/ssl/cert.pem"
export REQUESTS_CA_BUNDLE="$SSL_CERT_FILE"

cd "$REPO_ROOT"

echo "Host: $(hostname)"
echo "Using python: $(which python)"

python -u Scripts/create_miso_indices.py --from IMERG --input-dir "$INPUT_DIR" --plot-years 2005 2010 2015
# python -u Scripts/create_miso_indices.py --from IMERG --input-dir /net/spaces/monsoon/anustup/IMERG_RAW --plot-years 2005 2010 2015