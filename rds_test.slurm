#!/bin/bash
#SBATCH --job-name=rds_test
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:01:00

ls -ld /rds/prj/inf_emotion_recognition && echo "Compute node can see RDS" || echo "Compute node CANNOT see RDS"
