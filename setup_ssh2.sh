#!/bin/bash
cat << 'INNER_EOF' >> ~/.ssh/config

Host bastion.er.kcl.ac.uk
    StrictHostKeyChecking accept-new

Host hpc.create.kcl.ac.uk
    StrictHostKeyChecking accept-new
INNER_EOF
