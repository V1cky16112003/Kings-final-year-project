#!/bin/bash

# Ensure .ssh directory exists
mkdir -p ~/.ssh

# Append KCL HPC configuration to the SSH config file
cat << 'EOF' >> ~/.ssh/config

# KCL CREATE HPC Configuration
Host bastion.er.kcl.ac.uk
    User k25033735
    IdentityFile ~/.ssh/id_rsa

Host hpc.create.kcl.ac.uk
    User k25033735
    IdentityFile ~/.ssh/id_rsa
    ProxyJump bastion.er.kcl.ac.uk
EOF

# Ensure correct permissions
chmod 600 ~/.ssh/config
chmod 700 ~/.ssh

echo "SSH configuration for KCL HPC has been appended to ~/.ssh/config"
