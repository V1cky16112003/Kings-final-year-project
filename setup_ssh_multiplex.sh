#!/bin/bash
mkdir -p ~/.ssh/sockets
cat << 'INNER_EOF' >> ~/.ssh/config

Host *
    ControlMaster auto
    ControlPath ~/.ssh/sockets/%r@%h-%p
    ControlPersist 600
INNER_EOF
chmod 600 ~/.ssh/config
