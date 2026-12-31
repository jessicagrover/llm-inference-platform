#!/bin/bash

set -euxo pipefail

export DEBIAN_FRONTEND=noninteractive

# Ensure Systems Manager Agent is running.
if snap list amazon-ssm-agent >/dev/null 2>&1; then
    snap start --enable amazon-ssm-agent
elif systemctl list-unit-files amazon-ssm-agent.service \
    | grep -q '^amazon-ssm-agent.service'; then
    systemctl enable --now amazon-ssm-agent
else
    snap install amazon-ssm-agent --classic
    snap start --enable amazon-ssm-agent
fi

# Update package information.
apt-get update

# Install required tools.
apt-get install -y \
    docker.io \
    docker-compose-v2 \
    git \
    curl

# Start Docker.
systemctl enable --now docker

# Verify installation.
docker --version
docker compose version

echo "Infrastructure setup completed."