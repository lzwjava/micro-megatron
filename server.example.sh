#!/usr/bin/env bash
# Copy to server.sh and set the connection details for your training host.
set -euo pipefail

SSH_PORT="${SSH_PORT:-22}"
SSH_USER="${SSH_USER:-root}"
SSH_HOST="${SSH_HOST:?Set SSH_HOST to your training host}"

exec ssh -p "$SSH_PORT" "$SSH_USER@$SSH_HOST" "$@"
