#!/usr/bin/env bash
set -euo pipefail

SRC_DIR="/home/luis/teamwork_projects/nano_llm_100m_roadmap/data_shards"
DEST_REMOTE="gdrive:nano_llm_ckpt/data_shards"

/home/luis/.local/bin/rclone copy "$SRC_DIR" "$DEST_REMOTE" --progress --transfers 4
echo "Sincronizzazione completata verso $DEST_REMOTE"
