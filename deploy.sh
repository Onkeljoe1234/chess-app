#!/bin/bash
set -e

SERVER="root@85.214.195.22"
SSH_KEY="/home/loupmut2/.ssh/id_rsa"
REMOTE_DIR="/var/www/vhosts/datascience-bonn.de/chess-app"
CONTAINER_NAME="chess-app"
IMAGE_NAME="chess-app"
PORT=8000   # bound to 127.0.0.1 only - reachable solely through the Plesk proxy

echo "=== Deploying chess.datascience-bonn.de ==="

# 0. Stage the engine-repo subset the Docker build needs (see Dockerfile).
#    ALL-NANO since 2026-07-22: no ONNX model, no chesscore, no torch —
#    just the engine python package (the app imports app_models/
#    nano_predictor; everything heavier stays lazy) plus the nano sources
#    (built in-container against the image glibc) and the ONE tier's
#    weights (lineup 2026-11-12): Femto V2 cct_femto_v2 (102K, read by the d64
#    build nano_app_90k: per-layer FFN + BatchNorm trunk come from the file).
ENGINE_SRC="${ENGINE_SRC:-/home/loupmut2/Dev/compact_chess_transformers}"
STAGE=/home/loupmut2/Dev/chess-app/engine-repo
echo "Staging engine subset (all-nano, Femto V2 only)..."
rm -rf "$STAGE"
mkdir -p "$STAGE/nano"
rsync -rq --exclude '__pycache__' "$ENGINE_SRC/engine" "$STAGE/"
cp "$ENGINE_SRC/config.py" "$STAGE/"   # nano_predictor imports config (torch-free since the 2026-10-17 slim)
cp "$ENGINE_SRC"/nano/{nano.c,chess.c,search.c,chess.h,nano_math.h,Makefile} "$STAGE/nano/"   # nano_nostd.c retired 2026-10-17
cp "$ENGINE_SRC"/nano/cct_femto_v2.bin "$STAGE/nano/"  # Femto V2 only since 2026-11-12

# 1. Sync files to server. engine-repo/ is a pure staging copy: synced with
#    --delete (scoped to that directory) so retired files never linger in
#    the image (2026-10-23: a stale torch-importing config.py did).
echo "Syncing files..."
rsync -zrh --delete -e "ssh -i $SSH_KEY" \
  /home/loupmut2/Dev/chess-app/engine-repo/ \
  "$SERVER:$REMOTE_DIR/engine-repo/"
rsync -zruh \
  --exclude '.git' \
  --exclude '.vscode' \
  --exclude '.env' \
  --exclude 'venv' \
  --exclude '__pycache__' \
  -e "ssh -i $SSH_KEY" \
  /home/loupmut2/Dev/chess-app/ \
  "$SERVER:$REMOTE_DIR/"

# 2. Build and restart container on server
echo "Building and restarting container..."
ssh -i "$SSH_KEY" "$SERVER" <<ENDSSH
cd $REMOTE_DIR

if [ ! -f .env ]; then
  echo "ERROR: $REMOTE_DIR/.env missing on the server."
  echo "Create it once with:  echo 'APP_PASSWORD=<your-password>' > $REMOTE_DIR/.env"
  exit 1
fi

# Build FIRST — a failed build must not take the running app down.
# --pull: pick up security updates of the base image; abort if the build fails
docker build --pull -t $IMAGE_NAME . || exit 1

docker stop $CONTAINER_NAME 2>/dev/null || true
docker rm $CONTAINER_NAME 2>/dev/null || true

# 127.0.0.1 binding: the app is NOT exposed publicly; Plesk's nginx proxies
# https://chess.datascience-bonn.de -> localhost:$PORT
# MODEL_PATH: the staged MODEL_FILE is also the runtime model (CANON* models
# are auto-wrapped by the engine; see engine/app_predictor.py).
# the game archive lives on the HOST (survives redeploys); /games.pgn
# bundles whatever is in there
mkdir -p $REMOTE_DIR/games
# the container runs as uid 10001 (see Dockerfile) and must be able to write here
chown -R 10001 $REMOTE_DIR/games
docker run -d \
  --name $CONTAINER_NAME \
  --restart unless-stopped \
  -p 127.0.0.1:$PORT:8000 \
  --env-file .env \
  -v $REMOTE_DIR/games:/data/games \
  $IMAGE_NAME

sleep 2
docker logs $CONTAINER_NAME --tail 5
ENDSSH

echo "=== Deploy complete! ==="
echo "App: http://127.0.0.1:$PORT on the server -> proxy via chess.datascience-bonn.de"
