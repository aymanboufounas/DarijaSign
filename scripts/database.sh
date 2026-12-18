#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p data/processed/pgsocket
docker compose -f docker/compose.yaml --profile database up -d --wait db
docker compose -f docker/compose.yaml --profile database exec -T db psql -U studio -d studio -c 'select current_database()'
