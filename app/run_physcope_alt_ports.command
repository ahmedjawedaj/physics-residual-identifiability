#!/bin/bash
# Runs PhyScope on spare ports (API 8014, frontend 3004) so it never collides with an old copy on 8012/3001.
cd "$(dirname "$0")" || exit 1
export PHYSCOPE_API_PORT=8014
export PHYSCOPE_FRONTEND_PORT=3004
export PHYSCOPE_REBUILD=1
exec bash ./run_physcope.command "$@"
