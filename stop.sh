#!/usr/bin/env bash
set -euo pipefail

systemctl stop frameforge-dev-finisher frameforge-dev-orchestrator frameforge-dev-initiator frameforge-dev-webapp frameforge-dev-db-broker
systemctl status --no-pager frameforge-dev-db-broker frameforge-dev-webapp frameforge-dev-initiator frameforge-dev-orchestrator frameforge-dev-finisher
