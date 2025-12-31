#!/usr/bin/env bash
set -euo pipefail

systemctl start frameforge-dev-db-broker frameforge-dev-webapp frameforge-dev-initiator frameforge-dev-orchestrator frameforge-dev-finisher
systemctl status --no-pager frameforge-dev-db-broker frameforge-dev-webapp frameforge-dev-initiator frameforge-dev-orchestrator frameforge-dev-finisher
