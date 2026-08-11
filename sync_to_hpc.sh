#!/bin/bash
#
# Sync the local project tree to the King's HPC.
#
# The host's user and ProxyJump come from ~/.ssh/config (Host
# hpc.create.kcl.ac.uk), so no username is needed here. Override the target
# with REMOTE_HOST / REMOTE_DIR if you need a scratch copy that will not
# disturb in-flight jobs, e.g.:
#
#   REMOTE_DIR='~/scratch_experiment/' bash sync_to_hpc.sh
#
set -euo pipefail

REMOTE_HOST="${REMOTE_HOST:-hpc.create.kcl.ac.uk}"
REMOTE_DIR="${REMOTE_DIR:-~/Kings_Final_Year_Project_Sync/}"
LOCAL_DIR="${LOCAL_DIR:-./}"
ATTEMPTS="${ATTEMPTS:-3}"

echo "Syncing ${LOCAL_DIR} -> ${REMOTE_HOST}:${REMOTE_DIR}"

# Connections to this host go through a bastion and are occasionally dropped
# during key exchange when the login node is busy or rate-limiting. That is a
# transient failure, so retry rather than abort; rsync is incremental, so a
# retry resumes rather than restarting.
attempt=1
while : ; do
    # Capture rsync's own status. Note: writing this as `if rsync ...; then`
    # and reading $? afterwards does NOT work — $? would then hold the exit
    # status of the `if` compound, which is 0 even when rsync failed. That is
    # the same class of bug this script exists to fix.
    rc=0
    rsync -avz \
        --exclude '.git' \
        --exclude '.gemini' \
        --exclude '*.pyc' \
        --exclude '__pycache__' \
        --exclude '.DS_Store' \
        "$LOCAL_DIR" "$REMOTE_HOST:$REMOTE_DIR" || rc=$?

    if [ "$rc" -eq 0 ]; then
        echo "Sync complete. Project is available at ${REMOTE_DIR} on ${REMOTE_HOST}."
        exit 0
    fi

    if [ "$attempt" -ge "$ATTEMPTS" ]; then
        # Report the failure honestly and exit non-zero. The previous version of
        # this script printed "Sync complete!" unconditionally, which silently
        # masked failed syncs and let stale code be submitted to SLURM.
        echo "SYNC FAILED after ${attempt} attempt(s): rsync exited ${rc}." >&2
        echo "Nothing was transferred, or the transfer is incomplete." >&2
        echo "If the error was 'Connection closed' or 'kex_exchange_identification'," >&2
        echo "the login node is likely rate-limiting; wait a few minutes and retry." >&2
        exit "$rc"
    fi

    echo "rsync exited ${rc}; retrying (${attempt}/${ATTEMPTS})..." >&2
    attempt=$((attempt + 1))
    sleep 10
done
