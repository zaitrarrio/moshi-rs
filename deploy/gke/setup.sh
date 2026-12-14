#!/usr/bin/env bash
# Set up Moshi session pods on GKE Autopilot with Pod snapshots
# (L4 + gVisor). Creates: Autopilot cluster with
# --enable-pod-snapshots, snapshot bucket (hierarchical namespace,
# soft delete off), IAM for the moshi ServiceAccount, auth secret,
# deployment, service, snapshot storage config + policy. It does
# NOT take the snapshot or scale: warm the first replica, trigger
# the snapshot, confirm Ready, then scale (see README.md).
#
# DRY RUN by default: prints every command, creates nothing, spends
# nothing. Set CONFIRM_CREATE=1 to actually run them.
#
# Required env:
#   PROJECT          GCP project id
#   AUTH_TOKEN       bearer token clients must present
# Optional env:
#   LOCATION         default us-central1 (must have L4 capacity/quota)
#   CLUSTER          default moshi
#   SNAPSHOT_BUCKET  default ${PROJECT}-moshi-snapshots
#   NAMESPACE        default default
set -euo pipefail
cd "$(dirname "$0")"

: "${PROJECT:?set PROJECT}"
: "${AUTH_TOKEN:?set AUTH_TOKEN}"
LOCATION="${LOCATION:-us-central1}"
CLUSTER="${CLUSTER:-moshi}"
SNAPSHOT_BUCKET="${SNAPSHOT_BUCKET:-${PROJECT}-moshi-snapshots}"
NAMESPACE="${NAMESPACE:-default}"
export SNAPSHOT_BUCKET

run() {
  if [ "${CONFIRM_CREATE:-}" = "1" ]; then
    echo "+ $*"
    "$@"
  else
    echo "would run: $*"
  fi
}

# --- Quota / capacity checks (read-only, run these first) ----------
# L4 quota is per-region and often 0 on a fresh project; a cluster
# without quota schedules pods that never get a GPU node. Check:
#   gcloud compute regions describe "${LOCATION}" --project "${PROJECT}" \
#     --format='value(quotas)' | tr ';' '\n' | grep -i l4
#   gcloud container get-server-config --location "${LOCATION}" \
#     --project "${PROJECT}" --format='value(validMasterVersions)'
# Request more via Console > IAM & Admin > Quotas (NVIDIA L4 GPUs,
# region ${LOCATION}) if the limit is below your peak session count
# (one L4 per concurrent session).

# Pod snapshots need GKE >= 1.35.3-gke.1234000; rapid channel tracks it.
# Idle cost: $0.10/hr cluster fee, covered by the $74.40/mo free-tier
# credit for one zonal Autopilot cluster. No pods = no compute
# charge; GPU nodes exist only while session replicas run.
run gcloud container clusters create-auto "${CLUSTER}" \
  --project "${PROJECT}" \
  --location "${LOCATION}" \
  --release-channel rapid \
  --enable-pod-snapshots

run gcloud container clusters get-credentials "${CLUSTER}" \
  --project "${PROJECT}" --location "${LOCATION}"

# Bucket must be same-region, hierarchical namespace (QPS), soft
# delete off (parallel composite upload temp objects).
run gcloud storage buckets create "gs://${SNAPSHOT_BUCKET}" \
  --project "${PROJECT}" \
  --location "${LOCATION}" \
  --uniform-bucket-level-access \
  --enable-hierarchical-namespace \
  --soft-delete-duration=0d

run kubectl create serviceaccount moshi --namespace "${NAMESPACE}" \
  --dry-run=client -o yaml

# Grant the pod's ServiceAccount snapshot read/write on the bucket.
# The snapshot contains process memory (incl. AUTH_TOKEN): this
# bucket is a secret store, keep the grant scoped to this SA.
if [ "${CONFIRM_CREATE:-}" = "1" ]; then
  PROJECT_NUMBER="$(gcloud projects describe "${PROJECT}" \
    --format='value(projectNumber)')"
else
  PROJECT_NUMBER="PROJECT_NUMBER"
fi
MEMBER="principal://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${PROJECT}.svc.id.goog/subject/ns/${NAMESPACE}/sa/moshi"
for ROLE in roles/storage.bucketViewer roles/storage.objectUser; do
  run gcloud storage buckets add-iam-policy-binding \
    "gs://${SNAPSHOT_BUCKET}" --member="${MEMBER}" --role="${ROLE}"
done

if [ "${CONFIRM_CREATE:-}" = "1" ]; then
  kubectl create secret generic moshi --namespace "${NAMESPACE}" \
    --from-literal=auth-token="${AUTH_TOKEN}" \
    --dry-run=client -o yaml | kubectl apply -f -
  kubectl apply --namespace "${NAMESPACE}" -f deployment.yaml
  kubectl apply --namespace "${NAMESPACE}" -f service.yaml
  envsubst < snapshot.yaml | kubectl apply --namespace "${NAMESPACE}" -f -
else
  echo "would run: kubectl create secret generic moshi (auth-token from AUTH_TOKEN)"
  echo "would run: kubectl apply -f deployment.yaml"
  echo "would run: kubectl apply -f service.yaml"
  echo "would run: envsubst < snapshot.yaml | kubectl apply -f -  (bucket ${SNAPSHOT_BUCKET})"
fi

cat <<'EOF'

Next, manually (README.md has the detail):
  1. Wait for the single replica to go Ready (cold start: weight
     load + warmup frame). NOTE: until the CUDA session server
     lands, the placeholder image will not go Ready — this step
     is blocked on that binary, by design.
  2. Confirm NO session is attached, let the pod idle.
  3. Trigger the snapshot against that pod; wait for PodSnapshot
     Ready.
  4. Scale: kubectl scale deployment/moshi --replicas=N — new
     replicas restore from the snapshot instead of cold-starting.
     Scale back to 0 when idle; only the cluster fee remains.
EOF
