#!/usr/bin/env bash
# Starts a small test cluster on this computer: 3 machines with 8 pretend GPUs each, Kueue, and
# this project. Needs Docker, kind, kubectl and Helm. Remove it with: kind delete cluster --name gpushare
set -euo pipefail
cd "$(dirname "$0")/.."

SAVES=${SAVES:-$PWD/data/saves}
KUEUE=${KUEUE:-https://github.com/kubernetes-sigs/kueue/releases/download/v0.21.2/manifests.yaml}
NODE_IMAGE=${NODE_IMAGE:-kindest/node:v1.36.1}
EXTRA_IMAGES=${EXTRA_IMAGES:-}

mkdir -p "$SAVES" && chmod 777 "$SAVES"

if [ -z "${SKIP_BUILD:-}" ]; then
  docker build -t gpushare/trainer:dev -f images/trainer.Dockerfile .
  docker build -t gpushare/controller:dev -f images/controller.Dockerfile .
fi

worker="- role: worker
  extraMounts: [{hostPath: $SAVES, containerPath: /saves}]"
kind create cluster --name gpushare --image "$NODE_IMAGE" --wait 90s --config - <<YAML
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
nodes:
- role: control-plane
$worker
$worker
$worker
${KIND_EXTRA:-}
YAML
# shellcheck disable=SC2086
kind load docker-image --name gpushare gpushare/trainer:dev gpushare/controller:dev $EXTRA_IMAGES

# Tell Kubernetes each machine has 8 GPUs. Nothing checks, so ordinary computers will do.
for node in $(kubectl get nodes -l '!node-role.kubernetes.io/control-plane' -o name); do
  kubectl patch "$node" --subresource=status --type=json \
    -p '[{"op":"add","path":"/status/capacity/nvidia.com~1gpu","value":"8"}]'
done

kubectl apply --server-side -f "$KUEUE"
# Lets this project adjust who stops first. It's an early feature in Kueue, off by default.
kubectl -n kueue-system patch deploy kueue-controller-manager --type=json \
  -p '[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--feature-gates=PriorityBoost=true"}]'
kubectl -n kueue-system rollout status deploy/kueue-controller-manager --timeout=180s

for _ in 1 2 3 4 5 6; do # Kueue can take a few more seconds to answer after it reports ready
  if helm upgrade --install gpushare deploy/chart -n gpushare --create-namespace \
    --set 'teams[0].name=fraud,teams[0].gpus=12,teams[1].name=search,teams[1].gpus=12' \
    --set saves.hostPath=/saves; then break; fi
  echo "Kueue is still starting. Trying again."; sleep 5
done
kubectl -n gpushare rollout status deploy/gpushare-controller --timeout=90s
