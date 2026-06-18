# /etc/nccl.conf on GCE Deep Learning VMs forces NCCL_NET=gIB, which is
# Google's GPUDirect-RDMA networking stack for A3/H100 instances. On A2/A100
# (or any single-node run) gIB has no fabric to talk to and fails to init.
# Override here to use the built-in Socket transport for the control plane;
# NCCL still uses NVLink/P2P for actual GPU<->GPU traffic.
export NCCL_NET=Socket
export NCCL_SOCKET_IFNAME=lo
export NCCL_IB_DISABLE=1

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# TEACHER=../multi-gpu-fm-base/training-runs/cifar10/260503_012601_fm-cifar10-trig/model-snapshot-0061865-0.100.pkl
TEACHER=../model-snapshot-0081788-0.100.pkl

torchrun --standalone --nproc_per_node=4 train.py \
    --outdir=training-runs/cifar10 \
    --data=../datasets/cifar10.zip \
    --pretrained-pkl="$TEACHER" \
    --teacher-pkl="$TEACHER" \
    --preset=scm-cifar10 \
    --max-batch-gpu=512 \
    --no-fp16 \
    --status=1000 \
    --snapshot=10000 \
    --checkpoint=30000 \
    --metrics=10000 \
    --metric-names=fid,fd_dinov2,mind,mind_dinov2 \
    --metric-num-samples=20000 \
    --mind-num-samples=5000 \
    --metric-ref=../fid-refs/cifar10.pkl \
    --metric-batch-size=512
