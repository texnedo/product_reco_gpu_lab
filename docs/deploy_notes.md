```
az account clear
az login --identity --allow-no-subscriptions

az account get-access-token \
  --resource https://storage.azure.com/ \
  --query expiresOn \
  -o tsv

az storage container list --account-name <storage-account> --auth-mode login -o table

az ml model download --name <model-name> --version <version> -g <resource-group> -w <workspace-name> --download-path ~/models
```

```
Need install extension `NvidiaGpuDriverLinux`
```

```
az vm extension set \
  --resource-group GPU \
  --vm-name gpuserver \
  --name NvidiaGpuDriverLinux \
  --publisher Microsoft.HpcCompute \
  --version 1.6 \
  --settings '{"installCUDA": false}'
```

```
python - <<'PY'
import torch

print("torch:", torch.__version__)
print("torch CUDA build:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
```

```
sudo ubuntu-drivers --gpgpu install nvidia:595-server
```

```
sudo apt --fix-broken install
sudo apt autoremove -y
sudo apt clean
sudo dpkg --audit
```

```
 dpkg -l | grep -E 'nvidia|libnvidia'
```

```
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb

sudo apt update
sudo apt install -y cuda-toolkit
```

```
nvidia-smi \
  --query-gpu=timestamp,name,pstate,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu,clocks.sm \
  --format=csv \
  --loop=1
```

## Azure T4 GPU driver setup

Target: Azure `NCasT4_v3` VM with Tesla T4 on Ubuntu 24.04.

### 1. Avoid full CUDA toolkit

For PyTorch/vLLM inference, only install the NVIDIA driver. CUDA runtime libraries come with the PyTorch/vLLM packages.

Do **not** install:

```bash
cuda-toolkit
cuda-nvcc
nsight
```

unless compilation/profiling is specifically needed.

### 2. Clean old CUDA/NVIDIA packages if needed

If a previous CUDA installation left APT broken:

```bash
dpkg -l | grep -E 'cuda|nvidia|libnvidia'
sudo dpkg --audit
```

Remove leftover CUDA toolkit packages and disable any NVIDIA CUDA repository before continuing.

Make sure:

```bash
sudo dpkg --configure -a
sudo dpkg --audit
```

finishes cleanly.

### 3. Install Azure T4 driver

Download the Azure GRID driver:

```bash
wget -O NVIDIA-Linux-x86_64-595.58.03-grid-azure.run \
  https://download.microsoft.com/download/51239696-ec04-4c02-a6b3-1d9c608fb57c/NVIDIA-Linux-x86_64-595.58.03-grid-azure.run

chmod +x NVIDIA-Linux-x86_64-595.58.03-grid-azure.run
sudo ./NVIDIA-Linux-x86_64-595.58.03-grid-azure.run
```

### 4. Disable Secure Boot

If module loading fails with:

```text
Key was rejected by service
```

stop/deallocate the VM and disable:

```text
Secure Boot
vTPM
```

in Azure VM configuration.

Then start the VM again.

### 5. Reboot and verify

```bash
sudo reboot
```

After reconnecting:

```bash
nvidia-smi
```

Expected GPU:

```text
Tesla T4
16384 MiB
```

### 6. Verify PyTorch CUDA

```bash
python - <<'PY'
import torch

print("torch:", torch.__version__)
print("CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
```

Expected:

```text
CUDA available: True
GPU: Tesla T4
```

### Notes

- `nvidia-smi` working is the primary driver health check.
- PyTorch CUDA version does not need to exactly match the driver CUDA version.
- Do not reinstall the full CUDA toolkit unless `nvcc` or custom CUDA compilation is required.
- Keep model weights/Hugging Face cache under `/mnt` if large temporary storage is needed; `/mnt` is ephemeral on Azure VM deallocation.