# GPU VM monitoring

Ubuntu 24.04 / Azure Tesla T4. Prerequisites: working `nvidia-smi`, Docker and sufficient OS disk space (64–128 GiB recommended).

Stack: DCGM exporter + node_exporter → Prometheus → Grafana. All monitoring ports bind to localhost.

## 1. Install exporters and Prometheus

```bash
sudo apt update
sudo apt install -y prometheus prometheus-node-exporter
```

Install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html#installing-with-apt), then:

```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
sudo docker run --rm --gpus all ubuntu:24.04 nvidia-smi
sudo docker run -d --name dcgm-exporter --restart unless-stopped \
  --gpus all --cap-add SYS_ADMIN -e DCGM_EXPORTER_INTERVAL=2000 \
  -p 127.0.0.1:9400:9400 \
  nvcr.io/nvidia/k8s/dcgm-exporter:4.6.1-4.8.4-distroless
```

In `/etc/default/prometheus-node-exporter`, set `ARGS="--web.listen-address=127.0.0.1:9100"` (preserve any other required flags). In `/etc/default/prometheus`, append to existing `ARGS`:

```text
--web.listen-address=127.0.0.1:9090 --storage.tsdb.retention.time=15d --storage.tsdb.retention.size=2GB
```

Set `/etc/prometheus/prometheus.yml`:

```yaml
global:
  scrape_interval: 2s
  scrape_timeout: 2s
scrape_configs:
  - job_name: prometheus
    static_configs:
      - targets: ['127.0.0.1:9090']
  - job_name: node
    static_configs:
      - targets: ['127.0.0.1:9100']
  - job_name: gpu
    static_configs:
      - targets: ['127.0.0.1:9400']
```

```bash
promtool check config /etc/prometheus/prometheus.yml
sudo systemctl enable prometheus prometheus-node-exporter
sudo systemctl restart prometheus prometheus-node-exporter
```

## 2. Install Grafana

Follow the [Grafana APT installation](https://grafana.com/docs/grafana/latest/setup-grafana/installation/debian/). Set `http_addr = 127.0.0.1` under `[server]` in `/etc/grafana/grafana.ini`.

```bash
sudo systemctl enable --now grafana-server
```

From the development machine:

```bash
ssh -N -L 3000:127.0.0.1:3000 -L 9090:127.0.0.1:9090 gpuserver
```

Open http://localhost:3000, add Prometheus (`http://127.0.0.1:9090`, scrape interval `2s`) and import dashboards:

- **1860** — Node Exporter Full (CPU, RAM, disk, network).
- **12239** — NVIDIA DCGM Exporter (GPU, VRAM, power, temperature).

## 3. Verify

```bash
curl -fsS localhost:9100/metrics | grep -m 1 '^node_cpu_seconds_total'
curl -fsS localhost:9400/metrics | grep '^DCGM_FI_DEV_GPU_UTIL'
curl -fsS localhost:9090/-/ready
curl -fsS localhost:3000/api/health
```

Open http://localhost:9090/targets through the tunnel: `node` and `gpu` must be UP. Run `DCGM_FI_DEV_GPU_UTIL` and `node_memory_MemAvailable_bytes` in Grafana Explore. Some GPU counters may be unsupported on Azure T4.

Troubleshooting: `df -h /`, `sudo dpkg --audit`, `sudo docker logs dcgm-exporter`, `sudo journalctl -u prometheus-node-exporter -n 30`. If installation failed due to a full disk, free space before running `sudo dpkg --configure -a` and `sudo apt --fix-broken install`.