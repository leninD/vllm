# Monitoring for a single-host vLLM server

Prometheus, Grafana, node-exporter and a small nvidia-smi exporter (`gpu_exporter.py`), all on the host
network. Prometheus scrapes vLLM at `127.0.0.1:8000`; Grafana opens on the
provisioned "vLLM · Muse Glimmer" dashboard.

```bash
docker compose up -d
```

- Grafana: `http://<host>:3000`, login `admin` / `admin` (you are asked to change it).
- Prometheus: `http://<host>:9090`.
- If `libnvidia-ml.so.1` is not in `/usr/lib/x86_64-linux-gnu`, set
  `NVML_LIB=$(ldconfig -p | awk '/libnvidia-ml.so.1 /{print $NF; exit}')`.
