"""Minimal Prometheus exporter for nvidia-smi (any x86-64 CPU)."""

import contextlib
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# nvidia-smi field -> (metric, scale to the metric's unit)
FIELDS = {
    "utilization.gpu": ("nvidia_smi_utilization_gpu_ratio", 0.01),
    "utilization.memory": ("nvidia_smi_utilization_memory_ratio", 0.01),
    "memory.used": ("nvidia_smi_memory_used_bytes", 2**20),
    "memory.total": ("nvidia_smi_memory_total_bytes", 2**20),
    "power.draw": ("nvidia_smi_power_draw_watts", 1),
    "power.limit": ("nvidia_smi_power_limit_watts", 1),
    "temperature.gpu": ("nvidia_smi_temperature_gpu", 1),
    "clocks.sm": ("nvidia_smi_clocks_current_sm_clock_hz", 1e6),
    "clocks.mem": ("nvidia_smi_clocks_current_memory_clock_hz", 1e6),
    "fan.speed": ("nvidia_smi_fan_speed_ratio", 0.01),
}


def scrape() -> str:
    out = subprocess.run(
        [
            "nvidia-smi",
            "--format=csv,noheader,nounits",
            "--query-gpu=index,name," + ",".join(FIELDS),
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    ).stdout
    lines = []
    for row in out.strip().splitlines():
        index, name, *values = (v.strip() for v in row.split(","))
        labels = f'{{gpu="{index}",name="{name}"}}'
        for (metric, scale), value in zip(FIELDS.values(), values):
            with contextlib.suppress(ValueError):  # [N/A], [Not Supported]
                lines.append(f"{metric}{labels} {float(value) * scale}")
    return "\n".join(lines) + "\n"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            body, code = scrape().encode(), 200
        except Exception as e:  # report, keep serving
            body, code = f"# error: {e}\n".encode(), 500
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


ThreadingHTTPServer(("127.0.0.1", 9835), Handler).serve_forever()
