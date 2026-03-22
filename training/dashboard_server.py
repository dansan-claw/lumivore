#!/usr/bin/env python3
"""
Web dashboard server for MoE training
Serves dashboard.html and provides /metrics endpoint
"""

import re
import json
import http.server
import socketserver
from pathlib import Path
from threading import Thread
import time

PORT = 8888
LOG_PATH = Path("/workspace/stage2_live.log")

# Global metrics cache
metrics_cache = {
    "steps": [],
    "losses": [],
    "ce": [],
    "bal": [],
    "z": [],
    "vram": [],
    "lr": [],
    "current": None
}

def parse_log():
    """Parse training.log and update metrics cache."""
    if not LOG_PATH.exists():
        return
    
    try:
        with open(LOG_PATH, 'r') as f:
            lines = f.readlines()
        
        steps = []
        losses = []
        ce_vals = []
        bal_vals = []
        z_vals = []
        vram_vals = []
        lr_vals = []
        current = None
        
        pattern = r'Step (\d+)/(\d+) \| loss=([\d.]+) \(ce=([\d.]+) bal=([\d.]+) z=([\d.]+)\) \| lr=([\d.e+-]+) \| VRAM=([\d.]+)/([\d.]+)GB \| ETA=([\dhms.]+)'
        
        for line in lines:
            match = re.search(pattern, line)
            if match:
                data = {
                    "step": int(match.group(1)),
                    "total": int(match.group(2)),
                    "loss": float(match.group(3)),
                    "ce": float(match.group(4)),
                    "bal": float(match.group(5)),
                    "z": float(match.group(6)),
                    "lr": match.group(7),
                    "vram_used": float(match.group(8)),
                    "vram_total": float(match.group(9)),
                    "eta": match.group(10)
                }
                steps.append(data["step"])
                losses.append(data["loss"])
                ce_vals.append(data["ce"])
                bal_vals.append(data["bal"])
                z_vals.append(data["z"])
                vram_vals.append(data["vram_used"])
                # Parse lr as float for chart
                try:
                    lr_float = float(match.group(7))
                except:
                    lr_float = 0
                lr_vals.append(lr_float)
                current = data
        
        metrics_cache["steps"] = steps
        metrics_cache["losses"] = losses
        metrics_cache["ce"] = ce_vals
        metrics_cache["bal"] = bal_vals
        metrics_cache["z"] = z_vals
        metrics_cache["vram"] = vram_vals
        metrics_cache["lr"] = lr_vals
        metrics_cache["current"] = current
        
    except Exception as e:
        print(f"Error parsing log: {e}")

class DashboardHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory="/workspace", **kwargs)
    
    def do_GET(self):
        if self.path == '/':
            self.path = '/dashboard.html'
        elif self.path == '/metrics':
            parse_log()  # Refresh before serving
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps(metrics_cache).encode())
            return
        
        return super().do_GET()
    
    def log_message(self, format, *args):
        pass  # Suppress logs

def start_server():
    with socketserver.TCPServer(("", PORT), DashboardHandler) as httpd:
        print(f"🦉 MoE Training Dashboard")
        print(f"   http://localhost:{PORT}")
        print(f"   http://0.0.0.0:{PORT}")
        httpd.serve_forever()

if __name__ == "__main__":
    start_server()
