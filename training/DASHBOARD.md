# MoE Training Dashboard — File Index

This directory contains live monitoring tools for training your MoE model.

## Files

| File | Purpose | Usage |
|------|---------|-------|
| `dashboard.html` | Web-based dashboard UI | Served by dashboard_server.py |
| `dashboard_server.py` | HTTP server for web dashboard | `python3 dashboard_server.py` |
| `monitor.py` | Terminal-based live monitor | `python3 monitor.py` |
| `chat.py` | Interactive chat with model | `python3 chat.py --model-path ./qwen-moe-8x` |
| `restart_training.sh` | Restart training (basic) | `bash restart_training.sh` |
| `restart_training_fixed.sh` | Restart with fixed settings | `bash restart_training_fixed.sh` |

## Starting the Web Dashboard

```bash
# From the moe-training directory
python3 dashboard_server.py

# Access in browser:
# http://localhost:8888
```

If running in Docker, expose port 8888:
```bash
docker run ... -p 8888:8888 ...
```

## Dashboard Features

- 📊 **Progress tracking** — Step count, percentage complete, ETA
- 📉 **Live loss metrics** — Total, cross-entropy, balance, z-loss
- 📈 **Interactive charts** — Loss curve, VRAM usage, learning rate
- ⚙️ **System status** — GPU memory, training status
- 🔄 **Auto-refresh** — Updates every 5 seconds

## Architecture

```
training.log ──→ dashboard_server.py ──→ dashboard.html
                    (parses logs)           (displays charts)
                           │
                           └── /metrics (JSON API endpoint)
```

## Integration with README

See [README-practical.md §11 Live Dashboard](../README-practical.md#11-live-dashboard) for full documentation.

---
*Part of the MoE Training Pipeline — March 2026*
