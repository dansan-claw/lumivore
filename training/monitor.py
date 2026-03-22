#!/usr/bin/env python3
"""
Live training monitor for MoE Stage 1
Usage: python3 monitor.py
"""

import re
import sys
import time
from pathlib import Path
from datetime import datetime

def clear_screen():
    print("\033[2J\033[H", end="")

def format_time(seconds):
    hours = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    return f"{hours}h {mins}m"

def draw_progress_bar(current, total, width=50):
    pct = current / total
    filled = int(width * pct)
    bar = "█" * filled + "░" * (width - filled)
    return f"[{bar}] {pct*100:.1f}%"

def parse_log_line(line):
    """Parse a training log line and return metrics dict."""
    # Match pattern: Step X/Y | loss=... (ce=... bal=... z=...) | lr=... | VRAM=... | ETA=...
    pattern = r'Step (\d+)/(\d+) \| loss=([\d.]+) \(ce=([\d.]+) bal=([\d.]+) z=([\d.]+)\) \| lr=([\d.e+-]+) \| VRAM=([\d.]+)/([\d.]+)GB \| ETA=([\dhms.]+)'
    match = re.search(pattern, line)
    if match:
        return {
            'step': int(match.group(1)),
            'total': int(match.group(2)),
            'loss': float(match.group(3)),
            'ce': float(match.group(4)),
            'bal': float(match.group(5)),
            'z': float(match.group(6)),
            'lr': match.group(7),
            'vram_used': float(match.group(8)),
            'vram_total': float(match.group(9)),
            'eta': match.group(10)
        }
    return None

def display_dashboard(metrics_history):
    if not metrics_history:
        print("Waiting for training data...")
        return
    
    latest = metrics_history[-1]
    
    clear_screen()
    
    # Header
    print("╔" + "═" * 68 + "╗")
    print("║" + "  🦉 MoE Stage 1 Training Monitor".center(68) + "║")
    print("╠" + "═" * 68 + "╣")
    
    # Progress
    progress = latest['step'] / latest['total']
    print(f"║  Progress: {draw_progress_bar(latest['step'], latest['total'], 45):<53} ║")
    print(f"║  Step: {latest['step']}/{latest['total']} ({progress*100:.1f}%)                              ║")
    print("╠" + "═" * 68 + "╣")
    
    # Loss metrics
    print(f"║  📊 Loss Metrics                                                   ║")
    print(f"║    Total Loss:    {latest['loss']:.4f}                                          ║")
    print(f"║    Cross-Entropy: {latest['ce']:.4f}                                          ║")
    print(f"║    Balance:       {latest['bal']:.4f}                                          ║")
    print(f"║    Z-Loss:        {latest['z']:.4f}                                          ║")
    print("╠" + "═" * 68 + "╣")
    
    # Training info
    print(f"║  ⚙️  Training Info                                                 ║")
    print(f"║    Learning Rate: {latest['lr']}                                      ║")
    print(f"║    VRAM:          {latest['vram_used']:.1f}/{latest['vram_total']:.0f} GB ({latest['vram_used']/latest['vram_total']*100:.1f}%)               ║")
    print(f"║    ETA:           {latest['eta']:<20}                              ║")
    
    # Mini loss chart
    if len(metrics_history) >= 10:
        print("╠" + "═" * 68 + "╣")
        print(f"║  📈 Loss Trend (last {min(20, len(metrics_history))} steps)                                    ║")
        recent = metrics_history[-20:]
        losses = [m['ce'] for m in recent]
        min_loss, max_loss = min(losses), max(losses)
        if max_loss > min_loss:
            for m in recent[::2]:  # Every other for space
                bar_len = int((m['ce'] - min_loss) / (max_loss - min_loss) * 40) if max_loss > min_loss else 20
                bar = "█" * bar_len + "░" * (40 - bar_len)
                print(f"║    Step {m['step']:>4}: {bar} {m['ce']:.3f}       ║")
    
    # Timestamp
    print("╠" + "═" * 68 + "╣")
    print(f"║  Last Update: {datetime.now().strftime('%H:%M:%S'):<51} ║")
    print("╚" + "═" * 68 + "╝")
    print("\n  Press Ctrl+C to exit")

def main():
    log_path = Path("/workspace/training.log")
    
    if not log_path.exists():
        print(f"Log file not found: {log_path}")
        print("Training may not have started yet.")
        sys.exit(1)
    
    metrics_history = []
    
    try:
        while True:
            # Read the log file
            if log_path.exists():
                with open(log_path, 'r') as f:
                    lines = f.readlines()
                
                # Parse recent steps
                for line in lines:
                    metric = parse_log_line(line)
                    if metric:
                        # Only add if it's a new step
                        if not metrics_history or metric['step'] != metrics_history[-1]['step']:
                            metrics_history.append(metric)
                
                # Keep only last 100 entries for memory
                if len(metrics_history) > 100:
                    metrics_history = metrics_history[-100:]
            
            display_dashboard(metrics_history)
            time.sleep(5)  # Update every 5 seconds
            
    except KeyboardInterrupt:
        print("\n\nMonitor stopped.")

if __name__ == "__main__":
    main()
