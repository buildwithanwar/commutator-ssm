#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero-SSH Cloud GPU Launcher via Modal ($30/month FREE compute credits automatically applied!).

Lets you run on a Linux NVIDIA A100 / H100 directly from Windows PowerShell in 2 commands:
  pip install modal
  modal setup
  modal run scripts/modal_cloud_runner.py --stage killtest
  modal run scripts/modal_cloud_runner.py --stage triton-bench
"""
from __future__ import annotations
import os
import subprocess

try:
    import modal
except ImportError:
    raise SystemExit("Install modal first: `pip install modal && modal setup`")

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.4.0", "triton>=3.1.0", "numpy>=1.26.0", "datasets>=2.19.0", "transformers>=4.42.0", "pytest>=8.0.0")
    .add_local_dir(ROOT_DIR, remote_path="/workspace/p1_commutator_edge_ssm")
)

app = modal.App("p1-commutator-edge-ssm", image=image)


@app.function(gpu="A100-40GB", timeout=7200)
def run_remote_stage(stage: str = "killtest", steps: int = 2500) -> str:
    os.chdir("/workspace/p1_commutator_edge_ssm")
    subprocess.run(["pytest", "-q"], check=True)
    if stage == "killtest":
        subprocess.run(["python", "scripts/run_48h_kill_test.py", "--steps", str(steps)], check=True)
        return open("results/kill_test_report.json", encoding="utf-8").read()
    if stage == "triton-bench":
        subprocess.run(["python", "scripts/benchmark_triton_speed.py"], check=True)
        return open("results/table3_triton_speed.json", encoding="utf-8").read()
    raise ValueError(f"Unknown stage {stage!r}")


@app.local_entrypoint()
def main(stage: str = "killtest", steps: int = 2500):
    print(f"Launching Modal cloud A100 stage={stage} (billed per-second against $30/mo free tier)...")
    result_json = run_remote_stage.remote(stage=stage, steps=steps)
    os.makedirs("results", exist_ok=True)
    out_file = "results/modal_kill_test.json" if stage == "killtest" else "results/modal_triton_speed.json"
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(result_json)
    print("Cloud run finished! Downloaded JSON artifact to:", out_file)
    print(result_json)
