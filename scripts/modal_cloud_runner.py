#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero-SSH Cloud GPU Launcher via Modal ($30/month FREE compute credits automatically applied!).

Lets you run A100-80GB / H100 v2 benchmarks directly from Windows PowerShell:
  pip install modal && modal setup
  modal run scripts/modal_cloud_runner.py --stage triton-bench-v2 --gpu A100-80GB
  modal run scripts/modal_cloud_runner.py --stage triton-bench-v2 --gpu H100
  modal run scripts/modal_cloud_runner.py --stage killtest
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
    .pip_install(
        "torch>=2.4.0",
        "triton>=3.1.0",
        "numpy>=1.26.0",
        "datasets>=2.19.0",
        "transformers>=4.42.0",
        "pytest>=8.0.0",
    )
    .add_local_dir(ROOT_DIR, remote_path="/workspace/p1_commutator_edge_ssm")
)

app = modal.App("p1-commutator-edge-ssm-v2", image=image)


def _execute_stage(stage: str, steps: int) -> str:
    os.chdir("/workspace/p1_commutator_edge_ssm")
    subprocess.run(["pytest", "-q"], check=True)
    if stage == "killtest":
        subprocess.run(["python", "scripts/run_48h_kill_test.py", "--steps", str(steps)], check=True)
        return open("results/kill_test_report.json", encoding="utf-8").read()
    if stage == "triton-bench":
        subprocess.run(["python", "scripts/benchmark_triton_speed.py"], check=True)
        return open("results/table3_triton_speed.json", encoding="utf-8").read()
    if stage == "triton-bench-v2":
        subprocess.run(
            [
                "python",
                "scripts/benchmark_triton_speed.py",
                "--preset",
                "medium_350m",
                "--lengths",
                "1024,2048,4096,8192,16384,32768",
                "--tokens-per-batch",
                "16384",
                "--iters",
                "20",
                "--include-full-lm",
                "--full-lm-seq-len",
                "2048",
                "--full-lm-batch",
                "4",
                "--out",
                "results/table3_v2_cloud_speed.json",
            ],
            check=True,
        )
        return open("results/table3_v2_cloud_speed.json", encoding="utf-8").read()
    raise ValueError(f"Unknown stage {stage!r}")


@app.function(gpu="A100-40GB", timeout=7200)
def run_on_a100_40gb(stage: str = "triton-bench", steps: int = 2500) -> str:
    return _execute_stage(stage, steps)


@app.function(gpu="A100-80GB", timeout=14400)
def run_on_a100_80gb(stage: str = "triton-bench-v2", steps: int = 2500) -> str:
    return _execute_stage(stage, steps)


@app.function(gpu="H100", timeout=14400)
def run_on_h100(stage: str = "triton-bench-v2", steps: int = 2500) -> str:
    return _execute_stage(stage, steps)


@app.local_entrypoint()
def main(stage: str = "triton-bench-v2", gpu: str = "A100-80GB", steps: int = 2500):
    print(f"Launching Modal cloud gpu={gpu} stage={stage}...")
    gpu_upper = gpu.upper()
    if gpu_upper == "H100":
        result_json = run_on_h100.remote(stage=stage, steps=steps)
        tag = "h100"
    elif gpu_upper == "A100-80GB":
        result_json = run_on_a100_80gb.remote(stage=stage, steps=steps)
        tag = "a100_80gb"
    else:
        result_json = run_on_a100_40gb.remote(stage=stage, steps=steps)
        tag = "a100_40gb"

    os.makedirs("results", exist_ok=True)
    out_file = f"results/modal_{stage.replace('-', '_')}_{tag}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(result_json)
    print("Cloud run finished! Downloaded JSON artifact to:", out_file)
    print(result_json)
