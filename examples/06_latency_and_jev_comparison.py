"""
06. RHEN Latency Measurement vs. a SIMULATED Autoregressive Estimate
--------------------------------------------------------------------
Measures the latency of RHEN's typed decisions on your hardware and prints it next
to an estimate of what token-by-token generation might cost.

The autoregressive (AR) column is SIMULATED. No LLM is run: it is the mean forward
time of this same untrained RHEN model on 128 random tokens, multiplied by
1.5 (prefill) + 72 (assumed output tokens). It says nothing about any real LLM's
speed, accuracy or JSON error rate.
"""

from __future__ import annotations

import os
import sys
import time
from typing import List

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from rhen import (
    Choice,
    MultiChoice,
    Noul,
    Range,
    RhenConfig,
    RhenEngine,
    Score,
)


def run_benchmark(num_trials: int = 20):
    print("=" * 78)
    print("   RHEN latency (measured) vs. autoregressive estimate (SIMULATED)   ")
    print("=" * 78)

    # 1. Initialize RHEN Engine with a standard deployment config
    config = RhenConfig(
        hidden_size=256,
        intermediate_size=512,
        num_recurrent_layers=2,
        max_recurrent_loops=3,
    )
    engine = RhenEngine(config=config)

    # Realistic complex decision state
    state = (
        "Transaction Telemetry Payload:\n"
        "Account ID: acct_8829410\n"
        "Timestamp: 2026-11-07T14:22:01Z\n"
        "IP Country: RO (Anomaly vs Home Country: US)\n"
        "Transaction Amount: $14,250.00 USD\n"
        "Velocity: 4 transactions in 90 seconds\n"
        "Device Fingerprint: NEW_DEVICE_UNVERIFIED\n"
        "Risk Score History: [0.12, 0.15, 0.88, 0.94]\n"
        "Prior Fraud Reports: 0\n"
        "Merchant Category: WireTransfer / HighRisk"
    )

    # Mixed bundle of typed questions evaluated concurrently in JEV
    questions = [
        Noul(proposition="Is this transaction classified as high-risk anomaly?"),
        Choice(
            question="Mitigation Policy Action",
            options=["Approve", "HoldForReview", "ChallengeWithStepUpMFA", "DeclineAndBlock"],
        ),
        Score(
            question="Dynamic Fraud Confidence Score",
            min_score=1.0,
            max_score=100.0,
        ),
        MultiChoice(
            question="Enforcement Protocols",
            options=["FreezeCard", "NotifyRiskDesk", "QuarantineSession", "RequireBiometrics", "AuditLog"],
            threshold=0.5,
        ),
        Range(
            question="Allowed Safe Credit Window ($)",
            min_val=0.0,
            max_val=25000.0,
        ),
    ]

    print("\n[Scenario]: Automated Financial Security Triage")
    print(f"State Size: {len(state)} chars | Questions per Decision Bundle: {len(questions)}")
    print(f"Trial Runs: {num_trials}\n")

    # -------------------------------------------------------------
    # 2. Benchmark RHEN JEV Parallel Readout
    # -------------------------------------------------------------
    print("--> Benchmarking RHEN Single Forward-Pass JEV Readout...")

    # Warmup
    for _ in range(5):
        _ = engine.evaluate(state, questions)

    rhen_latencies: List[float] = []

    t_start = time.perf_counter()
    for _ in range(num_trials):
        t0 = time.perf_counter()
        engine.evaluate(state, questions)
        t1 = time.perf_counter()

        rhen_latencies.append((t1 - t0) * 1000.0)

    rhen_total_time = time.perf_counter() - t_start

    # -------------------------------------------------------------
    # 3. SIMULATED autoregressive estimate (no LLM is run)
    # -------------------------------------------------------------
    print("--> Estimating autoregressive cost (SIMULATED, not an LLM measurement)...")

    input_ids = torch.randint(0, config.vocab_size, (1, 128))
    with torch.no_grad():
        step_times = []
        for _ in range(num_trials):
            t0 = time.perf_counter()
            _ = engine.model(input_ids)
            t1 = time.perf_counter()
            step_times.append((t1 - t0) * 1000.0)

    target_tokens_per_decision = 72
    ar_mean_ms = (1.5 + target_tokens_per_decision) * sum(step_times) / len(step_times)

    # -------------------------------------------------------------
    # 4. Results
    # -------------------------------------------------------------
    rhen_mean_ms = sum(rhen_latencies) / len(rhen_latencies)
    rhen_p95_ms = sorted(rhen_latencies)[int(0.95 * len(rhen_latencies))]
    rhen_throughput = num_trials / rhen_total_time

    print("\n" + "=" * 78)
    print("                      LATENCY RESULTS                      ")
    print("=" * 78)
    print(f"{'Metric':<30} | {'RHEN (measured)':<20} | {'AR (SIMULATED)':<20}")
    print("-" * 78)
    print(f"{'Mean Latency (ms)':<30} | {rhen_mean_ms:<20.2f} | {ar_mean_ms:<20.2f}")
    print(f"{'P95 Latency (ms)':<30} | {rhen_p95_ms:<20.2f} | {'-':<20}")
    print(f"{'Throughput (decisions/sec)':<30} | {rhen_throughput:<20.1f} | {'-':<20}")
    print(f"{'Tokens Generated / Decision':<30} | {'0':<20} | {'72 (assumed)':<20}")
    print("=" * 78)
    print("\nThe model is untrained, so decisions are not meaningful. The AR column is a model")
    print("of cost, not a comparison against a real LLM.\n")


if __name__ == "__main__":
    run_benchmark(num_trials=20)
