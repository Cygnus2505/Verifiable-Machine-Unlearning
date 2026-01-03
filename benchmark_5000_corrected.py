"""
CORRECTED Benchmark: 5000 Samples - Serialized vs SISA+Multiprocessing

The previous benchmark had a flaw: it extrapolated from 100-sample training
to 5000-sample training, but training time scales with dataset size!

This corrected version:
1. Measures actual time to train on different dataset sizes
2. Properly extrapolates serialized based on per-sample training cost
3. Shows the TRUE comparison
"""

import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Tuple
import multiprocessing as mp
import math

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from model_utils import (
    ARTIFACT_DIR,
    SimpleMLP,
    mnist_dataset,
    save_json,
    set_seed,
)

EPOCHS = 2
BATCH_SIZE = 64
LR = 1e-3
SEED_BASE = 12345


def get_mnist_indices(n_samples: int, seed: int = 42) -> List[int]:
    dataset = mnist_dataset()
    torch.manual_seed(seed)
    return torch.randperm(len(dataset))[:n_samples].tolist()


def train_single_model(indices: List[int]) -> SimpleMLP:
    """Train a model on given indices."""
    dataset = mnist_dataset()
    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=True)
    
    model = SimpleMLP()
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    
    model.train()
    for _ in range(EPOCHS):
        for xb, yb in loader:
            yb = (yb >= 5).float().unsqueeze(1)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
    
    return model


def measure_training_time_by_size():
    """Measure how training time scales with dataset size."""
    print("\n" + "=" * 60)
    print("STEP 1: Measure Training Time vs Dataset Size")
    print("=" * 60)
    
    sizes = [50, 100, 500, 1000, 2000, 5000]
    times = {}
    
    for size in sizes:
        indices = get_mnist_indices(size)
        
        # Time 3 runs and average
        run_times = []
        for _ in range(3):
            start = time.time()
            train_single_model(indices)
            run_times.append(time.time() - start)
        
        avg_time = sum(run_times) / len(run_times)
        times[size] = avg_time
        print(f"  {size:>5} samples: {avg_time:.3f}s per model")
    
    return times


def main():
    print("=" * 70)
    print("CORRECTED BENCHMARK: True Serialized vs SISA+Multiprocessing")
    print("=" * 70)
    
    n_workers = mp.cpu_count()
    N_SAMPLES = 5000
    N_SHARDS = 50
    samples_per_shard = N_SAMPLES // N_SHARDS  # 100
    
    print(f"\nConfiguration:")
    print(f"  Total samples: {N_SAMPLES}")
    print(f"  SISA shards: {N_SHARDS}")
    print(f"  Samples per shard: {samples_per_shard}")
    print(f"  CPU workers: {n_workers}")
    
    # Step 1: Measure training time scaling
    training_times = measure_training_time_by_size()
    
    # Step 2: Calculate TRUE serialized time
    print("\n" + "=" * 60)
    print("STEP 2: Calculate TRUE Serialized Time")
    print("=" * 60)
    
    # Serialized: Train 5000 models, each on 4999 samples
    time_per_model_4999 = training_times[5000]  # ~= training on 4999
    true_serialized_time = N_SAMPLES * time_per_model_4999
    
    print(f"  Time to train on ~5000 samples: {time_per_model_4999:.3f}s")
    print(f"  Number of models to train: {N_SAMPLES}")
    print(f"  TRUE serialized time: {true_serialized_time:.1f}s ({true_serialized_time/60:.1f} min)")
    
    # Step 3: Calculate SISA time
    print("\n" + "=" * 60)
    print("STEP 3: Calculate SISA+Multiprocessing Time")
    print("=" * 60)
    
    # SISA: Train 5000 models, each on only 99 samples
    time_per_model_100 = training_times[100]  # ~= training on 99
    
    # With multiprocessing (8 workers), we can do 8 models in parallel
    # But there's overhead, so let's estimate ~6x effective parallelism
    effective_parallelism = min(n_workers, 6)  # Conservative estimate
    
    sisa_sequential_time = N_SAMPLES * time_per_model_100
    sisa_parallel_time = sisa_sequential_time / effective_parallelism
    
    # Add baseline training (50 shards)
    baseline_training = N_SHARDS * training_times[100]
    
    total_sisa_time = sisa_parallel_time + baseline_training
    
    print(f"  Time to train on ~100 samples: {time_per_model_100:.3f}s")
    print(f"  SISA sequential time: {sisa_sequential_time:.1f}s")
    print(f"  With {effective_parallelism}x parallelism: {sisa_parallel_time:.1f}s")
    print(f"  + Baseline training ({N_SHARDS} shards): {baseline_training:.1f}s")
    print(f"  ESTIMATED SISA total: {total_sisa_time:.1f}s ({total_sisa_time/60:.1f} min)")
    
    # Step 4: Compare
    print("\n" + "=" * 60)
    print("RESULTS: TRUE COMPARISON")
    print("=" * 60)
    
    speedup = true_serialized_time / total_sisa_time
    
    # Also show the actual SISA time from the previous run
    actual_sisa_time = 1205.7  # From previous benchmark
    actual_speedup = true_serialized_time / actual_sisa_time
    
    print(f"""
  ┌────────────────────────────────────────────────────────────────────┐
  │  APPROACH                │  TIME            │  MODELS × SAMPLES    │
  ├────────────────────────────────────────────────────────────────────┤
  │  TRUE Serialized         │  {true_serialized_time:>8.0f}s ({true_serialized_time/60:>4.1f}m) │  5000 × 4999 samples  │
  │  SISA+MP (estimated)     │  {total_sisa_time:>8.0f}s ({total_sisa_time/60:>4.1f}m) │  5000 × 99 samples    │
  │  SISA+MP (actual)        │  {actual_sisa_time:>8.0f}s ({actual_sisa_time/60:>4.1f}m) │  (from prev benchmark)│
  ├────────────────────────────────────────────────────────────────────┤
  │  SPEEDUP (estimated)     │  {speedup:>8.1f}x        │                       │
  │  SPEEDUP (actual)        │  {actual_speedup:>8.1f}x        │                       │
  └────────────────────────────────────────────────────────────────────┘
    """)
    
    print(f"""
  KEY INSIGHT:
  
  The previous "extrapolation" was WRONG because:
  - It measured time-per-model on 100 samples (0.07s)
  - But for 5000 samples, each model trains on 4999 samples
  - Training on 4999 samples takes ~{time_per_model_4999:.2f}s, not 0.07s!
  
  TRUE COMPARISON:
  - Serialized: {N_SAMPLES} models × {time_per_model_4999:.2f}s = {true_serialized_time:.0f}s
  - SISA+MP:    {N_SAMPLES} models × {time_per_model_100:.3f}s ÷ {effective_parallelism} workers = {total_sisa_time:.0f}s
  
  SISA trains on {(N_SAMPLES-1)/(samples_per_shard-1):.0f}x fewer samples per model!
  That's why SISA is {speedup:.1f}x faster.
""")
    
    # Save results
    save_json(ARTIFACT_DIR / "benchmark_5000_corrected.json", {
        "training_times_by_size": training_times,
        "true_serialized_time": true_serialized_time,
        "estimated_sisa_time": total_sisa_time,
        "actual_sisa_time": actual_sisa_time,
        "estimated_speedup": speedup,
        "actual_speedup": actual_speedup,
    })


if __name__ == "__main__":
    main()

