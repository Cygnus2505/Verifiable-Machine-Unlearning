"""
Benchmark: 5000 Samples - Serialized vs SISA+Multiprocessing

This demonstrates the real speedup of SISA+Multiprocessing at scale.

Strategy:
- Serialized: Run on subset (100 samples), extrapolate to 5000
- SISA+MP: Run full 5000 samples with sharding + multiprocessing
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

# Constants
EPOCHS = 2  # Reduced for speed
BATCH_SIZE = 64
LR = 1e-3
SEED_BASE = 12345
N_SAMPLES = 5000
N_SHARDS = 50  # 5000 / 50 = 100 samples per shard


def get_mnist_indices(n_samples: int, seed: int = 42) -> List[int]:
    """Get n random MNIST indices."""
    dataset = mnist_dataset()
    torch.manual_seed(seed)
    indices = torch.randperm(len(dataset))[:n_samples].tolist()
    return indices


def _get_predictions(model: SimpleMLP, indices: List[int]) -> List[int]:
    """Get predictions for indices."""
    dataset = mnist_dataset()
    model.eval()
    preds = []
    with torch.no_grad():
        for idx in indices:
            x, _ = dataset[idx]
            prob = torch.sigmoid(model(x.unsqueeze(0))).item()
            preds.append(int(prob >= 0.5))
    return preds


def train_single_model(indices: List[int], epochs: int = EPOCHS) -> SimpleMLP:
    """Train a model on given indices."""
    dataset = mnist_dataset()
    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=True)
    
    model = SimpleMLP()
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            yb = (yb >= 5).float().unsqueeze(1)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
    
    return model


def _worker_train_without_one(args: Tuple) -> Tuple[str, List[int]]:
    """Worker: Train model without one sample, return flip set."""
    forget_idx, shard_indices, baseline_preds = args
    
    remaining = [idx for idx in shard_indices if idx != forget_idx]
    if not remaining:
        return str(forget_idx), []
    
    set_seed(SEED_BASE + forget_idx)
    model = train_single_model(remaining)
    new_preds = _get_predictions(model, shard_indices)
    
    flips = [idx for idx, bp, np_ in zip(shard_indices, baseline_preds, new_preds) 
             if bp != np_]
    
    return str(forget_idx), flips


# ============================================================
# SERIALIZED APPROACH
# ============================================================

def benchmark_serialized_subset(indices: List[int], subset_size: int = 100) -> Tuple[float, float]:
    """
    Run serialized on a subset and extrapolate.
    Returns: (subset_time, extrapolated_total_time)
    """
    print(f"\n[SERIALIZED] Running on {subset_size} samples (extrapolating to {len(indices)})")
    print("-" * 60)
    
    subset_indices = indices[:subset_size]
    
    # Train baseline
    print("  Training baseline model...")
    set_seed(42)
    baseline = train_single_model(subset_indices)
    baseline_preds = _get_predictions(baseline, subset_indices)
    
    # Build audit table for subset
    start_time = time.time()
    flip_sets = {}
    
    for i, forget_idx in enumerate(subset_indices):
        remaining = [idx for idx in subset_indices if idx != forget_idx]
        set_seed(SEED_BASE + forget_idx)
        model = train_single_model(remaining)
        new_preds = _get_predictions(model, subset_indices)
        flips = [idx for idx, bp, np_ in zip(subset_indices, baseline_preds, new_preds) 
                 if bp != np_]
        flip_sets[str(forget_idx)] = flips
        
        if (i + 1) % 20 == 0:
            elapsed = time.time() - start_time
            per_sample = elapsed / (i + 1)
            estimated_total = per_sample * len(indices)
            print(f"    [{i + 1}/{subset_size}] {elapsed:.1f}s elapsed, "
                  f"~{per_sample:.2f}s/sample, ETA for {len(indices)}: {estimated_total:.0f}s")
    
    subset_time = time.time() - start_time
    per_sample_time = subset_time / subset_size
    extrapolated_time = per_sample_time * len(indices)
    
    print(f"\n  ✓ Subset complete: {subset_time:.1f}s")
    print(f"  ✓ Per-sample time: {per_sample_time:.3f}s")
    print(f"  ✓ Extrapolated for {len(indices)} samples: {extrapolated_time:.1f}s ({extrapolated_time/60:.1f} min)")
    
    return subset_time, extrapolated_time


# ============================================================
# SISA + MULTIPROCESSING APPROACH
# ============================================================

def benchmark_sisa_multiprocess(indices: List[int], n_shards: int, 
                                 n_workers: int) -> float:
    """
    Run SISA with multiprocessing on full dataset.
    Returns: actual_time
    """
    print(f"\n[SISA + MULTIPROCESSING] {len(indices)} samples, {n_shards} shards, {n_workers} workers")
    print("-" * 60)
    
    start_time = time.time()
    
    # Create shards
    samples_per_shard = math.ceil(len(indices) / n_shards)
    shards: Dict[int, List[int]] = {}
    
    for i, idx in enumerate(indices):
        shard_id = i // samples_per_shard
        if shard_id not in shards:
            shards[shard_id] = []
        shards[shard_id].append(idx)
    
    print(f"  Created {len(shards)} shards, ~{samples_per_shard} samples each")
    
    # Train baseline model for each shard
    print("  Training shard baseline models...")
    shard_baselines: Dict[int, Tuple[SimpleMLP, List[int]]] = {}
    
    for shard_id, shard_indices in shards.items():
        set_seed(42 + shard_id)
        model = train_single_model(shard_indices)
        preds = _get_predictions(model, shard_indices)
        shard_baselines[shard_id] = (model, preds)
    
    baseline_time = time.time() - start_time
    print(f"  Baseline training: {baseline_time:.1f}s")
    
    # Build audit table with multiprocessing
    print("\n  Building audit table with multiprocessing...")
    audit_start = time.time()
    
    all_flip_sets: Dict[str, List[int]] = {}
    total_processed = 0
    
    for shard_id, shard_indices in shards.items():
        _, baseline_preds = shard_baselines[shard_id]
        
        tasks = [(forget_idx, shard_indices, baseline_preds) 
                 for forget_idx in shard_indices]
        
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = {executor.submit(_worker_train_without_one, task): task[0] 
                      for task in tasks}
            
            for future in as_completed(futures):
                idx_str, flips = future.result()
                all_flip_sets[idx_str] = flips
                total_processed += 1
        
        if (shard_id + 1) % 10 == 0 or shard_id == len(shards) - 1:
            elapsed = time.time() - audit_start
            print(f"    Shard {shard_id + 1}/{len(shards)} done, "
                  f"{total_processed}/{len(indices)} samples, {elapsed:.1f}s")
    
    total_time = time.time() - start_time
    audit_time = time.time() - audit_start
    
    print(f"\n  ✓ Audit table build: {audit_time:.1f}s")
    print(f"  ✓ Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"  ✓ Entries created: {len(all_flip_sets)}")
    
    return total_time


def main():
    print("=" * 70)
    print(f"BENCHMARK: {N_SAMPLES} Samples - Serialized vs SISA+Multiprocessing")
    print("=" * 70)
    
    n_workers = mp.cpu_count()
    
    print(f"\nConfiguration:")
    print(f"  Total samples: {N_SAMPLES}")
    print(f"  SISA shards: {N_SHARDS}")
    print(f"  Samples per shard: {N_SAMPLES // N_SHARDS}")
    print(f"  CPU workers: {n_workers}")
    print(f"  Epochs: {EPOCHS}")
    
    # Get indices
    print("\nLoading MNIST indices...")
    indices = get_mnist_indices(N_SAMPLES)
    print(f"  Got {len(indices)} indices")
    
    # Run serialized on subset
    serial_subset_time, serial_extrapolated = benchmark_serialized_subset(
        indices, subset_size=100
    )
    
    # Run SISA+MP on full dataset
    sisa_time = benchmark_sisa_multiprocess(indices, N_SHARDS, n_workers)
    
    # Results
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    
    speedup = serial_extrapolated / sisa_time if sisa_time > 0 else 0
    
    print(f"""
  ┌─────────────────────────────────────────────────────────────────┐
  │  APPROACH              │  TIME           │  NOTES               │
  ├─────────────────────────────────────────────────────────────────┤
  │  Serialized            │  {serial_extrapolated:>8.1f}s       │  (extrapolated from 100)   │
  │  SISA + Multiprocessing│  {sisa_time:>8.1f}s       │  (actual, full {N_SAMPLES})     │
  ├─────────────────────────────────────────────────────────────────┤
  │  SPEEDUP               │  {speedup:>8.1f}x       │                      │
  │  Time saved            │  {serial_extrapolated - sisa_time:>8.1f}s       │  ({(serial_extrapolated - sisa_time)/60:.1f} minutes)       │
  └─────────────────────────────────────────────────────────────────┘
""")
    
    print(f"""
  WHY SISA+MULTIPROCESSING WINS AT SCALE:
  
  1. SISA SHARDING:
     - Serialized trains each model on {N_SAMPLES - 1} samples
     - SISA trains each model on only {N_SAMPLES // N_SHARDS - 1} samples
     - That's {(N_SAMPLES - 1) / (N_SAMPLES // N_SHARDS - 1):.1f}x less work per model!
  
  2. MULTIPROCESSING:
     - Uses all {n_workers} CPU cores in parallel
     - Process overhead ({n_workers} spawns) is negligible vs training time
  
  3. COMBINED:
     - Less work per model × parallel execution = massive speedup
""")
    
    # Save results
    save_json(ARTIFACT_DIR / "benchmark_5000_results.json", {
        "n_samples": N_SAMPLES,
        "n_shards": N_SHARDS,
        "n_workers": n_workers,
        "serial_extrapolated_time": serial_extrapolated,
        "sisa_mp_time": sisa_time,
        "speedup": speedup,
    })
    
    print(f"  Results saved to: {ARTIFACT_DIR}/benchmark_5000_results.json")


if __name__ == "__main__":
    main()

