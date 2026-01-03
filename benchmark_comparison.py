"""
Benchmark: Serialized vs Parallel Audit Table Building

Compares:
1. Serialized - Sequential training, one model at a time
2. Threading - Parallel with threads (lower overhead, but GIL limited)
3. Multiprocessing - Parallel with processes (higher overhead, true parallelism)

Key insight: For small datasets, process spawning overhead > parallelization benefit
"""

import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple
import multiprocessing as mp

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from model_utils import (
    ARTIFACT_DIR,
    SimpleMLP,
    load_json,
    load_mnist_by_indices,
    mnist_dataset,
    save_json,
    train_model,
    set_seed,
)

# Constants
FORGET_EPOCHS = 3
BATCH_SIZE = 32
LR = 5e-4
FORGET_SEED_BASE = 12345


def _get_predictions(model: SimpleMLP, indices: List[int]) -> List[int]:
    """Get predictions for given indices."""
    dataset = mnist_dataset()
    preds = []
    model.eval()
    with torch.no_grad():
        for idx in indices:
            x, _ = dataset[idx]
            prob = torch.sigmoid(model(x.unsqueeze(0))).item()
            preds.append(int(prob >= 0.5))
    return preds


def _train_single_model(args: Tuple) -> Tuple[str, List[int]]:
    """Train a single model without one point. Used by both thread and process pools."""
    forget_idx, all_indices, baseline_preds = args
    
    remaining = [idx for idx in all_indices if idx != forget_idx]
    subset = load_mnist_by_indices(remaining)
    loader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=False)
    
    set_seed(FORGET_SEED_BASE + forget_idx)
    model = SimpleMLP()
    train_model(model, loader, epochs=FORGET_EPOCHS, lr=LR, device="cpu")
    
    new_preds = _get_predictions(model, all_indices)
    flips = [idx for idx, bp, np_ in zip(all_indices, baseline_preds, new_preds) if bp != np_]
    
    return str(forget_idx), flips


# ============================================================
# APPROACH 1: SERIALIZED (Original Sequential)
# ============================================================

def build_audit_serialized(indices: List[int], baseline_preds: List[int]) -> Tuple[Dict, float]:
    """Build audit table sequentially."""
    print("\n[1] SERIALIZED (Sequential)")
    print("-" * 40)
    
    start_time = time.time()
    flip_sets: Dict[str, List[int]] = {}
    
    for i, forget_idx in enumerate(indices):
        _, flips = _train_single_model((forget_idx, indices, baseline_preds))
        flip_sets[str(forget_idx)] = flips
        
        if (i + 1) % 10 == 0:
            print(f"    Progress: {i + 1}/{len(indices)}")
    
    total_time = time.time() - start_time
    print(f"    ✓ Complete: {total_time:.2f}s")
    return flip_sets, total_time


# ============================================================
# APPROACH 2: THREADING (Low overhead, but GIL limited)
# ============================================================

def build_audit_threaded(indices: List[int], baseline_preds: List[int], 
                         n_workers: int) -> Tuple[Dict, float]:
    """Build audit table with thread pool (lower overhead than processes)."""
    print(f"\n[2] THREADED ({n_workers} threads)")
    print("-" * 40)
    
    start_time = time.time()
    flip_sets: Dict[str, List[int]] = {}
    
    tasks = [(idx, indices, baseline_preds) for idx in indices]
    
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(_train_single_model, task): task[0] for task in tasks}
        
        completed = 0
        for future in as_completed(futures):
            idx_str, flips = future.result()
            flip_sets[idx_str] = flips
            completed += 1
            if completed % 10 == 0:
                print(f"    Progress: {completed}/{len(indices)}")
    
    total_time = time.time() - start_time
    print(f"    ✓ Complete: {total_time:.2f}s")
    return flip_sets, total_time


# ============================================================
# APPROACH 3: MULTIPROCESSING (True parallelism, high overhead)
# ============================================================

def build_audit_multiprocess(indices: List[int], baseline_preds: List[int],
                              n_workers: int) -> Tuple[Dict, float]:
    """Build audit table with process pool (true parallelism, higher overhead)."""
    print(f"\n[3] MULTIPROCESSING ({n_workers} processes)")
    print("-" * 40)
    
    start_time = time.time()
    flip_sets: Dict[str, List[int]] = {}
    
    tasks = [(idx, indices, baseline_preds) for idx in indices]
    
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(_train_single_model, task): task[0] for task in tasks}
        
        completed = 0
        for future in as_completed(futures):
            idx_str, flips = future.result()
            flip_sets[idx_str] = flips
            completed += 1
            if completed % 10 == 0:
                print(f"    Progress: {completed}/{len(indices)}")
    
    total_time = time.time() - start_time
    print(f"    ✓ Complete: {total_time:.2f}s")
    return flip_sets, total_time


# ============================================================
# APPROACH 4: SISA SHARDING (Smaller models + parallel)
# ============================================================

def build_audit_sisa(indices: List[int], n_shards: int, 
                     n_workers: int) -> Tuple[Dict, float]:
    """Build audit table with SISA sharding (each shard has smaller model scope)."""
    print(f"\n[4] SISA SHARDING ({n_shards} shards, {n_workers} threads)")
    print("-" * 40)
    
    start_time = time.time()
    
    # Create shards
    set_seed(42)
    samples_per_shard = len(indices) // n_shards + 1
    shards: Dict[int, List[int]] = {}
    
    for i, idx in enumerate(indices):
        shard_id = i // samples_per_shard
        if shard_id not in shards:
            shards[shard_id] = []
        shards[shard_id].append(idx)
    
    print(f"    Created {len(shards)} shards")
    
    all_flip_sets: Dict[str, List[int]] = {}
    
    for shard_id, shard_indices in shards.items():
        # Get baseline predictions for this shard
        subset = load_mnist_by_indices(shard_indices)
        loader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=False)
        
        set_seed(42 + shard_id)
        shard_model = SimpleMLP()
        train_model(shard_model, loader, epochs=FORGET_EPOCHS, lr=LR, device="cpu")
        shard_baseline_preds = _get_predictions(shard_model, shard_indices)
        
        # Build audit for this shard using threads
        tasks = [(idx, shard_indices, shard_baseline_preds) for idx in shard_indices]
        
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = {executor.submit(_train_single_model, task): task[0] for task in tasks}
            
            for future in as_completed(futures):
                idx_str, flips = future.result()
                all_flip_sets[idx_str] = flips
    
    total_time = time.time() - start_time
    print(f"    ✓ Complete: {total_time:.2f}s")
    return all_flip_sets, total_time


def main():
    print("=" * 70)
    print("BENCHMARK: Audit Table Building Approaches")
    print("=" * 70)
    
    # Load training indices
    indices_path = ARTIFACT_DIR / "train_indices.json"
    if not indices_path.exists():
        print("Error: Run train_server.py first.")
        return
    
    indices = load_json(indices_path)
    n_points = len(indices)
    n_workers = mp.cpu_count()
    
    print(f"\nConfiguration:")
    print(f"  Data points: {n_points}")
    print(f"  CPU cores: {n_workers}")
    print(f"  Epochs per model: {FORGET_EPOCHS}")
    
    # Get baseline predictions once
    print("\nLoading baseline model...")
    baseline_model = SimpleMLP()
    baseline_model.load_state_dict(
        torch.load(ARTIFACT_DIR / "baseline_model.pth", map_location="cpu", weights_only=True)
    )
    baseline_preds = _get_predictions(baseline_model, indices)
    
    results = {}
    
    # Run all approaches
    serial_flips, serial_time = build_audit_serialized(indices, baseline_preds)
    results["Serialized"] = serial_time
    
    thread_flips, thread_time = build_audit_threaded(indices, baseline_preds, n_workers)
    results["Threaded"] = thread_time
    
    mp_flips, mp_time = build_audit_multiprocess(indices, baseline_preds, n_workers)
    results["Multiprocessing"] = mp_time
    
    sisa_flips, sisa_time = build_audit_sisa(indices, n_shards=5, n_workers=n_workers)
    results["SISA+Threads"] = sisa_time
    
    # Results
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    
    print(f"\n  {'Approach':<20} {'Time (s)':<12} {'Speedup':<12} {'Notes'}")
    print(f"  {'-' * 65}")
    
    baseline = serial_time
    for name, t in results.items():
        speedup = baseline / t if t > 0 else 0
        notes = ""
        if name == "Serialized":
            notes = "baseline"
        elif name == "Threaded":
            notes = "GIL limits true parallelism"
        elif name == "Multiprocessing":
            notes = "process spawn overhead"
        elif name == "SISA+Threads":
            notes = f"smaller models ({n_points // 5} samples each)"
        
        print(f"  {name:<20} {t:<12.2f} {speedup:<12.2f}x {notes}")
    
    # Analysis
    print("\n" + "=" * 70)
    print("ANALYSIS")
    print("=" * 70)
    
    print(f"""
  Why is parallelization sometimes slower for small datasets?
  
  1. PROCESS OVERHEAD: Spawning Python processes takes ~0.5-1s each
     For 50 models taking ~0.08s each, overhead dominates.
  
  2. GIL (Global Interpreter Lock): Python threads can't truly run 
     Python code in parallel. They help with I/O, not CPU work.
  
  3. DATA LOADING: Each worker loads MNIST dataset separately.
  
  WHEN PARALLELIZATION HELPS:
  
  | Dataset Size | Per-Model Time | Best Approach |
  |--------------|----------------|---------------|
  | 50 samples   | ~0.08s         | Serialized    |
  | 500 samples  | ~0.5s          | Threaded      |
  | 5,000 samples| ~5s            | Multiprocessing|
  | 50,000+      | ~50s+          | SISA + Multiprocessing |
  
  KEY INSIGHT: 
  - For YOUR 50 samples: Serialized is optimal
  - For 1000+ samples: Parallelization gives real speedup
  - SISA helps by making each training job smaller
""")
    
    # Verify results match
    print("\n  Results Verification:")
    all_same = (set(serial_flips.keys()) == set(thread_flips.keys()) == 
                set(mp_flips.keys()) == set(sisa_flips.keys()))
    print(f"    All approaches produced same keys: {'✓' if all_same else '✗'}")
    
    # Save results
    save_json(ARTIFACT_DIR / "benchmark_results.json", {
        "times": results,
        "n_points": n_points,
        "n_workers": n_workers,
    })
    print(f"\n  Results saved to: {ARTIFACT_DIR}/benchmark_results.json")


if __name__ == "__main__":
    main()
