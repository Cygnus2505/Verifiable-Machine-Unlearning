"""
Verification: SISA Serialized vs SISA Parallel

This script verifies that SISA parallelization produces the same
flip sets as SISA serialized, ensuring correctness.

SISA approach:
- Data is split into K shards
- Each shard has its own baseline model
- Flip sets are computed relative to shard baselines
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
EPOCHS = 2
BATCH_SIZE = 64
LR = 1e-3
SEED_BASE = 12345
N_SAMPLES = 200
N_SHARDS = 5  # 200 / 5 = 40 samples per shard


def get_mnist_indices(n_samples: int, seed: int = 42) -> List[int]:
    dataset = mnist_dataset()
    torch.manual_seed(seed)
    return torch.randperm(len(dataset))[:n_samples].tolist()


def _get_predictions(model: SimpleMLP, indices: List[int]) -> List[int]:
    dataset = mnist_dataset()
    model.eval()
    preds = []
    with torch.no_grad():
        for idx in indices:
            x, _ = dataset[idx]
            prob = torch.sigmoid(model(x.unsqueeze(0))).item()
            preds.append(int(prob >= 0.5))
    return preds


def train_model_on_indices(indices: List[int], seed: int) -> SimpleMLP:
    """Train a model with a specific seed for reproducibility."""
    dataset = mnist_dataset()
    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=False)
    
    set_seed(seed)
    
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


def create_shards(indices: List[int], n_shards: int) -> Dict[int, List[int]]:
    """Split indices into shards."""
    samples_per_shard = math.ceil(len(indices) / n_shards)
    shards = {}
    
    for i, idx in enumerate(indices):
        shard_id = i // samples_per_shard
        if shard_id not in shards:
            shards[shard_id] = []
        shards[shard_id].append(idx)
    
    return shards


def _worker_sisa_train_and_flip(args: Tuple) -> Tuple[str, List[int]]:
    """Worker function for SISA parallel processing."""
    forget_idx, shard_indices, shard_baseline_preds, shard_seed = args
    
    remaining = [idx for idx in shard_indices if idx != forget_idx]
    if not remaining:
        return str(forget_idx), []
    
    # Train model on remaining shard samples (NOT full dataset)
    model = train_model_on_indices(remaining, SEED_BASE + forget_idx)
    
    # Get predictions on shard samples only
    new_preds = _get_predictions(model, shard_indices)
    
    # Find flips relative to shard baseline
    flips = sorted([idx for idx, bp, np_ in zip(shard_indices, shard_baseline_preds, new_preds) 
                    if bp != np_])
    
    return str(forget_idx), flips


# ============================================================
# SISA SERIALIZED
# ============================================================

def build_sisa_serialized(indices: List[int], n_shards: int) -> Tuple[Dict[str, List[int]], float]:
    """Build SISA audit table using serialized approach."""
    print(f"\n[SISA SERIALIZED] {n_shards} shards...")
    start_time = time.time()
    
    shards = create_shards(indices, n_shards)
    print(f"    Created {len(shards)} shards")
    
    all_flip_sets: Dict[str, List[int]] = {}
    
    for shard_id, shard_indices in shards.items():
        print(f"    Processing shard {shard_id} ({len(shard_indices)} samples)...")
        
        # Train shard baseline
        shard_seed = 42 + shard_id
        shard_baseline = train_model_on_indices(shard_indices, shard_seed)
        shard_baseline_preds = _get_predictions(shard_baseline, shard_indices)
        
        # Build audit for each point in this shard (SERIALIZED)
        for forget_idx in shard_indices:
            remaining = [idx for idx in shard_indices if idx != forget_idx]
            if not remaining:
                all_flip_sets[str(forget_idx)] = []
                continue
            
            model = train_model_on_indices(remaining, SEED_BASE + forget_idx)
            new_preds = _get_predictions(model, shard_indices)
            
            flips = sorted([idx for idx, bp, np_ in zip(shard_indices, shard_baseline_preds, new_preds) 
                            if bp != np_])
            all_flip_sets[str(forget_idx)] = flips
    
    elapsed = time.time() - start_time
    print(f"    ✓ Complete: {elapsed:.2f}s")
    return all_flip_sets, elapsed


# ============================================================
# SISA PARALLEL
# ============================================================

def build_sisa_parallel(indices: List[int], n_shards: int, 
                        n_workers: int) -> Tuple[Dict[str, List[int]], float]:
    """Build SISA audit table using parallel approach."""
    print(f"\n[SISA PARALLEL] {n_shards} shards, {n_workers} workers...")
    start_time = time.time()
    
    shards = create_shards(indices, n_shards)
    print(f"    Created {len(shards)} shards")
    
    all_flip_sets: Dict[str, List[int]] = {}
    
    for shard_id, shard_indices in shards.items():
        print(f"    Processing shard {shard_id} ({len(shard_indices)} samples)...")
        
        # Train shard baseline (same as serialized)
        shard_seed = 42 + shard_id
        shard_baseline = train_model_on_indices(shard_indices, shard_seed)
        shard_baseline_preds = _get_predictions(shard_baseline, shard_indices)
        
        # Create tasks for parallel processing
        tasks = [
            (forget_idx, shard_indices, shard_baseline_preds, shard_seed)
            for forget_idx in shard_indices
        ]
        
        # Process shard in parallel
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = {executor.submit(_worker_sisa_train_and_flip, task): task[0] 
                      for task in tasks}
            
            for future in as_completed(futures):
                idx_str, flips = future.result()
                all_flip_sets[idx_str] = flips
    
    elapsed = time.time() - start_time
    print(f"    ✓ Complete: {elapsed:.2f}s")
    return all_flip_sets, elapsed


# ============================================================
# VERIFICATION
# ============================================================

def compare_flip_sets(serial_flips: Dict[str, List[int]], 
                      parallel_flips: Dict[str, List[int]]) -> Tuple[bool, Dict]:
    """Compare two flip set dictionaries."""
    
    results = {
        "total_keys_serial": len(serial_flips),
        "total_keys_parallel": len(parallel_flips),
        "matching_keys": 0,
        "matching_values": 0,
        "mismatches": [],
    }
    
    serial_keys = set(serial_flips.keys())
    parallel_keys = set(parallel_flips.keys())
    
    if serial_keys != parallel_keys:
        results["key_difference"] = {
            "only_in_serial": list(serial_keys - parallel_keys),
            "only_in_parallel": list(parallel_keys - serial_keys),
        }
        return False, results
    
    results["matching_keys"] = len(serial_keys)
    
    all_match = True
    for key in serial_keys:
        serial_val = serial_flips[key]
        parallel_val = parallel_flips[key]
        
        if serial_val == parallel_val:
            results["matching_values"] += 1
        else:
            all_match = False
            results["mismatches"].append({
                "key": key,
                "serial": serial_val,
                "parallel": parallel_val,
            })
    
    return all_match, results


def main():
    print("=" * 70)
    print("VERIFICATION: SISA Serialized vs SISA Parallel")
    print("=" * 70)
    
    n_workers = mp.cpu_count()
    
    print(f"\nConfiguration:")
    print(f"  Total samples: {N_SAMPLES}")
    print(f"  Shards: {N_SHARDS}")
    print(f"  Samples per shard: ~{N_SAMPLES // N_SHARDS}")
    print(f"  Workers: {n_workers}")
    print(f"  Epochs: {EPOCHS}")
    
    # Get indices
    indices = get_mnist_indices(N_SAMPLES)
    print(f"  Indices: {indices[:5]}... (first 5 of {len(indices)})")
    
    # Build SISA audit tables with both approaches
    serial_flips, serial_time = build_sisa_serialized(indices, N_SHARDS)
    parallel_flips, parallel_time = build_sisa_parallel(indices, N_SHARDS, n_workers)
    
    # Compare results
    print("\n" + "=" * 70)
    print("COMPARISON")
    print("=" * 70)
    
    all_match, comparison = compare_flip_sets(serial_flips, parallel_flips)
    
    print(f"\n  Keys in SISA serialized:  {comparison['total_keys_serial']}")
    print(f"  Keys in SISA parallel:    {comparison['total_keys_parallel']}")
    print(f"  Matching keys:            {comparison['matching_keys']}")
    print(f"  Matching values:          {comparison['matching_values']}")
    print(f"  Mismatches:               {len(comparison['mismatches'])}")
    
    if all_match:
        print("\n  ✅ VERIFICATION PASSED: SISA flip sets are IDENTICAL!")
    else:
        print("\n  ❌ VERIFICATION FAILED: Some SISA flip sets differ!")
        print("\n  First 5 mismatches:")
        for mismatch in comparison["mismatches"][:5]:
            print(f"    Key {mismatch['key']}:")
            print(f"      Serial:   {mismatch['serial']}")
            print(f"      Parallel: {mismatch['parallel']}")
    
    # Show sample flip sets
    print("\n" + "=" * 70)
    print("SAMPLE SISA FLIP SETS (first 5 entries)")
    print("=" * 70)
    
    sample_keys = list(serial_flips.keys())[:5]
    for key in sample_keys:
        serial_val = serial_flips[key]
        parallel_val = parallel_flips[key]
        match_str = "✓" if serial_val == parallel_val else "✗"
        print(f"\n  Key: {key}")
        print(f"    SISA Serial:   {serial_val}")
        print(f"    SISA Parallel: {parallel_val}")
        print(f"    Match: {match_str}")
    
    # Timing comparison
    print("\n" + "=" * 70)
    print("TIMING")
    print("=" * 70)
    
    speedup = serial_time / parallel_time if parallel_time > 0 else 0
    print(f"\n  SISA Serialized: {serial_time:.2f}s")
    print(f"  SISA Parallel:   {parallel_time:.2f}s")
    print(f"  Speedup:         {speedup:.2f}x")
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    print(f"""
  ┌────────────────────────────────────────────────────────────────┐
  │  SISA VERIFICATION RESULT                                      │
  ├────────────────────────────────────────────────────────────────┤
  │  Shards:                 {N_SHARDS:<35} │
  │  Samples per shard:      ~{N_SAMPLES // N_SHARDS:<34} │
  │  Total entries compared: {comparison['matching_keys']:<35} │
  │  Matching flip sets:     {comparison['matching_values']:<35} │
  │  Mismatches:             {len(comparison['mismatches']):<35} │
  │                                                                │
  │  Result: {'✅ PASSED - SISA results are IDENTICAL' if all_match else '❌ FAILED - SISA results differ':<43} │
  └────────────────────────────────────────────────────────────────┘
""")
    
    # Note about SISA vs non-SISA
    print(f"""
  NOTE: SISA flip sets are DIFFERENT from non-SISA flip sets!
  
  This is EXPECTED because:
  - SISA trains on ~{N_SAMPLES // N_SHARDS} samples per model (shard size)
  - Non-SISA trains on ~{N_SAMPLES - 1} samples per model (full dataset)
  - Different training data = different models = different flip sets
  
  The key is that SISA Serial and SISA Parallel produce IDENTICAL results.
""")
    
    # Save results
    save_json(ARTIFACT_DIR / "sisa_verification_results.json", {
        "n_samples": N_SAMPLES,
        "n_shards": N_SHARDS,
        "all_match": all_match,
        "comparison": comparison,
        "serial_time": serial_time,
        "parallel_time": parallel_time,
        "speedup": speedup,
    })
    
    print(f"  Results saved to: {ARTIFACT_DIR}/sisa_verification_results.json")
    
    return all_match


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)

