"""
Verification: Compare Serialized vs Parallel Audit Table Results

This script verifies that both approaches produce IDENTICAL flip sets,
ensuring the parallelization is correct.

We use a smaller dataset (200 samples) for faster verification.
"""

import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Tuple
import multiprocessing as mp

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
N_SAMPLES = 200  # Small enough for quick verification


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
    
    # Set all seeds for reproducibility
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


def _worker_train_and_flip(args: Tuple) -> Tuple[str, List[int]]:
    """Worker function for parallel processing."""
    forget_idx, all_indices, baseline_preds = args
    
    remaining = [idx for idx in all_indices if idx != forget_idx]
    model = train_model_on_indices(remaining, SEED_BASE + forget_idx)
    new_preds = _get_predictions(model, all_indices)
    
    flips = sorted([idx for idx, bp, np_ in zip(all_indices, baseline_preds, new_preds) 
                    if bp != np_])
    
    return str(forget_idx), flips


# ============================================================
# SERIALIZED APPROACH
# ============================================================

def build_audit_serialized(indices: List[int]) -> Tuple[Dict[str, List[int]], float]:
    """Build audit table using serialized approach."""
    print("\n[SERIALIZED] Building audit table...")
    start_time = time.time()
    
    # Train baseline model
    set_seed(42)
    baseline = train_model_on_indices(indices, seed=42)
    baseline_preds = _get_predictions(baseline, indices)
    
    flip_sets: Dict[str, List[int]] = {}
    
    for i, forget_idx in enumerate(indices):
        remaining = [idx for idx in indices if idx != forget_idx]
        model = train_model_on_indices(remaining, SEED_BASE + forget_idx)
        new_preds = _get_predictions(model, indices)
        
        flips = sorted([idx for idx, bp, np_ in zip(indices, baseline_preds, new_preds) 
                        if bp != np_])
        flip_sets[str(forget_idx)] = flips
        
        if (i + 1) % 50 == 0:
            print(f"    Progress: {i + 1}/{len(indices)}")
    
    elapsed = time.time() - start_time
    print(f"    ✓ Complete: {elapsed:.2f}s")
    return flip_sets, elapsed


# ============================================================
# PARALLEL APPROACH (Non-SISA, same logic as serialized)
# ============================================================

def build_audit_parallel(indices: List[int], n_workers: int) -> Tuple[Dict[str, List[int]], float]:
    """Build audit table using parallel approach (same logic, just parallel)."""
    print(f"\n[PARALLEL] Building audit table with {n_workers} workers...")
    start_time = time.time()
    
    # Train baseline model (same as serialized)
    set_seed(42)
    baseline = train_model_on_indices(indices, seed=42)
    baseline_preds = _get_predictions(baseline, indices)
    
    # Create tasks
    tasks = [(forget_idx, indices, baseline_preds) for forget_idx in indices]
    
    flip_sets: Dict[str, List[int]] = {}
    
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(_worker_train_and_flip, task): task[0] 
                   for task in tasks}
        
        completed = 0
        for future in as_completed(futures):
            idx_str, flips = future.result()
            flip_sets[idx_str] = flips
            completed += 1
            if completed % 50 == 0:
                print(f"    Progress: {completed}/{len(indices)}")
    
    elapsed = time.time() - start_time
    print(f"    ✓ Complete: {elapsed:.2f}s")
    return flip_sets, elapsed


# ============================================================
# VERIFICATION
# ============================================================

def compare_flip_sets(serial_flips: Dict[str, List[int]], 
                      parallel_flips: Dict[str, List[int]]) -> Tuple[bool, Dict]:
    """Compare two flip set dictionaries and return detailed comparison."""
    
    results = {
        "total_keys_serial": len(serial_flips),
        "total_keys_parallel": len(parallel_flips),
        "matching_keys": 0,
        "matching_values": 0,
        "mismatches": [],
    }
    
    # Check keys
    serial_keys = set(serial_flips.keys())
    parallel_keys = set(parallel_flips.keys())
    
    if serial_keys != parallel_keys:
        results["key_difference"] = {
            "only_in_serial": list(serial_keys - parallel_keys),
            "only_in_parallel": list(parallel_keys - serial_keys),
        }
        return False, results
    
    results["matching_keys"] = len(serial_keys)
    
    # Check values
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
    print("VERIFICATION: Serialized vs Parallel Audit Table Results")
    print("=" * 70)
    
    n_workers = mp.cpu_count()
    
    print(f"\nConfiguration:")
    print(f"  Samples: {N_SAMPLES}")
    print(f"  Workers: {n_workers}")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Seed base: {SEED_BASE}")
    
    # Get indices
    indices = get_mnist_indices(N_SAMPLES)
    print(f"  Indices: {indices[:5]}... (first 5 of {len(indices)})")
    
    # Build audit tables with both approaches
    serial_flips, serial_time = build_audit_serialized(indices)
    parallel_flips, parallel_time = build_audit_parallel(indices, n_workers)
    
    # Compare results
    print("\n" + "=" * 70)
    print("COMPARISON")
    print("=" * 70)
    
    all_match, comparison = compare_flip_sets(serial_flips, parallel_flips)
    
    print(f"\n  Keys in serialized:  {comparison['total_keys_serial']}")
    print(f"  Keys in parallel:    {comparison['total_keys_parallel']}")
    print(f"  Matching keys:       {comparison['matching_keys']}")
    print(f"  Matching values:     {comparison['matching_values']}")
    print(f"  Mismatches:          {len(comparison['mismatches'])}")
    
    if all_match:
        print("\n  ✅ VERIFICATION PASSED: All flip sets are IDENTICAL!")
    else:
        print("\n  ❌ VERIFICATION FAILED: Some flip sets differ!")
        print("\n  First 5 mismatches:")
        for mismatch in comparison["mismatches"][:5]:
            print(f"    Key {mismatch['key']}:")
            print(f"      Serial:   {mismatch['serial']}")
            print(f"      Parallel: {mismatch['parallel']}")
    
    # Show some sample flip sets
    print("\n" + "=" * 70)
    print("SAMPLE FLIP SETS (first 5 entries)")
    print("=" * 70)
    
    sample_keys = list(serial_flips.keys())[:5]
    for key in sample_keys:
        serial_val = serial_flips[key]
        parallel_val = parallel_flips[key]
        match_str = "✓" if serial_val == parallel_val else "✗"
        print(f"\n  Key: {key}")
        print(f"    Serial:   {serial_val}")
        print(f"    Parallel: {parallel_val}")
        print(f"    Match: {match_str}")
    
    # Timing comparison
    print("\n" + "=" * 70)
    print("TIMING")
    print("=" * 70)
    
    speedup = serial_time / parallel_time if parallel_time > 0 else 0
    print(f"\n  Serialized: {serial_time:.2f}s")
    print(f"  Parallel:   {parallel_time:.2f}s")
    print(f"  Speedup:    {speedup:.2f}x")
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    print(f"""
  ┌────────────────────────────────────────────────────────────────┐
  │  VERIFICATION RESULT                                           │
  ├────────────────────────────────────────────────────────────────┤
  │  Total entries compared: {comparison['matching_keys']:<35} │
  │  Matching flip sets:     {comparison['matching_values']:<35} │
  │  Mismatches:             {len(comparison['mismatches']):<35} │
  │                                                                │
  │  Result: {'✅ PASSED - Results are IDENTICAL' if all_match else '❌ FAILED - Results differ':<43} │
  └────────────────────────────────────────────────────────────────┘
""")
    
    # Save results
    save_json(ARTIFACT_DIR / "verification_results.json", {
        "n_samples": N_SAMPLES,
        "all_match": all_match,
        "comparison": comparison,
        "serial_time": serial_time,
        "parallel_time": parallel_time,
        "speedup": speedup,
    })
    
    print(f"  Results saved to: {ARTIFACT_DIR}/verification_results.json")
    
    return all_match


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)

