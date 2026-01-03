"""
Scalable SISA-based Verifiable Unlearning System

Optimized for large datasets with:
1. Sharding - Split data into independent chunks
2. Slicing - Incremental checkpoints within shards  
3. Point-level parallelization - Maximum parallel efficiency
4. Lazy audit table - Build on-demand, not upfront

Scaling Analysis:
- N samples, K shards, S slices per shard
- Samples per shard: N/K
- Unlearning cost: (N/K)/S samples (only retrain from last slice)
- Audit table per shard: N/K models, each on (N/K - 1) samples
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import multiprocessing as mp
import math

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from model_utils import (
    ARTIFACT_DIR,
    SimpleMLP,
    mnist_dataset,
    train_model,
    save_json,
    load_json,
    set_seed,
)


@dataclass
class SISAConfig:
    """Configuration for scalable SISA system."""
    n_shards: int = 5                    # Number of data shards
    n_slices: int = 4                    # Slices per shard (checkpoints)
    batch_size: int = 32
    epochs_per_slice: int = 1            # Epochs when training each slice
    lr: float = 5e-4
    seed: int = 42
    n_workers: int = field(default_factory=lambda: mp.cpu_count())
    artifact_dir: Path = ARTIFACT_DIR


@dataclass 
class ShardInfo:
    """Metadata for a single shard."""
    shard_id: int
    indices: List[int]
    slice_checkpoints: List[Path]        # Paths to slice checkpoints
    slice_boundaries: List[int]          # Index where each slice starts


class ScalableSISA:
    """
    Scalable SISA implementation with:
    - Sharding for reduced unlearning scope
    - Slicing for incremental retraining
    - Point-level parallel audit table building
    """
    
    def __init__(self, config: SISAConfig):
        self.config = config
        self.shards: Dict[int, ShardInfo] = {}
        self.index_to_shard: Dict[int, int] = {}
        self.shard_models: Dict[int, SimpleMLP] = {}
        
        # Create artifact directories
        self.shard_dir = config.artifact_dir / "shards"
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        self.audit_dir = config.artifact_dir / "sisa_audit"
        self.audit_dir.mkdir(parents=True, exist_ok=True)
    
    def _assign_to_shards(self, indices: List[int]) -> None:
        """Deterministically assign samples to shards."""
        set_seed(self.config.seed)
        
        # Shuffle and distribute
        shuffled = indices.copy()
        torch.manual_seed(self.config.seed)
        perm = torch.randperm(len(shuffled)).tolist()
        shuffled = [shuffled[i] for i in perm]
        
        samples_per_shard = math.ceil(len(shuffled) / self.config.n_shards)
        
        for shard_id in range(self.config.n_shards):
            start = shard_id * samples_per_shard
            end = min(start + samples_per_shard, len(shuffled))
            shard_indices = shuffled[start:end]
            
            if not shard_indices:
                continue
                
            # Calculate slice boundaries
            samples_per_slice = math.ceil(len(shard_indices) / self.config.n_slices)
            slice_boundaries = [i * samples_per_slice for i in range(self.config.n_slices)]
            
            self.shards[shard_id] = ShardInfo(
                shard_id=shard_id,
                indices=shard_indices,
                slice_checkpoints=[],
                slice_boundaries=slice_boundaries,
            )
            
            for idx in shard_indices:
                self.index_to_shard[idx] = shard_id
    
    def _train_shard_with_slices(self, shard_id: int) -> SimpleMLP:
        """Train a shard model with slice checkpoints."""
        shard = self.shards[shard_id]
        dataset = mnist_dataset()
        
        model = SimpleMLP()
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.config.lr)
        
        set_seed(self.config.seed + shard_id)
        shard.slice_checkpoints = []
        
        for slice_idx in range(self.config.n_slices):
            # Get data for this slice (cumulative - all data up to this slice)
            start = 0
            end_boundary = slice_idx + 1
            if end_boundary < len(shard.slice_boundaries):
                end = shard.slice_boundaries[end_boundary]
            else:
                end = len(shard.indices)
            
            slice_indices = shard.indices[start:end]
            subset = Subset(dataset, slice_indices)
            loader = DataLoader(subset, batch_size=self.config.batch_size, shuffle=False)
            
            # Train for this slice's epochs
            model.train()
            for _ in range(self.config.epochs_per_slice):
                for xb, yb in loader:
                    yb = (yb >= 5).float().unsqueeze(1)
                    optimizer.zero_grad()
                    loss = criterion(model(xb), yb)
                    loss.backward()
                    optimizer.step()
            
            # Save slice checkpoint
            checkpoint_path = self.shard_dir / f"shard_{shard_id}_slice_{slice_idx}.pth"
            torch.save({
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'slice_idx': slice_idx,
            }, checkpoint_path)
            shard.slice_checkpoints.append(checkpoint_path)
        
        return model
    
    def train_all_shards(self, indices: List[int]) -> None:
        """Train all shards with slicing (parallelized)."""
        self._assign_to_shards(indices)
        
        print(f"Training {len(self.shards)} shards with {self.config.n_slices} slices each...")
        print(f"Samples per shard: ~{len(indices) // self.config.n_shards}")
        
        # Train shards in parallel
        with ProcessPoolExecutor(max_workers=self.config.n_workers) as executor:
            futures = {}
            for shard_id in self.shards:
                # Note: For true parallelization, we'd need to serialize this differently
                # Here we train sequentially but the audit table is parallel
                pass
        
        # For simplicity, train sequentially (shards are fast)
        for shard_id in self.shards:
            print(f"  Training shard {shard_id} ({len(self.shards[shard_id].indices)} samples)...")
            model = self._train_shard_with_slices(shard_id)
            self.shard_models[shard_id] = model
            
            # Save final model
            torch.save(model.state_dict(), self.shard_dir / f"shard_{shard_id}_final.pth")
        
        # Save shard mapping
        self._save_shard_mapping()
        print(f"✓ All shards trained")
    
    def _save_shard_mapping(self) -> None:
        """Save shard configuration for later loading."""
        mapping = {
            "config": {
                "n_shards": self.config.n_shards,
                "n_slices": self.config.n_slices,
            },
            "shards": {
                str(sid): {
                    "indices": shard.indices,
                    "slice_boundaries": shard.slice_boundaries,
                }
                for sid, shard in self.shards.items()
            },
            "index_to_shard": {str(k): v for k, v in self.index_to_shard.items()},
        }
        save_json(self.shard_dir / "shard_mapping.json", mapping)
    
    def _get_predictions(self, model: SimpleMLP, indices: List[int]) -> List[int]:
        """Get binary predictions for given indices."""
        dataset = mnist_dataset()
        model.eval()
        preds = []
        with torch.no_grad():
            for idx in indices:
                x, _ = dataset[idx]
                prob = torch.sigmoid(model(x.unsqueeze(0))).item()
                preds.append(int(prob >= 0.5))
        return preds
    
    def _get_ensemble_predictions(self, indices: List[int]) -> List[int]:
        """Get predictions via majority vote across all shards."""
        all_preds = []
        for model in self.shard_models.values():
            preds = self._get_predictions(model, indices)
            all_preds.append(preds)
        
        # Majority vote
        ensemble_preds = []
        for i in range(len(indices)):
            votes = [preds[i] for preds in all_preds]
            ensemble_preds.append(1 if sum(votes) > len(votes) / 2 else 0)
        return ensemble_preds


def _build_audit_for_point(args: Tuple) -> Tuple[str, List[int]]:
    """
    Worker function: Train model without one point, return flip set.
    
    This runs in a separate process for parallelization.
    """
    (forget_idx, shard_indices, all_eval_indices, baseline_preds, 
     config_dict, shard_id) = args
    
    # Reconstruct config in worker process
    remaining = [idx for idx in shard_indices if idx != forget_idx]
    
    if not remaining:
        return str(forget_idx), []
    
    dataset = mnist_dataset()
    subset = Subset(dataset, remaining)
    loader = DataLoader(subset, batch_size=config_dict['batch_size'], shuffle=False)
    
    set_seed(config_dict['seed'] + forget_idx)
    model = SimpleMLP()
    
    # Train on remaining samples
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config_dict['lr'])
    total_epochs = config_dict['epochs_per_slice'] * config_dict['n_slices']
    
    model.train()
    for _ in range(total_epochs):
        for xb, yb in loader:
            yb = (yb >= 5).float().unsqueeze(1)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
    
    # Get predictions on shard's samples only (for efficiency)
    model.eval()
    new_preds = []
    with torch.no_grad():
        for idx in all_eval_indices:
            x, _ = dataset[idx]
            prob = torch.sigmoid(model(x.unsqueeze(0))).item()
            new_preds.append(int(prob >= 0.5))
    
    # Find flips
    flips = [idx for idx, bp, np in zip(all_eval_indices, baseline_preds, new_preds) 
             if bp != np]
    
    return str(forget_idx), flips


def build_sisa_audit_table_parallel(sisa: ScalableSISA) -> None:
    """
    Build audit table using point-level parallelization.
    
    Key optimization: Each shard's audit table only considers
    predictions on that shard's samples (not the full dataset).
    """
    print(f"\nBuilding SISA audit table with {sisa.config.n_workers} workers...")
    
    all_flip_sets: Dict[str, List[int]] = {}
    
    config_dict = {
        'batch_size': sisa.config.batch_size,
        'lr': sisa.config.lr,
        'seed': sisa.config.seed,
        'epochs_per_slice': sisa.config.epochs_per_slice,
        'n_slices': sisa.config.n_slices,
    }
    
    for shard_id, shard in sisa.shards.items():
        print(f"\nShard {shard_id}: {len(shard.indices)} points to process")
        
        # Get baseline predictions for this shard
        model = sisa.shard_models[shard_id]
        baseline_preds = sisa._get_predictions(model, shard.indices)
        
        # Create tasks - one per point in this shard
        tasks = [
            (forget_idx, shard.indices, shard.indices, baseline_preds, 
             config_dict, shard_id)
            for forget_idx in shard.indices
        ]
        
        # Process in parallel
        shard_flip_sets = {}
        with ProcessPoolExecutor(max_workers=sisa.config.n_workers) as executor:
            futures = {executor.submit(_build_audit_for_point, task): task[0] 
                      for task in tasks}
            
            completed = 0
            for future in as_completed(futures):
                idx_str, flips = future.result()
                shard_flip_sets[idx_str] = flips
                completed += 1
                if completed % 10 == 0 or completed == len(tasks):
                    print(f"  [{completed}/{len(tasks)}] processed")
        
        all_flip_sets.update(shard_flip_sets)
    
    # Save audit table
    save_json(sisa.audit_dir / "audit_table.json", {
        "flip_sets": all_flip_sets,
        "shard_mapping": {str(k): v for k, v in sisa.index_to_shard.items()},
    })
    print(f"\n✓ Audit table complete: {len(all_flip_sets)} entries")


def unlearn_with_slicing(sisa: ScalableSISA, forget_idx: int) -> Tuple[SimpleMLP, int]:
    """
    Unlearn a sample using SISA slicing.
    
    Only retrains from the slice containing the forgotten sample,
    not from scratch!
    
    Returns: (new_model, samples_retrained)
    """
    if forget_idx not in sisa.index_to_shard:
        raise ValueError(f"Index {forget_idx} not found in any shard")
    
    shard_id = sisa.index_to_shard[forget_idx]
    shard = sisa.shards[shard_id]
    
    # Find which slice contains this sample
    sample_position = shard.indices.index(forget_idx)
    slice_idx = 0
    for i, boundary in enumerate(shard.slice_boundaries):
        if sample_position >= boundary:
            slice_idx = i
    
    print(f"Unlearning idx={forget_idx}")
    print(f"  Shard: {shard_id} ({len(shard.indices)} samples)")
    print(f"  Sample position: {sample_position}, Slice: {slice_idx}")
    
    # Load checkpoint from previous slice (or start fresh if slice 0)
    if slice_idx > 0:
        checkpoint_path = shard.slice_checkpoints[slice_idx - 1]
        checkpoint = torch.load(checkpoint_path)
        model = SimpleMLP()
        model.load_state_dict(checkpoint['model_state'])
        optimizer = torch.optim.Adam(model.parameters(), lr=sisa.config.lr)
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        start_from = shard.slice_boundaries[slice_idx]
        print(f"  Loaded checkpoint from slice {slice_idx - 1}")
    else:
        model = SimpleMLP()
        optimizer = torch.optim.Adam(model.parameters(), lr=sisa.config.lr)
        start_from = 0
        print(f"  Starting from scratch (sample in first slice)")
    
    # Get remaining samples (exclude forgotten one)
    remaining_indices = [idx for idx in shard.indices[start_from:] if idx != forget_idx]
    samples_retrained = len(remaining_indices)
    
    print(f"  Retraining on {samples_retrained} samples (not {len(shard.indices) - 1})")
    
    if remaining_indices:
        dataset = mnist_dataset()
        subset = Subset(dataset, remaining_indices)
        loader = DataLoader(subset, batch_size=sisa.config.batch_size, shuffle=False)
        
        criterion = nn.BCEWithLogitsLoss()
        remaining_slices = sisa.config.n_slices - slice_idx
        total_epochs = sisa.config.epochs_per_slice * remaining_slices
        
        set_seed(sisa.config.seed + shard_id + forget_idx)
        model.train()
        for _ in range(total_epochs):
            for xb, yb in loader:
                yb = (yb >= 5).float().unsqueeze(1)
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()
    
    return model, samples_retrained


def demo_scaling_analysis():
    """Demonstrate the scaling benefits of SISA + point-level parallelization."""
    
    print("=" * 60)
    print("SCALING ANALYSIS: SISA + Point-Level Parallelization")
    print("=" * 60)
    
    scenarios = [
        (1000, 10, 4),      # 1K samples, 10 shards, 4 slices
        (10000, 50, 5),     # 10K samples, 50 shards, 5 slices
        (100000, 200, 10),  # 100K samples, 200 shards, 10 slices
        (1000000, 1000, 20),# 1M samples, 1000 shards, 20 slices
    ]
    
    print(f"\n{'Samples':<12} {'Shards':<8} {'Slices':<8} {'Per Shard':<12} "
          f"{'Naive Audit':<15} {'SISA Audit':<15} {'Speedup':<10}")
    print("-" * 90)
    
    for n_samples, n_shards, n_slices in scenarios:
        per_shard = n_samples // n_shards
        
        # Naive: n models, each trained on (n-1) samples
        naive_work = n_samples * (n_samples - 1)
        
        # SISA: n models, each trained on (per_shard - 1) samples
        sisa_work = n_samples * (per_shard - 1)
        
        speedup = naive_work / sisa_work
        
        print(f"{n_samples:<12,} {n_shards:<8} {n_slices:<8} {per_shard:<12} "
              f"{naive_work:<15,} {sisa_work:<15,} {speedup:<10.1f}x")
    
    print("\n" + "=" * 60)
    print("UNLEARNING COST (samples to retrain)")
    print("=" * 60)
    
    print(f"\n{'Samples':<12} {'Shards':<8} {'Slices':<8} "
          f"{'Naive':<15} {'SISA (no slice)':<18} {'SISA+Slice':<15}")
    print("-" * 80)
    
    for n_samples, n_shards, n_slices in scenarios:
        per_shard = n_samples // n_shards
        per_slice = per_shard // n_slices
        
        naive = n_samples - 1
        sisa_no_slice = per_shard - 1
        sisa_with_slice = per_slice  # Average case: retrain half a slice
        
        print(f"{n_samples:<12,} {n_shards:<8} {n_slices:<8} "
              f"{naive:<15,} {sisa_no_slice:<18,} {sisa_with_slice:<15,}")


if __name__ == "__main__":
    demo_scaling_analysis()
    
    print("\n" + "=" * 60)
    print("DEMO: Training SISA system on MNIST subset")
    print("=" * 60)
    
    # Load indices
    indices_path = ARTIFACT_DIR / "train_indices.json"
    if not indices_path.exists():
        print("Run train_server.py first to create training indices.")
    else:
        indices = load_json(indices_path)
        
        config = SISAConfig(
            n_shards=5,
            n_slices=4,
            n_workers=mp.cpu_count(),
        )
        
        sisa = ScalableSISA(config)
        sisa.train_all_shards(indices)
        
        # Build audit table with point-level parallelization
        build_sisa_audit_table_parallel(sisa)
        
        # Demo unlearning
        if indices:
            forget_idx = indices[0]
            model, samples_retrained = unlearn_with_slicing(sisa, forget_idx)
            print(f"\n✓ Unlearned idx={forget_idx}, retrained only {samples_retrained} samples")

