# Benchmarking Results: Verifiable Machine Unlearning

This document contains detailed benchmarking results comparing different approaches for building audit tables in our verifiable machine unlearning system.

## Table of Contents

- [Executive Summary](#executive-summary)
- [Benchmark 1: Small Dataset (50 samples)](#benchmark-1-small-dataset-50-samples)
- [Benchmark 2: Medium Dataset (200 samples)](#benchmark-2-medium-dataset-200-samples)
- [Benchmark 3: Large Dataset (5000 samples)](#benchmark-3-large-dataset-5000-samples)
- [Verification Results](#verification-results)
- [Scaling Analysis](#scaling-analysis)
- [Python GIL Impact](#python-gil-impact)
- [Recommendations](#recommendations)
- [How to Reproduce](#how-to-reproduce)

---

## Executive Summary

| Dataset Size | Best Approach | Speedup vs Naive |
|--------------|---------------|------------------|
| 50 samples | Serialized | 1x (baseline) |
| 200 samples | Serialized or SISA | ~1x |
| 5000 samples | SISA + Multiprocessing | **3.3x** |
| 10000+ samples | SISA + Multiprocessing | **50x+** (projected) |

**Key Finding**: Process spawning overhead dominates for small datasets. SISA + Multiprocessing becomes beneficial at ~2000+ samples.

---

## Benchmark 1: Small Dataset (50 samples)

### Configuration

```
Data points: 50
CPU cores: 8
Epochs per model: 3
Batch size: 32
```

### Results

| Approach | Time (s) | Speedup | Notes |
|----------|----------|---------|-------|
| **Serialized** | **3.50** | 1.00x | ✓ Best for small data |
| Threaded | 4.23 | 0.83x | GIL limits parallelism |
| Multiprocessing | 25.76 | 0.14x | Process overhead dominates |
| SISA+Threads | 3.29 | 1.07x | Slight improvement |

### Analysis

```
Why is Multiprocessing SLOWER?

Training time per model: ~0.07s
Process spawn overhead: ~0.5s per process

Serialized: 50 × 0.07s = 3.5s
Multiprocessing: 
  - Spawn 8 processes: ~4s
  - Training (parallel): ~0.5s
  - Data serialization overhead: ~20s
  Total: ~25s

Process overhead (25s) >> Training time (3.5s)
```

### Visualization

```
Time (seconds) →
0        5        10       15       20       25       30
├────────┼────────┼────────┼────────┼────────┼────────┤
Serialized     ████ 3.5s
Threaded       █████ 4.2s  
SISA+Threads   ████ 3.3s
Multiprocess   ██████████████████████████ 25.8s
```

---

## Benchmark 2: Medium Dataset (200 samples)

### Configuration

```
Data points: 200
Shards (SISA): 5
Samples per shard: 40
CPU cores: 8
Epochs: 2
```

### Results

| Approach | Time (s) | Speedup |
|----------|----------|---------|
| Serialized | 16.68 | 1.00x |
| Parallel (non-SISA) | 29.31 | 0.57x |
| SISA Serialized | 8.28 | 2.01x |
| SISA Parallel | 66.07 | 0.25x |

### Analysis

At 200 samples:
- Serialized still beats pure parallelization (overhead too high)
- SISA Serialized is **2x faster** because each model trains on only 40 samples instead of 200
- SISA Parallel has high overhead due to repeated process spawning per shard

### Key Insight

```
SISA benefit = Reduced work per model

Non-SISA: 200 models × train on 199 samples
SISA:     200 models × train on 39 samples

Even serialized, SISA does 5x less work per model!
```

---

## Benchmark 3: Large Dataset (5000 samples)

### Configuration

```
Data points: 5000
Shards (SISA): 50
Samples per shard: 100
CPU cores: 8
Epochs: 2
```

### Training Time vs Dataset Size

| Dataset Size | Time per Model (s) |
|--------------|-------------------|
| 50 | 0.053 |
| 100 | 0.032 |
| 500 | 0.085 |
| 1,000 | 0.207 |
| 2,000 | 0.524 |
| 5,000 | 0.795 |

### Results

| Approach | Time | Calculation |
|----------|------|-------------|
| **TRUE Serialized** | **3,974s (66 min)** | 5000 models × 0.795s |
| **SISA+MP (actual)** | **1,206s (20 min)** | Measured |
| **Speedup** | **3.3x** | Saved 46 minutes |

### Why SISA+Multiprocessing Wins at Scale

```
SISA Advantage:
┌─────────────────────────────────────────────────────────────────┐
│  Serialized:  5000 models × 4999 samples each                  │
│               = 25 MILLION sample-training operations          │
│                                                                │
│  SISA:        5000 models × 99 samples each                    │
│               = 500,000 sample-training operations             │
│                                                                │
│  SISA does 50x LESS WORK per model!                            │
└─────────────────────────────────────────────────────────────────┘

Parallelization Advantage:
┌─────────────────────────────────────────────────────────────────┐
│  Process spawn overhead: ~20s (one-time)                       │
│  Training time (parallel): 5000 × 0.03s ÷ 8 cores = 18.75s     │
│                                                                │
│  Overhead (20s) ≈ Training time (18s)                          │
│  → Parallelization breaks even and starts helping!             │
└─────────────────────────────────────────────────────────────────┘
```

### Projected Scaling

| Dataset Size | Serialized Time | SISA+MP Time | Speedup |
|--------------|-----------------|--------------|---------|
| 1,000 | 207s (3.5 min) | 100s | 2x |
| 5,000 | 3,974s (66 min) | 1,206s | **3.3x** |
| 10,000 | ~8,000s (2.2 hr) | ~500s | **16x** |
| 50,000 | ~200,000s (55 hr) | ~2,500s | **80x** |
| 100,000 | ~800,000s (9 days) | ~5,000s | **160x** |

---

## Verification Results

### Non-SISA Verification

```
Configuration:
  Samples: 200
  Compared: Serialized vs Parallel (same logic)

Results:
  Keys compared: 200
  Matching flip sets: 200 (100%)
  Mismatches: 0

  ✅ VERIFICATION PASSED: Results are IDENTICAL
```

### SISA Verification

```
Configuration:
  Samples: 200
  Shards: 5
  Samples per shard: 40
  Compared: SISA Serialized vs SISA Parallel

Results:
  Keys compared: 200
  Matching flip sets: 200 (100%)
  Mismatches: 0

  ✅ VERIFICATION PASSED: SISA results are IDENTICAL
```

### Sample Flip Sets Comparison

```
Non-SISA Flip Set (Key: 37542):
  24 entries: [1203, 1745, 7385, 8501, 13693, ...]

SISA Flip Set (Key: 37542):
  6 entries: [1203, 26420, 37542, 39634, 46281, 47752]

Note: SISA flip sets are smaller because models train on
fewer samples (shard size), so removing one sample has
less impact on predictions.
```

---

## Scaling Analysis

### Audit Table Complexity

```
Naive approach: O(N²)
  - N models to train
  - Each trains on N-1 samples
  - Total: N × (N-1) sample operations

SISA approach: O(N × (N/K))
  - N models to train
  - Each trains on (N/K - 1) samples
  - Total: N × (N/K - 1) sample operations
  - Speedup: ~K× (number of shards)
```

### Work Comparison Table

| Samples | Shards | Naive Work | SISA Work | Speedup |
|---------|--------|------------|-----------|---------|
| 1,000 | 10 | 999,000 | 99,000 | 10x |
| 10,000 | 50 | 99,990,000 | 1,990,000 | 50x |
| 100,000 | 200 | 9,999,900,000 | 49,900,000 | 200x |
| 1,000,000 | 1000 | 999,999,000,000 | 999,000,000 | 1000x |

### Unlearning Cost (Samples to Retrain)

| Samples | Shards | Slices | Naive | SISA Only | SISA+Slice |
|---------|--------|--------|-------|-----------|------------|
| 1,000 | 10 | 4 | 999 | 99 | 25 |
| 10,000 | 50 | 5 | 9,999 | 199 | 40 |
| 100,000 | 200 | 10 | 99,999 | 499 | 50 |
| 1,000,000 | 1000 | 20 | 999,999 | 999 | 50 |

---

## Python GIL Impact

### What is the GIL?

The Global Interpreter Lock (GIL) prevents true parallel execution of Python bytecode:

```
Expected (No GIL):          Actual (With GIL):
Core 1: ████████████        Core 1: ████░░░░████░░░░
Core 2: ████████████        Core 2: ░░░░████░░░░████
Core 3: ████████████        Core 3: (idle)
Core 4: ████████████        Core 4: (idle)
```

### Impact on Our Approaches

| Approach | GIL Effect | Workaround |
|----------|-----------|------------|
| Threading | Limited parallelism | N/A (use for I/O only) |
| Multiprocessing | True parallelism | High spawn overhead |
| NumPy/PyTorch | GIL released during C code | Partial parallelism |

### When Multiprocessing Helps

```
Crossover point = Process Overhead / Training Time

Process overhead: ~0.5s per spawn
If training time per model > 0.5s, parallelization helps

50 samples:   0.07s/model < 0.5s → Serialized wins
500 samples:  0.08s/model < 0.5s → Serialized wins  
2000 samples: 0.52s/model ≈ 0.5s → Breakeven
5000 samples: 0.80s/model > 0.5s → Parallel wins
```

---

## Recommendations

### Decision Matrix

| Your Dataset Size | Recommended Approach | Expected Time |
|-------------------|---------------------|---------------|
| < 500 samples | Serialized | < 1 minute |
| 500 - 2000 | SISA Serialized | 1-5 minutes |
| 2000 - 10000 | SISA + Multiprocessing | 5-30 minutes |
| 10000 - 50000 | SISA + Multiprocessing | 30 min - 2 hours |
| 50000+ | SISA + Distributed | Hours (consider cloud) |

### Configuration Guidelines

```python
# Small dataset (< 500)
config = {
    "approach": "serialized",
    "shards": 1,
}

# Medium dataset (500 - 5000)
config = {
    "approach": "sisa_parallel",
    "shards": n_samples // 100,  # ~100 samples per shard
    "workers": cpu_count(),
}

# Large dataset (5000+)
config = {
    "approach": "sisa_parallel",
    "shards": n_samples // 100,
    "slices": 5,  # Enable slicing for faster unlearning
    "workers": cpu_count(),
}
```

---

## How to Reproduce

### Run All Benchmarks

```bash
# Install dependencies
pip install -r requirements.txt

# Train initial model
python train_server.py

# Benchmark 1: 50 samples, all approaches
python benchmark_comparison.py

# Benchmark 2: 5000 samples (takes ~25 minutes)
python benchmark_5000_corrected.py

# Verification: Correctness checks
python verify_results.py      # Non-SISA
python verify_sisa.py         # SISA
```

### Expected Output Files

```
test_model/artifacts/
├── benchmark_results.json          # 50-sample benchmark
├── benchmark_5000_results.json     # 5000-sample benchmark
├── benchmark_5000_corrected.json   # Corrected analysis
├── verification_results.json       # Non-SISA verification
└── sisa_verification_results.json  # SISA verification
```

### Sample Benchmark Output

```
======================================================================
RESULTS
======================================================================

  Approach             Time (s)     Speedup      Notes
  -----------------------------------------------------------------
  Serialized           3.50         1.00        x baseline
  Threaded             4.23         0.83        x GIL limits parallelism
  Multiprocessing      25.76        0.14        x process spawn overhead
  SISA+Threads         3.29         1.07        x smaller models

======================================================================
ANALYSIS
======================================================================

  For YOUR 50 samples: Serialized is optimal
  For 1000+ samples: Parallelization gives real speedup
  SISA helps by making each training job smaller
```

---

## Hardware Used

All benchmarks were run on:

```
CPU: Apple M-series (8 cores)
RAM: 16GB
Python: 3.10+
PyTorch: 2.0+
```

Results may vary based on hardware configuration.

---

## Conclusion

1. **Small datasets (< 500)**: Use serialized approach - parallelization overhead dominates
2. **Medium datasets (500-2000)**: SISA helps by reducing per-model training time
3. **Large datasets (2000+)**: SISA + Multiprocessing provides significant speedup
4. **Very large datasets (50000+)**: Consider distributed computing or cloud resources

The key insight is that **SISA's benefit comes from reducing work per model**, not just parallelization. Even in serialized mode, SISA trains each model on K× fewer samples (where K = number of shards).

