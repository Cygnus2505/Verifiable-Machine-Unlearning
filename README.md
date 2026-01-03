# Verifiable Machine Unlearning

A system that lets users **verify** their data was actually deleted from a machine learning model — not just promised to be deleted.

## The Problem

When you ask a company to delete your data from their ML model (GDPR's "right to be forgotten"), how do you know they actually did it? They could just say "done!" without retraining anything.

## Our Solution

We use **flip sets** — a fingerprint of honest unlearning.

When a sample is removed and the model is retrained, certain predictions change. We pre-compute these expected changes, so clients can verify if the server actually retrained.

```
Before deletion: Model predicts Sample A → Class 1
After deletion:  Model predicts Sample A → Class 0  ← This "flip" proves retraining happened
```

If the flip set matches what we expected, the server is honest. If not, they cheated.

---

## Quick Start

```bash
# Install
pip install -r requirements.txt

# Train a model
python train_server.py

# Build the audit table (pre-compute flip sets)
python build_audit_table.py

# Request deletion of a sample
python server_unlearn.py --forget-idx 56559

# Verify the server actually retrained
python client_verify.py

# Update state for next request
python client_update_state.py
```

---

## How It Works

1. **Train** a baseline model on user data
2. **Build audit table** — for each sample, record what predictions would change if it's removed
3. **User requests deletion** — server retrains without that sample
4. **Verify** — compare actual changes to expected changes
5. **Match = Honest** ✓ | **Mismatch = Caught cheating** ✗

---

## Scaling with SISA

For large datasets, building audit tables gets expensive. We use **SISA** (Sharded, Isolated, Sliced, Aggregated) to speed things up:

- **Sharding**: Split data into chunks, each with its own model
- **Benefit**: Each model trains on fewer samples → faster retraining
- **Result**: 3.3x speedup at 5000 samples, 50x+ at 100K samples

```bash
# Run SISA version
python sisa_scalable.py
```

---

## Benchmarks

| Dataset Size | Approach | Time |
|--------------|----------|------|
| 50 samples | Serialized | 3.5s |
| 5,000 samples | Serialized | 66 min |
| 5,000 samples | SISA + Parallel | **20 min** (3.3x faster) |

For detailed results, see [BENCHMARKING.md](BENCHMARKING.md).

---

## Files

| File | Purpose |
|------|---------|
| `train_server.py` | Train the baseline model |
| `build_audit_table.py` | Pre-compute flip sets |
| `server_unlearn.py` | Handle deletion requests |
| `client_verify.py` | Verify server honesty |
| `sisa_scalable.py` | Scalable SISA version |
| `benchmark_*.py` | Performance benchmarks |
| `verify_*.py` | Correctness tests |

---

## When to Use What

| Your Dataset | Use This |
|--------------|----------|
| < 500 samples | `build_audit_table.py` (serialized) |
| 500 - 5000 | `sisa_scalable.py` |
| 5000+ | `sisa_scalable.py` with more shards |

---

## Results We Verified

- ✅ Parallel and serialized produce **identical flip sets**
- ✅ SISA parallel matches SISA serialized
- ✅ All 200 test entries matched 100%

The parallelization is correct — you can trust the results.

---

## Requirements

- Python 3.8+
- PyTorch
- torchvision

```bash
pip install torch torchvision numpy
```

---

## References

- SISA Training: Bourtoule et al., "Machine Unlearning" (2021)
- GDPR Article 17: Right to Erasure
