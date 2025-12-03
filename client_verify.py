
import sys
from typing import Iterable, List

import torch

from model_utils import ARTIFACT_DIR, SimpleMLP, load_json, mnist_dataset


def _compute_predictions(model: SimpleMLP, indices: Iterable[int]) -> List[int]:
    dataset = mnist_dataset()
    preds = []
    model.eval()
    with torch.no_grad():
        for idx in indices:
            x, _ = dataset[idx]
            logits = model(x.unsqueeze(0))
            prob = torch.sigmoid(logits).item()
            preds.append(int(prob >= 0.5))
    return preds


def main() -> None:
    audit_path = ARTIFACT_DIR / "audit_table.json"
    request_path = ARTIFACT_DIR / "current_forget.json"
    unlearned_model_path = ARTIFACT_DIR / "unlearned_model.pth"
    baseline_model_path = ARTIFACT_DIR / "baseline_model.pth"
    indices_path = ARTIFACT_DIR / "train_indices.json"

    if not audit_path.exists():
        raise SystemExit("Missing audit table. Run build_audit_table.py first.")
    if not request_path.exists():
        raise SystemExit("Missing delete request. Run server_unlearn.py first.")
    if not unlearned_model_path.exists():
        raise SystemExit("Missing unlearned model. Run server_unlearn.py first.")

    table = load_json(audit_path)
    request = load_json(request_path)
    indices = load_json(indices_path)

    forget_idx = str(request["forget_idx"])

    flip_sets = table["flip_sets"]
    if forget_idx not in flip_sets:
        raise SystemExit(f"No audit entry for index {forget_idx}")

    baseline_model = SimpleMLP()
    baseline_model.load_state_dict(torch.load(baseline_model_path, map_location="cpu"))

    unlearned_model = SimpleMLP()
    unlearned_model.load_state_dict(torch.load(unlearned_model_path, map_location="cpu"))

    baseline_preds = _compute_predictions(baseline_model, indices)
    unlearned_preds = _compute_predictions(unlearned_model, indices)

    client_flips = sorted([idx for idx, base, new in zip(indices, baseline_preds, unlearned_preds) if base != new])
    expected_flips = sorted(flip_sets[forget_idx])

    print(f"\nFlip set comparison for forget_idx={forget_idx}:")
    print(f"  Expected (from audit table): {expected_flips}")
    print(f"  Client computed (from model): {client_flips}")
    print(f"  Expected count: {len(expected_flips)}, Client count: {len(client_flips)}\n")

    if client_flips == expected_flips:
        print(f"Verification succeeded: flip sets match ({len(client_flips)} entries).")
    else:
        print("Verification FAILED: flip sets do not match.")
        sys.exit(1)


if __name__ == "__main__":
    main()
