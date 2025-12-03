"""Update client state after unlearning a requested sample."""

import shutil

from model_utils import ARTIFACT_DIR, load_json, save_json
from build_audit_table import build_audit_table_for_indices


def main() -> None:
    request_path = ARTIFACT_DIR / "current_forget.json"
    model_path = ARTIFACT_DIR / "unlearned_model.pth"
    baseline_path = ARTIFACT_DIR / "baseline_model.pth"
    indices_path = ARTIFACT_DIR / "train_indices.json"

    if not request_path.exists():
        raise SystemExit("No pending delete request found (current_forget.json missing).")
    if not model_path.exists():
        raise SystemExit("Run server_unlearn.py before updating the state.")

    request = load_json(request_path)
    forget_idx = request["forget_idx"]

    indices = load_json(indices_path)
    if forget_idx not in indices:
        raise SystemExit(f"Forget index {forget_idx} not part of the current training subset.")

    new_indices = [idx for idx in indices if idx != forget_idx]
    if not new_indices:
        raise SystemExit("No samples left after this deletion; nothing to rebuild.")

    shutil.copy(model_path, baseline_path)
    save_json(indices_path, new_indices)
    print(f"Updated baseline model and removed idx={forget_idx} from the active index list.")

    build_audit_table_for_indices(new_indices)
    request_path.unlink(missing_ok=True)
    print("Client state refreshed; ready for the next delete request.")


if __name__ == "__main__":
    main()
