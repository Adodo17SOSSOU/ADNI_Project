# freeze_operating_point.py
# Writes your chosen weights and the current calibrator's quantile into model/scales.json for reproducibility.

import os, json, pickle

EXPERIMENTS_ROOT = "experiments"

def _find_latest_run(root: str) -> str:
    subs = [os.path.join(root, d) for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    subs.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return subs[0]

def main():
    run_dir = _find_latest_run(EXPERIMENTS_ROOT)
    model_dir = os.path.join(run_dir, "model")
    scales_p = os.path.join(model_dir, "scales.json")
    calib_p  = os.path.join(model_dir, "calibrator.pkl")

    with open(scales_p, "r") as f:
        scales = json.load(f)

    # Try to read quantile from calibrator (works for our CalibratorAgeQuantile)
    q = None
    if os.path.exists(calib_p):
        with open(calib_p, "rb") as f:
            d = pickle.load(f)
        q = d.get("quantile", None) if isinstance(d, dict) else None

    # <<< Set your chosen weights here >>>
    chosen_W_TRAJ = 0.6
    chosen_W_RES  = 0.4

    scales["chosen_operating_point"] = {
        "W_TRAJ": chosen_W_TRAJ,
        "W_RES": chosen_W_RES,
        "calibration_quantile": q,
    }

    with open(scales_p, "w") as f:
        json.dump(scales, f, indent=2)
    print(f"[STAMP] Updated {scales_p} with chosen operating point:", scales["chosen_operating_point"])

if __name__ == "__main__":
    main()
