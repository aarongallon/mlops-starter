from __future__ import annotations

from sklearn.datasets import load_breast_cancer


def run_basic_shift_check(threshold: float = 0.15) -> None:
    data = load_breast_cancer(as_frame=True).data
    baseline = data.iloc[:300]
    recent = data.iloc[300:]

    alerts = []
    for col in data.columns:
        base_mean = baseline[col].mean()
        recent_mean = recent[col].mean()
        if base_mean == 0:
            continue
        shift = abs((recent_mean - base_mean) / base_mean)
        if shift > threshold:
            alerts.append((col, shift))

    if alerts:
        print("Potential drift signals:")
        for col, shift in alerts[:10]:
            print(f"- {col}: relative mean shift={shift:.3f}")
    else:
        print("No significant mean shifts detected.")


if __name__ == "__main__":
    run_basic_shift_check()
