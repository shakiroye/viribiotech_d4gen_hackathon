"""
VIRIBIOTECH -- Multi-substrate training dataset generator.
Produces 6 substrates x 5 seeds = 30 runs -> data/training_data.csv
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from data.sensor_simulator import BioReactorSimulator, SubstrateType

SUBSTRATES = list(SubstrateType)
SEEDS      = [42, 7, 123, 999, 2026]
DURATION_H = 48
INTERVAL_S = 30


def generate_all(output_path: str = "data/training_data.csv") -> pd.DataFrame:
    frames = []
    total = len(SUBSTRATES) * len(SEEDS)
    done  = 0

    for substrate in SUBSTRATES:
        for seed in SEEDS:
            done += 1
            print(f"[{done:02d}/{total}] {substrate.value}  seed={seed}")
            sim = BioReactorSimulator(
                duration_hours=DURATION_H,
                sampling_interval_seconds=INTERVAL_S,
                substrate_type=substrate,
                include_anomalies=True,
                seed=seed,
            )
            df = sim.generate()
            df["run_id"] = f"{substrate.value}_seed{seed}"
            frames.append(df)

    dataset = pd.concat(frames)
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    dataset.to_csv(output_path)
    print(f"\nDataset: {len(dataset)} rows x {len(dataset.columns)} cols -> {output_path}")
    print(f"Alert distribution:\n{dataset['alert_level'].value_counts().sort_index().to_string()}")
    print(f"Substrates: {dataset['substrate_type'].value_counts().to_string()}")
    return dataset


if __name__ == "__main__":
    generate_all()
