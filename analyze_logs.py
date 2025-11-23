from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import os
import numpy as np

def analyze_log(log_path):
    print(f"Analyzing log: {log_path}")
    event_acc = EventAccumulator(log_path)
    event_acc.Reload()

    tags = event_acc.Tags()['scalars']
    print(f"Available tags: {tags}")

    metrics = [
        'rollout/ep_rew_mean',
        'rollout/ep_len_mean',
        'train/loss',
        'train/entropy_loss',
        'train/value_loss',
        'train/approx_kl'
    ]

    for tag in metrics:
        if tag in tags:
            events = event_acc.Scalars(tag)
            values = [e.value for e in events]
            steps = [e.step for e in events]
            
            if not values:
                print(f"\n{tag}: No data")
                continue
                
            print(f"\n--- {tag} ---")
            print(f"Start: {values[0]:.4f}")
            print(f"End:   {values[-1]:.4f}")
            print(f"Min:   {np.min(values):.4f}")
            print(f"Max:   {np.max(values):.4f}")
            print(f"Mean:  {np.mean(values):.4f}")
            
            # Trend (Simple Linear Regression slope)
            if len(values) > 1:
                slope = np.polyfit(range(len(values)), values, 1)[0]
                trend = "UP" if slope > 0 else "DOWN"
                print(f"Trend: {trend} (Slope: {slope:.6f})")

if __name__ == "__main__":
    log_file = "/Users/mykolamr/Code/MY/experiments/gemrl/logs/battle_test/PPO_1/events.out.tfevents.1763898172.prefect.2694156.0"
    if os.path.exists(log_file):
        analyze_log(log_file)
    else:
        print(f"File not found: {log_file}")
