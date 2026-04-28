# Train Action-Chunking-Transformer (ACT) on SO101 Scripted Dataset
# Modified for NVIDIA 1650Ti (4GB VRAM) - reduced batch size, overnight training

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[0]
# If running from scripts/train/, use parents[2] instead:
# PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT))

import torch
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.common.datasets.utils import dataset_to_policy_features
from lerobot.common.policies.act.configuration_act import ACTConfig
from lerobot.common.policies.act.modeling_act import ACTPolicy
from lerobot.configs.types import FeatureType
from lerobot.common.datasets.factory import resolve_delta_timestamps
import torchvision
import json
import time

# ============================================================
# CONFIGURATION — adjust these for your setup
# ============================================================

# Dataset settings
DATASET_NAME = "so101_scripted_150"
DATASET_ROOT = str(PROJECT_ROOT / "data" / "so101_scripted_150")

# Training settings
TRAINING_STEPS = 100_000    # 100k steps for good results (overnight on 1650Ti)
BATCH_SIZE = 4              # Small batch for 4GB VRAM — increase to 8 if no OOM
NUM_WORKERS = 2             # Keep low to save RAM
LEARNING_RATE = 1e-4
LOG_FREQ = 100
SAVE_FREQ = 10_000          # Save checkpoint every 10k steps

# ACT settings
CHUNK_SIZE = 10
N_ACTION_STEPS = 10

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

# ============================================================
# DATASET METADATA & POLICY SETUP
# ============================================================

print(f"\nLoading dataset metadata from: {DATASET_ROOT}")
dataset_metadata = LeRobotDatasetMetadata(DATASET_NAME, root=DATASET_ROOT)
print(f"Total episodes: {dataset_metadata.total_episodes}")
print(f"Total frames: {dataset_metadata.total_frames}")

features = dataset_to_policy_features(dataset_metadata.features)
output_features = {key: ft for key, ft in features.items() if ft.type is FeatureType.ACTION}
input_features = {key: ft for key, ft in features.items() if key not in output_features}

# Remove wrist image if present (not used by deploy script)
if "observation.wrist_image" in input_features:
    input_features.pop("observation.wrist_image")
    print("Dropped observation.wrist_image from inputs")

print(f"Input features: {list(input_features.keys())}")
print(f"Output features: {list(output_features.keys())}")

# Create ACT config and policy
cfg = ACTConfig(
    input_features=input_features,
    output_features=output_features,
    chunk_size=CHUNK_SIZE,
    n_action_steps=N_ACTION_STEPS,
)
delta_timestamps = resolve_delta_timestamps(cfg, dataset_metadata)

policy = ACTPolicy(cfg, dataset_stats=dataset_metadata.stats)
policy.train()
policy.to(device)

n_params = sum(p.numel() for p in policy.parameters())
print(f"Policy parameters: {n_params:,}")

# ============================================================
# DATASET & DATALOADER
# ============================================================

from torchvision import transforms

class AddGaussianNoise:
    """Adds Gaussian noise for data augmentation."""
    def __init__(self, mean=0., std=0.02):
        self.mean = mean
        self.std = std

    def __call__(self, tensor):
        noise = torch.randn(tensor.size()) * self.std + self.mean
        return (tensor + noise).clamp(0, 1)

transform = transforms.Compose([
    AddGaussianNoise(mean=0., std=0.02),
])

dataset = LeRobotDataset(
    DATASET_NAME,
    delta_timestamps=delta_timestamps,
    root=DATASET_ROOT,
    image_transforms=transform,
)

optimizer = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE)
dataloader = torch.utils.data.DataLoader(
    dataset,
    num_workers=NUM_WORKERS,
    batch_size=BATCH_SIZE,
    shuffle=True,
    pin_memory=True,
    drop_last=True,
)

# ============================================================
# TRAINING LOOP
# ============================================================

checkpoint_dir = PROJECT_ROOT / "checkpoints" / "act_so101_sim"
checkpoint_dir.mkdir(parents=True, exist_ok=True)

print(f"\n{'='*60}")
print(f"Starting training: {TRAINING_STEPS} steps, batch_size={BATCH_SIZE}")
print(f"Checkpoints will be saved to: {checkpoint_dir}")
print(f"{'='*60}\n")

step = 0
done = False
start_time = time.time()
epoch = 0

while not done:
    epoch += 1
    for batch in dataloader:
        inp_batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        loss, _ = policy.forward(inp_batch)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if step % LOG_FREQ == 0:
            elapsed = time.time() - start_time
            steps_per_sec = step / elapsed if elapsed > 0 else 0
            eta_seconds = (TRAINING_STEPS - step) / steps_per_sec if steps_per_sec > 0 else 0
            eta_hours = eta_seconds / 3600

            print(
                f"step: {step:>6d}/{TRAINING_STEPS} | "
                f"loss: {loss.item():.4f} | "
                f"epoch: {epoch} | "
                f"speed: {steps_per_sec:.1f} steps/s | "
                f"ETA: {eta_hours:.1f}h"
            )

        # Save intermediate checkpoint
        if step > 0 and step % SAVE_FREQ == 0:
            save_dir = checkpoint_dir / f"step_{step:06d}"
            policy.save_pretrained(str(save_dir))
            print(f"  >> Checkpoint saved to {save_dir}")

        step += 1
        if step >= TRAINING_STEPS:
            done = True
            break

# ============================================================
# SAVE FINAL CHECKPOINT
# ============================================================

total_time = time.time() - start_time
print(f"\nTraining complete! {TRAINING_STEPS} steps in {total_time/3600:.1f} hours")

# Save final model
final_dir = checkpoint_dir / "final"
policy.save_pretrained(str(final_dir))

# Save deploy metadata (needed by deploy_act.py)
def _to_jsonable(x):
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    try:
        import numpy as _np
        if isinstance(x, _np.ndarray):
            return x.tolist()
        if isinstance(x, (_np.integer,)):
            return int(x)
        if isinstance(x, (_np.floating,)):
            return float(x)
    except Exception:
        pass
    return str(x)

deploy_metadata = {
    "dataset_repo_id": DATASET_NAME,
    "features": dataset_metadata.features,
    "stats": dataset_metadata.stats,
    "act_config": {
        "chunk_size": CHUNK_SIZE,
        "n_action_steps": N_ACTION_STEPS,
    },
}

(final_dir / "deploy_metadata.json").write_text(
    json.dumps(_to_jsonable(deploy_metadata), indent=2, sort_keys=True),
    encoding="utf-8",
)

# Also save to the parent checkpoint dir for convenience
(checkpoint_dir / "deploy_metadata.json").write_text(
    json.dumps(_to_jsonable(deploy_metadata), indent=2, sort_keys=True),
    encoding="utf-8",
)

print(f"Final checkpoint saved to: {final_dir}")
print(f"Deploy metadata saved alongside checkpoint")

# ============================================================
# QUICK INFERENCE TEST
# ============================================================

print("\nRunning quick inference test on episode 0...")

class EpisodeSampler(torch.utils.data.Sampler):
    def __init__(self, dataset, episode_index):
        from_idx = dataset.episode_data_index["from"][episode_index].item()
        to_idx = dataset.episode_data_index["to"][episode_index].item()
        self.frame_ids = range(from_idx, to_idx)
    def __iter__(self):
        return iter(self.frame_ids)
    def __len__(self):
        return len(self.frame_ids)

policy.eval()
actions = []
gt_actions = []

episode_sampler = EpisodeSampler(dataset, 0)
test_dataloader = torch.utils.data.DataLoader(
    dataset, num_workers=0, batch_size=1, shuffle=False,
    pin_memory=False, sampler=episode_sampler,
)

policy.reset()
with torch.no_grad():
    for batch in test_dataloader:
        inp_batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        action = policy.select_action(inp_batch)
        actions.append(action)
        gt_actions.append(inp_batch["action"][:, 0, :])

actions = torch.cat(actions, dim=0)
gt_actions = torch.cat(gt_actions, dim=0)
print(f"Mean action error: {torch.mean(torch.abs(actions - gt_actions)).item():.4f}")
print("\nDone! Ready to deploy with:")
print(f"  python scripts/deploy/deploy_act.py --checkpoint {final_dir}")
