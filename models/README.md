# Trained Models

This directory contains trained DQN models for Vietnamese traffic signal control.

## Directory Structure

```
models/
├── checkpoints/          # Periodic checkpoints during training
│   ├── vietnamese_optionA/    # Option A (default observation)
│   └── vietnamese_optionB/    # Option B (vehicle-type-aware)
└── final/                # Final trained models after 100k timesteps
```

## Models Available

### Option A: Default Observation
**File:** `final/dqn_vietnamese_optionA_100k.zip`

- Uses standard observation (vehicle count, density, queue)
- Observation shape: (21,)
- Simpler, faster training
- Does NOT distinguish between vehicle types in observation

### Option B: Vehicle-Type-Aware Observation
**File:** `final/dqn_vietnamese_optionB_vtype_100k.zip`

- Uses `VehicleTypeObservationFunction`
- Observation shape: (45,)
- Includes per-lane vehicle counts by type (small/medium/large)
- Agent can learn type-specific strategies

## Checkpoints

During training, models are saved every 10,000 steps:
- `checkpoints/vietnamese_optionA/dqn_vietnamese_optionA_10000_steps.zip`
- `checkpoints/vietnamese_optionA/dqn_vietnamese_optionA_20000_steps.zip`
- ... and so on

Checkpoints allow you to:
- Resume training if interrupted
- Evaluate performance at different training stages
- Compare early vs late training behavior

## Loading Models

### Basic Usage

```python
from stable_baselines3 import DQN
from sumo_rl import SumoEnvironment

# Create environment
env = SumoEnvironment(
    net_file="sumo_rl/nets/2way-single-intersection/single-intersection.net.xml",
    route_file="sumo_rl/nets/2way-single-intersection/single-intersection-vietnamese.rou.xml",
    single_agent=True,
)

# Load trained model
model = DQN.load("models/final/dqn_vietnamese_optionA_100k", env=env)

# Use the model
obs, info = env.reset()
action, _ = model.predict(obs, deterministic=True)
```

### For Option B Models

```python
from sumo_rl import SumoEnvironment
from sumo_rl.environment.observations import VehicleTypeObservationFunction
from stable_baselines3 import DQN

# IMPORTANT: Use same observation class as training
env = SumoEnvironment(
    net_file="sumo_rl/nets/2way-single-intersection/single-intersection.net.xml",
    route_file="sumo_rl/nets/2way-single-intersection/single-intersection-vietnamese.rou.xml",
    single_agent=True,
    observation_class=VehicleTypeObservationFunction,  # ← Required for Option B!
)

model = DQN.load("models/final/dqn_vietnamese_optionB_vtype_100k", env=env)
```

### Continue Training

```python
# Load model and continue training
model = DQN.load("models/checkpoints/vietnamese_optionA/dqn_vietnamese_optionA_50000_steps", env=env)

# Train for additional 50k steps
model.learn(total_timesteps=50000)

# Save the updated model
model.save("models/final/dqn_vietnamese_optionA_150k")
```

## Evaluation Script

Use the provided evaluation script to test trained models:

```bash
# Evaluate Option A model without GUI
uv run python experiments/load_and_evaluate_model.py \
    --model models/final/dqn_vietnamese_optionA_100k \
    --episodes 10

# Evaluate Option B model with GUI
uv run python experiments/load_and_evaluate_model.py \
    --model models/final/dqn_vietnamese_optionB_vtype_100k \
    --vtype-obs \
    --gui \
    --episodes 5
```

## Comparing Models

To compare Option A vs Option B performance:

```bash
# Run both evaluations
uv run python experiments/load_and_evaluate_model.py \
    --model models/final/dqn_vietnamese_optionA_100k \
    --episodes 20

uv run python experiments/load_and_evaluate_model.py \
    --model models/final/dqn_vietnamese_optionB_vtype_100k \
    --vtype-obs \
    --episodes 20
```

Compare the mean rewards to determine which observation approach works better for Vietnamese traffic.

## Model Files

Each saved model creates a `.zip` file containing:
- Neural network weights
- Algorithm hyperparameters
- Training configuration

**Note:** Models are tied to their observation space. You cannot load an Option A model with Option B's observation class (and vice versa).
