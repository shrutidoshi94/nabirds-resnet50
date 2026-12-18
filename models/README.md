# Model checkpoints

Each `.pth` file is a PyTorch ResNet-50 state dict for the 555 NABirds categories.

| Experiment | Checkpoint | Results |
|---|---|---|
| Classifier only, 20 epochs | [head-only-20.pth](head-only-20.pth) | [Run records](../results/kaggle-head-only-20-v1/) |
| Last two stages and classifier, earlier 20-epoch recipe | [earlier-20-epoch.pth](earlier-20-epoch.pth) | [Archived records](../results/earlier-20-epoch/) |
| Last stage and classifier, 30 epochs | [layer4-head-30.pth](layer4-head-30.pth) | [Run records](../results/kaggle-layer4-v1/) |
| Last two stages and classifier, 30 epochs | [layer3-layer4-head-30.pth](layer3-layer4-head-30.pth) | [Run records](../results/kaggle-full-v1/) |

The three recent checkpoints were downloaded from their respective Kaggle jobs and independently evaluated on the official test split. The earlier 20-epoch file is the original repository checkpoint, previously named `best_model.pth`. It was committed with the earlier experiment's exports, but its exact run identity and test scores remain unverified.
