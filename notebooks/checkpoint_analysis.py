"""Evaluate a saved NABirds checkpoint and draw Grad-CAM examples."""
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import torch
from torch import nn

from train import build_model, load_splits, make_loaders


def analyze(dataset_path, artifacts, output, device_name="cuda"):
    artifacts, output = Path(artifacts), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((artifacts / "run_config.json").read_text())
    saved = json.loads((artifacts / "final_test_metrics.json").read_text())
    root, splits, labels = load_splits(Path(dataset_path), config["seed"])
    if labels != json.loads((artifacts / "label_map.json").read_text()):
        raise ValueError("Dataset labels differ from the checkpoint label map.")
    device = torch.device(device_name)
    args = SimpleNamespace(seed=config["seed"], workers=4, batch_size=32)
    _, _, _, test = make_loaders(root, splits, args, device)
    model = build_model(len(labels), {}, None).to(device).eval()
    model.load_state_dict(torch.load(artifacts / "best_model.pth",
                                    map_location=device, weights_only=True))
    correct = torch.zeros(len(labels), dtype=torch.long)
    total = torch.zeros_like(correct)
    top5 = 0
    with torch.inference_mode():
        for images, targets in test:
            predictions = model(images.to(device)).topk(5).indices.cpu()
            hits = predictions.eq(targets[:, None])
            total += torch.bincount(targets, minlength=len(labels))
            correct += torch.bincount(targets[hits[:, 0]], minlength=len(labels))
            top5 += hits.any(1).sum().item()
    metrics = {"images": total.sum().item(),
               "top1": correct.sum().item() / total.sum().item(),
               "top5": top5 / total.sum().item()}
    print(f"Saved: {saved}\nRecomputed: {metrics}", flush=True)
    (output / "recomputed_metrics.json").write_text(json.dumps(metrics, indent=2))
    rows = [{"index": i, "name": item["name"], "correct": correct[i].item(),
             "total": total[i].item()}
            for i, item in enumerate(labels) if total[i] > 0]
    rows.sort(key=lambda row: (row["correct"] / row["total"], row["index"]))
    (output / "per_class.json").write_text(json.dumps(rows, indent=2))

    # Keep gradients for the final residual block's activation map.
    features = []
    hook = model.layer4[-1].register_forward_hook(
        lambda _module, _inputs, activation: features.append(activation)
    )
    try:
        for title, selected in (("hardest", rows[:10]), ("easiest", rows[-10:][::-1])):
            figure, axes = plt.subplots(len(selected), 2, figsize=(8, 2.3 * len(selected)),
                                        squeeze=False, layout="constrained")
            for row, pair in zip(selected, axes):
                indices = test.dataset.rows.index[test.dataset.rows["label"] == row["index"]][:2]
                for axis in pair:
                    axis.axis("off")
                for index, axis in zip(indices, pair):
                    image, _ = test.dataset[index]
                    features.clear()
                    logits = model(image[None].to(device).requires_grad_())
                    predicted = logits.argmax(1).item()
                    activation = features[0]
                    gradient, = torch.autograd.grad(logits[0, predicted], activation)
                    heat = (gradient.mean((2, 3), keepdim=True) * activation).sum(1).relu()
                    heat = nn.functional.interpolate(heat[:, None], size=image.shape[-2:],
                                                     mode="bilinear", align_corners=False)[0, 0]
                    heat = heat / heat.max().clamp_min(1e-8)
                    rgb = image * torch.tensor([0.229, 0.224, 0.225])[:, None, None]
                    rgb += torch.tensor([0.485, 0.456, 0.406])[:, None, None]
                    axis.imshow(rgb.permute(1, 2, 0).clamp(0, 1))
                    axis.imshow(heat.detach().cpu(), cmap="jet", vmin=0, vmax=1, alpha=0.35)
                    axis.set_title(f"{row['name']} ({row['correct']}/{row['total']})\n"
                                   f"Predicted: {labels[predicted]['name']}", fontsize=8)
            figure.suptitle(f"Grad-CAM · {title} categories")
            figure.savefig(output / f"gradcam_{title}.png", dpi=110)
            plt.close(figure)
    finally:
        hook.remove()
    return metrics
