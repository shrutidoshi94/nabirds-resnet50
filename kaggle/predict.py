"""Print the top five predictions for a cropped NABirds image."""
import argparse
import json
from pathlib import Path

from PIL import Image
import torch
from torchvision import transforms

from train import build_model, pad_to_square


def main():
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Photo already cropped around the bird")
    parser.add_argument("--checkpoint", type=Path,
                        default=repo / "models/layer3-layer4-head-30.pth")
    parser.add_argument("--labels", type=Path,
                        default=repo / "results/kaggle-full-v1/label_map.json")
    args = parser.parse_args()
    labels = json.loads(args.labels.read_text())
    if [row["index"] for row in labels] != list(range(len(labels))):
        parser.error("Label map indices must be ordered and contiguous")
    model = build_model(len(labels), {}, None).eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    preprocess = transforms.Compose([
        transforms.Lambda(pad_to_square), transforms.Resize(256),
        transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    with Image.open(args.image) as image:
        tensor = preprocess(image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        scores, indices = model(tensor).softmax(dim=1)[0].topk(min(5, len(labels)))
    for rank, (score, index) in enumerate(zip(scores.tolist(), indices.tolist()), 1):
        print(f"{rank}. {labels[index]['name']} ({score:.1%})")


if __name__ == "__main__":
    main()
