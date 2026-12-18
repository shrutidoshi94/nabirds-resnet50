# How well can a model identify birds from photos?

This is a **fine-grained image classification** project. I used **NABirds**, a dataset from the Cornell Lab of Ornithology, to identify birds across **555 categories**, including labels that distinguish sex or plumage. Each image was cropped around the bird using the dataset's annotations.

I used **transfer learning** by starting with ResNet-50 pretrained on ImageNet, then **fine-tuned** selected parts of the model on the bird photos. Updating two late feature blocks plus the final classifier gave the best result. On 24,633 test images, it reached **80.29% top-1 accuracy** (the first guess was correct) and **96.40% top-5 accuracy** (the correct answer was among its first five guesses).

<img src="assets/demo/flying-bird-transparent.gif" width="100%" alt="Pixel-art bird flying across the page">

## What I built

I built a PyTorch training pipeline with a held-out test set, compared how much of ResNet-50 to fine-tune, and independently checked the saved checkpoints. The matched 30-epoch comparison found that training one additional stage improved test top-1 by **1.74 percentage points**.

## Try a prediction on CPU

```sh
python -m pip install torch torchvision pandas numpy Pillow scikit-learn
python kaggle/predict.py assets/demo/prairie-falcon.jpg
```

The included NABirds training example is already cropped around the bird. It demonstrates the prediction workflow. On CPU, the first three of five predictions were:

```text
1. Prairie Falcon (91.5%)
2. Swainson's Hawk (Immature) (3.6%)
3. Red-tailed Hawk (Light morph immature) (1.8%)
```

The script expects a bird crop and prints model scores. It does not locate the bird in a full image.

## What we tested

Each linked Jupyter notebook contains its saved results and the code to reproduce the experiment locally or on Kaggle. The experiments below show the progression from using ResNet-50's pretrained features to fine-tuning one or two of its last stages. These stages are groups of layers near the end of the model. The **classifier head** converts their features into scores for the 555 bird categories. A **frozen** stage keeps its pretrained weights fixed.

| Experiment | Epochs | Best validation top-1 | Test top-1 | Test top-5 | Evidence notebook |
|---|---:|---:|---:|---:|---|
| Keep all ResNet-50 feature layers frozen and train a new classifier head | 20 | 55.24% | 52.18% | 81.33% | [Results, curves, and heatmaps](notebooks/kaggle-head-only-20-v1.ipynb) |
| Unfreeze the last two stages and train the head | 20 | 73.51% | 68.59% | 91.10% | [Results, curves, and saved heatmaps](notebooks/earlier-20-epoch.ipynb) |
| Unfreeze the last stage and train the head | 30 | 81.74% | 78.55% | 95.79% | [Results and learning curves](notebooks/kaggle-layer4-v1.ipynb) |
| Unfreeze the last two stages and train the head | 30 | **83.83%** | **80.29%** | **96.40%** | [Results and learning curves](notebooks/kaggle-full-v1.ipynb) |

The 30-epoch **last-stage** and **last-two-stage matched** runs used the same seed, data splits, and training schedule. Unfreezing the additional stage improved test top-1 by **1.74 percentage points** in that comparison. The other runs used different recipes or schedules. The 20-epoch classifier-only run used the same training pipeline as the recent 30-epoch runs, with a shorter training budget. The archived 20-epoch fine-tuning run used a different recipe, so the two 20-epoch rows share an epoch count but do not isolate the effect of unfreezing layers. The [earlier eight-epoch baseline](notebooks/classifier-only-baseline.ipynb) is retained separately.

Both matched runs used **21,536 training images** to update the model, **2,393 validation images** to select the best checkpoint (saved model weights), and **24,633 official test images** to measure final accuracy. The notebooks show **learning curves** for training and validation. In both runs, validation accuracy leveled off below accuracy on a clean sample of training images. That difference is the **generalization gap**. The curves alone cannot rule out overfitting or underfitting.

**Grad-CAM** heatmaps show which regions of a cropped photo supported a prediction. Each notebook shows examples from the easiest and hardest categories. The [exported figures](assets/) include the learning curves and Grad-CAM grids for all four experiments. Separate evaluations reproduced the reported top-1 and top-5 for the two matched 30-epoch runs and the 20-epoch classifier-only run. [30-epoch verification](https://www.kaggle.com/code/shrutidoshi94/nabirds-checkpoint-analysis/output) · [20-epoch classifier verification](https://www.kaggle.com/code/shrutidoshi94/nabirds-head-only-20-analysis/output)

## Where the model struggled

In the earlier 30-epoch notebook analysis, categories with **10 or fewer training images** averaged **52.6% per-class test accuracy**, compared with **78.4%** for categories with more training images. That's a **25.9-point gap**. Each category counts equally in these averages. The result shows an association between training coverage and accuracy in this run. [Original error analysis, section 12](nabirdsnotebook.ipynb)

![Training and validation curves for the best 30-epoch model](assets/kaggle-full-v1/loss_and_accuracy.png)

<details>
<summary>Download experiment outputs and checkpoints</summary>

The [models folder](models/) contains one ResNet-50 checkpoint for each of the four experiments in the table. Its index documents the source of each file.

Each row links to the Kaggle output page. Private runs require access to the owning Kaggle account. The files download into the indicated `runs/` folders, which Git ignores to avoid tracking duplicate checkpoint downloads. The notebooks and [exported figures](assets/) are available directly in the repo. The [original high-resolution PNG exports](https://github.com/shrutidoshi94/nabirds-resnet50/tree/c45c57d/images) are preserved in Git history.

| Run | Kaggle outputs | Local download folder | Contents |
|---|---|---|---|
| One-epoch smoke test | [Output files](https://www.kaggle.com/code/shrutidoshi94/nabirds-resnet50-train/output) | `runs/nabirds-resnet50-train/` | Checkpoint, label map, configuration, history, test-subset metrics, and log |
| Two-stage fine-tuning, 30 epochs | [Output files](https://www.kaggle.com/code/shrutidoshi94/nabirds-resnet50-full/output) | `runs/nabirds-resnet50-full/` | Checkpoint, label map, configuration, history, official test metrics, and log |
| One-stage fine-tuning, 30 epochs | [Output files](https://www.kaggle.com/code/shrutidoshi94/nabirds-resnet50-layer4/output) | `runs/nabirds-resnet50-layer4/` | Checkpoint, label map, configuration, history, official test metrics, and log |
| Classifier only, 20 epochs | [Output files](https://www.kaggle.com/code/shrutidoshi94/nabirds-resnet50-head-only-20/output) | `runs/nabirds-resnet50-head-only-20/` | Checkpoint, label map, configuration, history, official test metrics, and log |
| Classifier-only checkpoint re-evaluation | [Output files](https://www.kaggle.com/code/shrutidoshi94/nabirds-head-only-20-analysis/output) | `runs/nabirds-head-only-20-analysis/` | Recomputed accuracy, per-class results, heatmaps, and log |
| Classifier-only reproduction | [Output files](https://www.kaggle.com/code/shrutidoshi94/nabirds-classifier-gradcam/output) | `runs/nabirds-classifier-gradcam/` | Checkpoint, official test metrics, per-class accuracy, heatmaps, and log |
| Checkpoint re-evaluation | [Output files](https://www.kaggle.com/code/shrutidoshi94/nabirds-checkpoint-analysis/output) | `runs/nabirds-checkpoint-analysis/` | Recomputed accuracy, per-class results, heatmaps, and log for both 30-epoch checkpoints |
| Original Kaggle notebook | [Output files](https://www.kaggle.com/code/shrutidoshi94/nabirdsnotebook/output) | `runs/nabirdsnotebook/` | Current notebook run’s two checkpoints, metrics, history, confusion pairs, images, and log |


To download a run from the command line, sign in to Kaggle and run:

```sh
kaggle kernels output shrutidoshi94/nabirds-resnet50-full -p runs/nabirds-resnet50-full
```

Replace the run name with the one from the table. The [archived 20-epoch export](notebooks/earlier-20-epoch.ipynb) remains in the repository. The original notebook’s current Kaggle output is from its later 30-epoch version.

</details>

<details>
<summary>Reproduce training</summary>

## Train from the command line

The [training script](kaggle/train.py) uses the notebook's seeded split, cropped inputs, and fine-tuning recipe. All three settings share the same training and evaluation pipeline. Choose `--recipe head-only`, `--recipe layer4-head`, or `--recipe layer3-layer4-head` (default). Frozen BatchNorm layers keep their pretrained running statistics. The head-only setting uses the shared recipe and is a separate experiment from the notebook's eight-epoch baseline.

From an environment with Python and the training dependencies:

```sh
python -m pip install torch torchvision pandas numpy Pillow scikit-learn
python kaggle/train.py --dataset-path /path/to/nabirds --output-dir runs/smoke --smoke
python kaggle/train.py --dataset-path /path/to/nabirds --output-dir runs/main
```

Smoke mode runs one epoch with up to four batches per split and checks the full artifact flow. Its metrics are for debugging. Add `--no-pretrained` for an offline smoke test when the ImageNet weights are unavailable. Each run requires a new output directory and writes its configuration, ordered class ID/name map, training history, final test metrics, and best checkpoint together.

### Submit a private GPU script job

The [Kaggle metadata](kaggle/kernel-metadata.json) stages a new private job under `shrutidoshi94/nabirds-resnet50-train` and attaches `shrutidoshi94/nabirds`. The script uses the existing notebook's dataset path, with a fallback for Kaggle's shorter mount path, and writes to `/kaggle/working/nabirds-run`. If submitting from a different account, update the owner in the job ID and ensure that account has access to the attached dataset.

Install the [Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md) and sign in locally with `kaggle auth login` before the first push. The push starts the job, and the initial version defaults to smoke mode.

```sh
kaggle kernels push -p kaggle
kaggle kernels status shrutidoshi94/nabirds-resnet50-train
kaggle kernels output shrutidoshi94/nabirds-resnet50-train -p runs/kaggle-smoke
```

After checking the smoke outputs, copy `kaggle/` to a separate staging folder and set `KAGGLE_SMOKE = False` in its `train.py`. Push that folder to run the full 30-epoch recipe, then download the outputs to a new destination. No sign-in is needed to use the training script with local data.

</details>

## Dataset and credits

Course project for Santa Clara University's **Data Analytics with Python**. NABirds comes from the [Cornell Lab of Ornithology](https://www.birds.cornell.edu/home/) and its collaborators. See the [dataset page](https://dl.allaboutbirds.org/nabirds) and Van Horn et al., [*Building a Bird Recognition App and Large Scale Dataset With Citizen Scientists*](https://openaccess.thecvf.com/content_cvpr_2015/papers/Horn_Building_a_Bird_2015_CVPR_paper.pdf), CVPR 2015.

> Data provided by the Cornell Lab of Ornithology, with thanks to photographers and contributors of crowdsourced data at AllAboutBirds.org/Labs. This material is based upon work supported by the National Science Foundation under Grant No. 1010818.
