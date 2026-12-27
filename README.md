# Rock, Paper, Scissors — CNN with Transfer Learning

**[Play it live: rock-paper-scissors-cnn.vercel.app](https://rock-paper-scissors-cnn.vercel.app)** with your camera, a photo or a sample hand (source in [`web/`](web/)).

A hand-gesture image classifier built with PyTorch. It fine-tunes a pretrained **ResNet18** (ImageNet weights) on the
Rock-Paper-Scissors dataset and explains each step in the notebook.

## What the notebook covers

- Downloading and exploring the dataset (the notebook downloads it automatically)
- How a computer sees images, and how convolution filters work
- Data augmentation and a stratified 80/20 train/validation split
- Transfer learning: ResNet18 at 224×224, freezing early layers, two learning rates, label smoothing,
  LR scheduler and best-checkpoint selection
- Evaluation on the official test set with flip test-time augmentation, confusion matrix, and a dedicated
  paper-vs-scissors error analysis
- Filter and feature-map visualization, Grad-CAM, predicting your own photo, saving/loading the model

## Project structure

```
Rock_Paper_Scissors/
├── README.md
├── requirements.txt
├── .gitignore
└── notebooks/
    └── rock_paper_scissors_cnn.ipynb
```

## How to run

**Google Colab (recommended):** open the notebook, choose Runtime > Change runtime type > GPU, then Runtime > Run all.

**Locally:**

```bash
pip install -r requirements.txt     # install torch with CUDA first if you have an NVIDIA GPU
jupyter notebook notebooks/rock_paper_scissors_cnn.ipynb
```

Note: the notebook writes data to `/content/...` (the Colab path). To run it locally, change `DATA_ROOT` and
`MODEL_PATH` to local folders.

## Results

Official test set (372 images, original and mirrored view averaged): **100% accuracy**, with precision and recall
of 1.000 for all three classes. Early stopping ended training after 6 epochs (1.9 minutes on a Colab GPU).

The test images are computer-generated hands on white, very similar to the training images, so this does not mean
the model works everywhere. On 90 harder pictures made from nine of the dataset's hands:

| Pictures | Network alone | With the hand finder used in the web demo |
|---|---|---|
| Hand fills the picture, six backgrounds | 52 / 54 | 52 / 54 |
| Small, off-centre hand in a busy picture | 9 / 27 | 27 / 27 |
| Hand held sideways | 3 / 9 | 9 / 9 |

The trained weights (`.pth`) are git-ignored because of their size; the same weights are in `web/rps-resnet18.onnx`.
