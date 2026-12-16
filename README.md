# GANs

A PyTorch Deep Convolutional GAN (DCGAN-style) repository for generating `64×64` images across two subprojects: RGB human faces (`faces/`) and grayscale mazes (`mazes/`).

## Subprojects

### 1. Faces (`faces/`)
- **Dataset (`faceDataset.py`)**: `FaceDataset` loads numbered `.jpg` images (`{idx+1:06d}.jpg`, e.g., CelebA `img_align_celeba`), resizes and center-crops to `64×64`, and normalizes pixel values.
- **Model (`GAN.py`)**:
  - `Generator`: 5 `ConvTranspose2d` layers with `BatchNorm2d`, `ReLU`, and `Tanh` outputting `(3, 64, 64)` RGB images from a 100-dimensional latent noise vector.
  - `Discriminator`: 6 `Conv2d` layers with `BatchNorm2d`, `LeakyReLU(0.2)`, and `Sigmoid`.
  - Trained with Adam (`lr=2e-4`, `betas=(0.5, 0.999)`) and Binary Cross-Entropy loss.
- **Notebook (`train.ipynb`)**: Loads the dataset, previews a 64-image sample grid, and trains the GAN while plotting generated samples.

### 2. Mazes (`mazes/`)
- **Dataset (`mazesDataset.py`)**: `MazesDataset` loads numbered `.png` maze images (`{idx}.png`).
- **Model (`GAN.py`)**:
  - `Generator` & `Discriminator`: DCGAN architecture adapted for single-channel `(1, 64, 64)` grayscale images, trained with Adam (`lr=1e-4`, `betas=(0.5, 0.999)`) and Binary Cross-Entropy loss.
- **Notebook (`train.ipynb`)**: Previews dataset samples, trains the GAN, and plots grayscale generated mazes.

## Project Structure

```text
GANs/
├── faces/
│   ├── faceDataset.py
│   ├── GAN.py
│   └── train.ipynb
└── mazes/
    ├── GAN.py
    ├── mazesDataset.py
    └── train.ipynb
```

## Requirements

- Python 3.10+
- `torch`
- `torchvision`
- `numpy`
- `matplotlib`

## Usage

Training is driven interactively via the Jupyter notebooks (`faces/train.ipynb` and `mazes/train.ipynb`):
1. Update the dataset directory path in the notebook (configured by default to `/home/tymqsz/GANs/data/img_align_celeba/` for faces and `/home/tymqsz/GANs/data/mazes/resized64` for mazes).
2. In `mazes/train.ipynb`, ensure `MazesDataset` is imported from `mazesDataset`.
3. Run the notebook cells sequentially to train and visualize generated samples.
