# Certified Thresholds for Image Detectors

Distribution-free thresholds that keep the miss rate of synthetic image detectors within a stated level for most generators not seen at calibration time.

![Coverage and false alarms](Figures/splits.png)

## Findings

- On 568 latent diffusion generators held out from training, calibration on pooled images kept 63% to 65% of unseen generators within a miss rate of 0.1. The ratio certificate kept 97.9% to 98.6% of them within it.
- The false alarm rates of the ratio certificate on real images were 0.42 for ResNet-18, 0.12 for a linear probe on CLIP features and 0.84 for a linear model on the image spectrum. The two-level union bound gave 0.79, 0.58 and 1.00.
- The quantile of quantiles raised fewer false alarms (0.33, 0.07 and 0.77) under a weaker guarantee.
- For ResNet-18 and CLIP the threshold did not carry over to any of 15 generators outside the sampled population.
- With 22 images of a new outside generator, the hedged certificate left about 10% of those generators above a miss rate of 0.1, with false alarm rates of 0.88 and 0.81 for the same two detectors.
- After JPEG compression of the test images, a CLIP threshold calibrated on original images kept 28.5% of unseen generators within the target. Calibration on compressed images kept 98.6%.

## Figures

![Method](Figures/method.png)

Steps of the two certificates with made-up scores. Left, one score is kept from each calibration generator. Middle, the threshold is a low rank of those scores. Right, the threshold is applied to a new generator and lowered when images of it are available.

![Sample images](Figures/samples.png)

Real images (top), latent diffusion generators of the pool (middle) and outside generators (bottom). Images from [Community Forensics](https://huggingface.co/datasets/OwensLab/CommunityForensics-Small), CC BY-NC-SA 4.0.

![Score distributions](Figures/scores.png)

Scores of real images, of the latent diffusion pool and of the outside generators, with the thresholds.

![Simulation](Figures/simulation.png)

Coverage with known truth against the spread between generators.

![Order](Figures/orders.png)

False alarm rate of the ratio certificate against the order of the calibration statistic.

![Calibration generators](Figures/calibrators.png)

False alarm rate against the number of calibration generators.

![Hedged certificate](Figures/hedging.png)

Hedged certificate on the outside generators against the number of images of the new generator.

## Data

[Community Forensics Small](https://huggingface.co/datasets/OwensLab/CommunityForensics-Small), 25 parquet files (about 30 GB), fetched by `get_data.py`. `Data/meta.npz` holds the generator name, architecture, subset and label of each image. `Results/scores.npz` holds the detector scores, so the experiments and figures run without the images.

## Setup

Python 3.10. Training and scoring need a CUDA 12.8 build of PyTorch (the runs used an RTX 5070 Ti with 16 GB).

```
pip install -r requirements.txt
```

## Run

Experiments, simulation, figures and tests from the stored scores:

```
python Code/test_certify.py
python Code/experiments.py
python Code/simulate.py
python Code/exact_shares.py
python Code/make_figures.py
```

To compute the scores again from the images:

```
python Code/get_data.py
hf download laion/CLIP-ViT-B-32-laion2B-s34B-b79K open_clip_model.safetensors
python Code/prepare.py
python Code/scores.py
```

`prepare.py` writes an 11 GB image array to `Data`. The sample images figure is drawn only when that array is present.

## Folders

- `Code`: certificates, detectors, experiments and tests
- `Data`: image labels and generator names
- `Results`: detector scores, result files and logs
- `Figures`: figures of the study
