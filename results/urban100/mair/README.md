# A second released comparator on Urban100: MaIR (CVPR 2025), on identical noise draws

[`../full100`](../full100/README.md) compares the pipeline with GRL-B (2023), through that model's released outputs.
This run adds a second, architecturally different and more recent released model: MaIR, a Mamba restoration network
with checkpoints for colour denoising at σ 15 / 25 / 50.

- **Run.** Kaggle GPU kernel [`trnquanghuyn/urban100-mair`](https://www.kaggle.com/code/trnquanghuyn/urban100-mair)
  (T4 ×2, 2 h 57 min) of [`notebooks/urban100_mair.ipynb`](../../../notebooks/urban100_mair.ipynb).
  Scores: [`scores.csv`](scores.csv), [`summary.json`](summary.json).
- **Why MaIR and not the planned models.** The plan was a rerun of IPT-V2 or Hi-IR, which hold the best published
  Urban100 σ 50 numbers without an external prior (30.60 / 30.59). Neither has released code or weights (rechecked
  2026-12-04), so their margins stay unpaired and unclaimed. MaIR's published Urban100 numbers (35.35 / 33.22 / 30.30)
  are *below* GRL-B's, which was stated before the run: this is a second comparator, not a harder one.
- **Method.** The authors' `mair_arch.py` and partition test at commit `07d58af`, fp32, on the noisy images of the
  full-100 run (DMID protocol, draw 0), scored by the same `psnr`.
- **One substitution.** `mamba_ssm`'s compiled selective scan does not install without a toolchain. It is replaced by a
  forward-only CUDA kernel with the same recurrence, compiled at run time. Its validity is gate G1 below.

## The pre-registered gates all pass

| gate | result |
|---|---|
| G1: the kernel equals a PyTorch reference of the recurrence | max relative error 1.1·10⁻⁷ (limit 10⁻⁴) |
| G2: Kodak24 σ 50 within ±0.05 dB of the published 30.04 | **30.051** (+0.011), 24 images |
| G3: Urban100 within ±0.05 dB of the published 33.22 / 30.30 | **33.213** (−0.007) / **30.292** (−0.008), 100 images each |
| G4: every Urban100 noisy image matches the stored draw | 212 / 212 |

So the rerun reproduces MaIR's paper to 0.01 dB on our copies, our draws and our scoring code.

## Result

Paired per image, same noisy input, same clean copy, same scoring code:

| σ | ours | MaIR | ours − MaIR | 95 % CI | images better | sign-flip p |
|---|---:|---:|---:|---:|---:|---:|
| 25 | 33.402 | 33.213 | **+0.189** | [+0.167, +0.212] | **100 / 100** | < 10⁻⁵ |
| 50 | 30.671 | 30.292 | **+0.378** | [+0.340, +0.417] | **100 / 100** | < 10⁻⁵ |

On the 88 images that had no part in choosing the settings: **+0.184** (88 / 88) at σ 25 and **+0.369** (88 / 88) at
σ 50.

Two decompositions of the same data:

| contrast, full 100 | σ 25 | σ 50 |
|---|---:|---:|
| tiles ×2 without adaptation − MaIR | +0.047 (74 / 100, p = 3·10⁻⁴) | +0.230 (96 / 100) |
| GRL-B's released outputs − MaIR | +0.124 (90 / 100) | +0.158 (90 / 100) |

- The frozen diffusion prior with tiles and a flip, before any test-time training, is already ahead of MaIR at both
  noise levels.
- GRL-B is ahead of MaIR by 0.12 / 0.16 dB on identical draws, which is the difference the two papers publish
  (33.35 − 33.22 and 30.46 − 30.30). Two independent published numbers and two independent reruns agree to 0.01 dB;
  that is a check on the whole comparison chain, not only on this run.

## MaIR+ (×8 self-ensemble): measured on 12 images, extrapolated to the rest

MaIR+ costs eight forward passes: 524 s per image here, about 11 GPU-hours for the set, more than the quota that was
left. It was therefore run on the 12 images `range(8, 100, 8)` at σ 50, an amendment recorded before any full-set score
existed.

- **Increment on identical draws:** MaIR+ − MaIR = **+0.109 dB** (12 / 12 images, from +0.058 to +0.165). The papers'
  increment is +0.11.
- **Extrapolated to the full set:** MaIR 30.292 + 0.109 = 30.40 for MaIR+ (published 30.41), against our 30.671: a
  margin of about **+0.27 dB**. This is an extrapolation from 12 images and is labelled as one.
- **Not used as evidence:** on those 12 images themselves the pipeline is 0.34 dB ahead of MaIR+ (12 / 12), but they are
  the images its settings were tuned on, so that comparison is biased in its favour.

## What this establishes, and what it does not

- **Establishes.** On Urban100 at σ 25 and σ 50 the pipeline is ahead of two released supervised models without an
  external prior, GRL-B (2023) and MaIR (2025), on identical draws, on every one of the 100 images against MaIR, and on
  the held-out 88 alone.
- **Does not establish.** Anything against IPT-V2, Hi-IR or PTG-RM, which cannot be rerun; anything at σ 15, where the
  pipeline does not beat GRL-B and MaIR was not run; and a full-set statement about MaIR+, which rests on 12 images.
- **Class.** As everywhere in this study, the pipeline performs test-time training on each image, so the comparison is
  between a supervised network and "no task-specific training plus test-time adaptation", at about 4 GPU-minutes per
  image against about one for MaIR with this scan kernel.
