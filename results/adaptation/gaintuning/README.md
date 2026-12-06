# GainTuning's loss and recipe on ADM, against our R2R adaptation

GainTuning (Mohan et al., NeurIPS 2021) is the direct prior art for the adaptation step: per-channel gains fitted on
one noisy test image with a SURE loss. [`../README.md`](../README.md) and the draft listed "GainTuning on ADM" as never
run. This is that run, at our compute budget, on held-out Urban100 images and identical noise draws.

- **Runs.** Kaggle GPU kernels (T4 ×2) of [`notebooks/adaptation_gaintuning.ipynb`](../../../notebooks/adaptation_gaintuning.ipynb),
  one source with three builds (`STAGE`):
  [`adaptation-gaintuning-probe`](https://www.kaggle.com/code/trnquanghuyn/adaptation-gaintuning-probe) (47 min),
  [`adaptation-gaintuning`](https://www.kaggle.com/code/trnquanghuyn/adaptation-gaintuning) (8 h 36 min) and
  [`adaptation-sure-ours`](https://www.kaggle.com/code/trnquanghuyn/adaptation-sure-ours) (4 h 43 min).
- **Files.** [`scores.csv`](scores.csv) (held-out images, every arm), [`dev.csv`](dev.csv) (development images:
  probe and learning-rate tuning), [`tests.csv`](tests.csv), [`summary.json`](summary.json).
- **Pre-registration.** Arms, images, gates and the decision rule were fixed before any score. The gate and the
  kernel layout were amended after the probe, before any held-out score. Both are listed under "Deviations".

## Arms

All three are applied the same way: one step at t(σ), 384-px tiles with overlap 96, horizontal-flip average.

| arm | loss | parameters | optimiser | steps × crops of 256² |
|---|---|---|---|---|
| **A**: R2R, our recipe (the frozen pipeline) | R2R, α = 0.5 | conv gains + GroupNorm γ/β | Muon, lr 10⁻³ | 90 × 4, fp16 |
| **B**: SURE, GainTuning's recipe | Monte-Carlo SURE, ε = 1.4·10⁻⁴ σ | conv gains only, last layer excluded | Adam, lr ×0.1 after 20 % of the steps | 100 × 2, fp32 |
| **C**: SURE, our recipe | the same SURE | as A | as A | 90 × 2, fp32 |

- **Equal forward passes.** SURE needs two passes per crop, so two crops per step give B and C the pass count of A.
- **This is not GainTuning at its own budget.** Its 100 passes through 5000 patches of 50² would cost about
  3.7 GPU-hours per image on ADM. B is "GainTuning's loss, parameter set and schedule shape at our budget".
- **B's learning rate was re-tuned.** GainTuning's 10⁻⁴ assumes thousands of updates. It was chosen from
  {10⁻⁴, 10⁻³, 10⁻²} on development images, with ground truth, as our own settings were.
- **A is not rerun on the held-out images.** Its scores are the stored ones of
  [`../confirm/scores.csv`](../confirm/scores.csv), same draws. C takes A's settings unchanged, so it is untuned for
  SURE.
- **Images.** Tuning: development images 8, 32, 56, 80. Test: 18 held-out images, every fifth of confirm-88, at
  σ = 25 and 50.

## Gates

| gate | result |
|---|---|
| ε is numerically sound: raising it to the next grid value moves SURE by < 5 % of the MSE | GainTuning's own ε passes at both σ; the divergence moves by 0.03 % (σ 50) and 0.005 % (σ 25) |
| SURE is unbiased for the true MSE of the unadapted model (44 disjoint development crops, within 3 SE) | −2.1 %, z = −0.48 (σ 50); −0.9 %, z = −0.34 (σ 25) |
| the frozen pipeline reproduces its stored score (probe, image 8, σ 50) | 3·10⁻⁶ dB, unadapted and adapted |
| the unadapted estimate equals the stored one | 0.0000 dB on 7 development and 36 held-out image–σ pairs, in both kernels |
| the SURE arms improve on the unadapted model on development images | B: +0.111 dB at the chosen rate (7 cells). C: +0.061 dB on the one probe image only |

## Result

Held-out images, n = 18 per σ, paired per image. PSNR in dB; intervals are bootstrap 95 %; p is a two-sided sign-flip
test.

| σ | unadapted | A: R2R, ours | B: SURE, GainTuning recipe | C: SURE, our recipe |
|---|---:|---:|---:|---:|
| 25 | 33.513 | 33.656 (+0.143) | 33.645 (+0.132) | 33.658 (+0.145) |
| 50 | 30.800 | 30.958 (+0.158) | 30.928 (+0.128) | 30.939 (+0.139) |

| contrast | σ | mean | 95 % CI | images better | p |
|---|---|---:|---|---:|---:|
| **A − B** (primary) | 25 | **+0.011** | [+0.006, +0.016] | 15 / 18 | 7·10⁻⁴ |
| | 50 | **+0.030** | [+0.018, +0.043] | 16 / 18 | 3·10⁻⁵ |
| A − C (loss, inside our recipe) | 25 | −0.002 | [−0.007, +0.004] | 7 / 18 | 0.49 |
| | 50 | +0.019 | [+0.008, +0.031] | 13 / 18 | 0.003 |
| C − B (recipe, under SURE) | 25 | +0.013 | [+0.006, +0.019] | 16 / 18 | 0.001 |
| | 50 | +0.011 | [+0.004, +0.018] | 14 / 18 | 0.007 |

**The pre-registered rule.** "Our recipe adapts better than GainTuning's" required A − B ≥ +0.03 dB with p < 0.05 at
**both** σ. It holds at σ = 50 (+0.0302) and fails at σ = 25 (+0.011). The clause that fires is the second one: **no
evidence that our adaptation is better than prior art applied to the same prior, by a margin that matters.** The paper
therefore describes the adaptation step as GainTuning-class and claims no novelty for it.

What the numbers do and do not say:

- **A is ahead at both σ, consistently, and by very little.** 15 and 16 of 18 images, p < 10⁻³, but 0.011 and
  0.030 dB. B recovers 92 % (σ 25) and 81 % (σ 50) of A's gain; C recovers 101 % and 88 %.
- **The loss barely matters on ADM.** Swapping R2R for SURE inside our recipe changes nothing at σ = 25 and costs
  0.019 dB at σ = 50. No arm harms an image by more than 0.05 dB; B is below the unadapted model on one image, by
  0.008 dB.
- **This reverses the reading of [`../../loss_comparison`](../../loss_comparison/README.md).** On DnCNN, R2R beat a
  single-probe SURE by 0.07–0.32 dB and SURE harmed 17–75 % of the images. On ADM the same kind of SURE is within
  0.02 dB and harms none. The DnCNN result is specific to that setting (60 steps, 1,217 gains, a gray CNN) and
  does not transfer.
- **The recipe is worth about 0.01 dB under SURE**, at both σ. The parameter set (GroupNorm γ/β added) and the
  optimiser are not separated.
- **The same images gain under every arm.** Spearman correlation of per-image gains: A with B 0.98 / 0.91, A with C
  0.98 / 0.95, B with C 0.99 / 0.98 at σ = 25 / 50. This supports the reading of [`../README.md`](../README.md) that
  the gain is a property of the image, and extends it: it is not a property of the loss either.
- **What R2R keeps is cost.** One fp16 pass per crop: about 5 GPU-minutes per image and σ, 6.7 GiB. SURE as run here
  takes 15–17 minutes and 9.3 GiB, because its finite difference at ε = 1.4·10⁻⁴ σ was run in fp32. SURE in fp16 with
  a larger ε was not tried, so the factor of three is a property of this implementation, not of SURE.

## Learning-rate tuning for B (development images)

Gain over the unadapted model, dB:

| σ | image | lr 10⁻⁴ (GainTuning's) | lr 10⁻³ | lr 10⁻² | A (stored) |
|---|---|---:|---:|---:|---:|
| 25 | 8 | +0.010 | +0.031 | +0.037 | +0.057 |
| 25 | 32 | +0.027 | +0.125 | +0.235 | +0.256 |
| 25 | 56 | +0.011 | +0.051 | +0.095 | +0.101 |
| 25 | 80 | +0.010 | +0.044 | +0.074 | +0.095 |
| 50 | 8 | failed | failed (probe: +0.082) | failed | +0.079 |
| 50 | 32 | +0.027 | +0.108 | +0.201 | +0.200 |
| 50 | 56 | +0.015 | +0.054 | +0.111 | +0.102 |
| 50 | 80 | +0.008 | +0.037 | +0.024 | +0.056 |
| | **mean of 7** | +0.015 | +0.064 | **+0.111** | |

- **GainTuning's own rate would have been a straw man here:** +0.015 dB with 100 updates.
- **The chosen rate, 10⁻², is at the edge of the grid.** A larger rate was not tried, as pre-registered. B may
  therefore be under-tuned, which is one more reason not to read A − B as a win. On one cell (image 80, σ 50) 10⁻²
  is already worse than 10⁻³.

## Deviations from the pre-registration

1. **The first gate was unsound and was replaced after the probe.** It required SURE within 5 % of the true MSE. The
   probe read +23 % at σ = 50 on 8 crops and declared the arms void. That was the estimator's own sampling error:
   its fit term has standard deviation σ²·√(2/N), a fifth of the MSE at that sample size. The replacement tests ε
   and bias separately, on disjoint crops, and was checked on a linear denoiser before use (60 replicates: z mean
   0.23, sd 1.11).
2. **One of eight tuning cells was lost** (image 8, σ = 50) to an out-of-memory error: the gate left 8.8 GiB reserved
   on the first GPU. The rate was chosen on 7 cells. The choice would change only if 10⁻² were 0.33 dB worse than
   10⁻³ on the missing cell; on the same image at σ = 25 it is 0.006 dB better. The committed notebook frees that
   memory after the gate; that one line has not been rerun.
3. **Cost was underestimated threefold**, so the plan was split into two kernels with the same arms, images, seeds and
   rules, and A was not rerun on three of the four development images.
4. **C was not run on development images** beyond the probe image, so its development gate rests on one image.

## What this does not show

- GainTuning at its published budget, or with its noise-resampling and blind-spot losses.
- Any image outside Urban100, or σ = 15. On Kodak24, McMaster and the gray sets, where R2R harms, SURE was not run.
- Whether a larger learning rate closes B's remaining 0.01–0.03 dB.
- A second noise draw. All three arms use draw 0.
