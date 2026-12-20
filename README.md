# Hajj/Umrah Crowd Density Estimator

Author: Loay Abdelgayed - ID 220469
Built for the CSE381 Computer Vision capstone, Project 17 of 18, Tier 3

**Author: Loay Abdelgayed - ID 220469**

![Pipeline: input frame, density map, per-sector classes](docs/pipeline.png)

This project estimates how many people are in a frame of a crowded walkway and how
congested each sector of that walkway is, using classical computer vision only: a
HOG sliding window scored by a small linear SVM, plus a training-free multi-scale
Laplacian-of-Gaussian blob detector as the baseline. Detections are turned into a
Gaussian density map measured in people per square metre, the map is cut into
sectors whose ground area is computed from the perspective scale, and every sector
is labelled free, busy or congested against published walkway level-of-service
thresholds. A synthetic scene generator draws crowds with a known number of people,
so every number in the Results section can be checked against ground truth, and the
operator output is an annotated heat map plus a per-sector table.

## How it works

1. **Synthetic scene.** A 720x480 frame looks down a marble walkway. People are
   placed with uniform areal density (row probability goes as 1/ppm^2) and bunched
   toward the corridor centre, so the middle sectors are packed and the edges are
   clear. Each figure is drawn at the local perspective scale (head radius 0.095 m,
   shoulders 0.44 m, height 1.70 m plus variation), with ihram whites, abayas, a
   contact shadow, fractal floor texture, converging tile lines, depth haze, a
   vignette and sensor noise. An index map is rendered alongside the frame, so a
   head that ends up more than half hidden behind a nearer person is marked as not
   visible and excluded from the ground truth.

2. **Illumination normalisation.** The grey frame is divided by a heavily blurred
   copy of itself, which removes the vignette and the haze gradient before any
   derivative is taken.

3. **Head detection, two interchangeable detectors.**
   The default is a HOG sliding window: 4x4 px cells, 9 unsigned orientation bins,
   2x2-cell L2-normalised blocks (900 features per 24x24 window), scanned at six
   scales from 0.9x to 3.6x, scored by a linear SVM trained on synthetic head crops
   and then on its own hard negatives. The alternative is a training-free
   Laplacian-of-Gaussian scale space over five sigmas and both polarities, keeping
   only peaks that are local maxima in space and across neighbouring scales.

4. **Density map.** Each detection is projected from the head down to the ground
   plane (a head sits about 1.6 m above the feet, and that offset grows with depth,
   so the ground row is recovered by bisection) and splatted with a Gaussian kernel
   of fixed metric size, 0.35 m. Every kernel carries mass 1, so integrating the map
   over any region gives the number of people standing there, and multiplying by the
   local pixels-per-metre squared gives a true areal density in people/m^2.

5. **Sector table.** The walkway band is cut into 3 rows by 6 columns. Row
   boundaries follow equal ground depth rather than equal pixels, because a pixel
   row near the camera covers millimetres of walkway and a pixel row near the
   horizon covers a metre. Each cell reports its detection mass, its ground area in
   m^2, its density in people/m^2 and a label from the walkway level-of-service
   bands (Fruin 1971, as tabulated in FHWA-HRT-98-107): free below 0.72 p/m^2,
   busy from 0.72 to 2.17, congested above 2.17.

6. **Operator output.** A heat map in people/m^2 blended over the frame, a circle on
   every detected head, a labelled grid with the class of each sector, a legend with
   the sector counts, and a CSV of the same table.

## How to run

```bash
pip install -r requirements.txt
python crowd_density.py train --out models/hog_head_svm.npz      # ~6 s, writes 900 weights
python crowd_density.py demo --people 90 --seed 7                # one scene + sector table
python crowd_density.py sweep --levels 12,40,80,120,180,240 --seeds 3 --out outputs/sweep.csv
python crowd_density.py real --image data/real/tawaf_night.jpg \
    --camera data/real/tawaf_night_camera.json --compare log    # real photograph, both paths
python -m unittest -v test_crowd_density                         # 27 tests, ~3 s
```

`python crowd_density.py figures` rebuilds `docs/pipeline.png` and `docs/sweep.png`
from a real run, `python crowd_density.py report` re-prints the sweep table, and
`python crowd_density.py calibrate --detector hog` prints the threshold curve that
step 3 of the Results refers to. A pretrained `models/hog_head_svm.npz` ships with
the repo, so `demo` and `sweep` work without retraining. `--detector log` switches
the whole pipeline to the training-free baseline.

## Results

All numbers below were measured by running this code. Training scenes use seeds
100 to 104, the detector threshold was chosen on held-out seeds 200 to 204, and the
sweep uses seeds 300 and up, which were never used for training or for threshold
selection. Each crowd level is three scenes.

**Detector calibration (held-out, 365 people over five scenes).** The SVM score
threshold was swept and the best F1 picked: at 2.0 the detector reaches precision
0.899, recall 0.907 and F1 0.903. That is the value in `HOG_THRESH`.

**Single scene, `demo --people 90 --seed 7`.** 90 people drawn, 90 visible, 92 heads
detected, so a count error of **+2.22%**. Precision 0.924, recall 0.944, F1 0.934,
mean localisation error 0.71 px. The estimated density is 1.66 p/m^2 against a true
1.62 p/m^2 over 55.4 m^2 of walkway. Sector classes: 2 free, 11 busy, 5 congested,
with 88.9% of sector labels correct.

**Count error across crowd levels (mean of three scenes per level).**

| detector | people in frame | detected | count error | precision | recall | F1 | sector label acc |
|---|---|---|---|---|---|---|---|
| HOG + SVM | 12 | 14.0 | +16.7% | 0.876 | 1.000 | 0.929 | 0.926 |
| HOG + SVM | 40 | 40.7 | +1.7% | 0.935 | 0.950 | 0.942 | 0.796 |
| HOG + SVM | 80 | 77.0 | -3.8% | 0.948 | 0.912 | 0.930 | 0.722 |
| HOG + SVM | 120 | 116.3 | -3.1% | 0.944 | 0.914 | 0.928 | 0.833 |
| HOG + SVM | 179 | 164.0 | -8.5% | 0.949 | 0.870 | 0.908 | 0.907 |
| HOG + SVM | 240 | 220.3 | -8.1% | 0.969 | 0.885 | 0.924 | 1.000 |
| LoG blobs | 12 | 14.7 | +22.2% | 0.648 | 0.583 | 0.599 | 0.889 |
| LoG blobs | 40 | 56.7 | +41.7% | 0.537 | 0.650 | 0.588 | 0.667 |
| LoG blobs | 80 | 157.7 | +97.1% | 0.431 | 0.700 | 0.531 | 0.407 |
| LoG blobs | 120 | 240.0 | +100.0% | 0.461 | 0.731 | 0.564 | 0.556 |
| LoG blobs | 179 | 350.3 | +95.3% | 0.497 | 0.745 | 0.595 | 0.870 |
| LoG blobs | 240 | 441.3 | +84.1% | 0.554 | 0.761 | 0.641 | 1.000 |

![Count estimate and count error per crowd level](docs/sweep.png)

Mean absolute count error is **6.96%** for the HOG detector and **73.4%** for the
training-free LoG baseline.

Three things in that table are worth reading carefully.

* The +16.7% at 12 people is two spurious detections on a nearly empty frame. Small
  frames are where a per-detection error costs the most, and it is why the operator
  view shows the sector table next to the count instead of a single number.
* The HOG detector under-counts by 8% once the crowd passes about 180 people, which
  is the point where heads start to overlap and a hidden head is genuinely not
  detectable. The training-free detector does the opposite and fires on body edges
  and tile lines, roughly doubling the count.
* Sector label accuracy is 1.000 at the densest level because every sector is
  congested in both truth and prediction, so the labels agree trivially. The
  informative rows are the middle densities, where label accuracy sits between 0.72
  and 0.91.

## Results on real data

Everything in this section was measured on a real photograph, not on a synthetic
scene: `data/real/tawaf_night.jpg`, 1600x1025, the Tawaf courtyard at Masjid
al-Haram at night. The licence and source are in `CREDITS.md`. Two things about it
matter for what follows. The camera looks down at the courtyard from the arcade, so
the perspective is extreme: the near field at the bottom of the frame is roughly
2.5x the scale of the far field at the top. And the light is uneven, with bright
arcade lamps above and a much darker floor, so any pixel-level texture measure has
to be illumination-normalised before it means anything.

```bash
python crowd_density.py real --image data/real/tawaf_night.jpg \
    --camera data/real/tawaf_night_camera.json --compare log --outdir outputs/real
```

The camera model is a JSON file rather than code, because the scale has to be
measured per photograph: `data/real/tawaf_night_camera.json` records the horizon at
0.43 of the image height and the scale falling from 31.0 px/m in the near field to
12.5 px/m at the far edge of the walkway band. Those three numbers were read off the
photograph by hand, from the size of a standing person at the bottom and at the top
of the band.

### The head detector does not transfer, and that is the honest headline

| path | heads found | mean density | sectors free / busy / congested |
|---|---|---|---|
| HOG + SVM (trained on synthetic) | **327** | 0.18 p/m^2 | 18 / 0 / 0 |
| LoG blobs (training-free) | **600** | 0.31 p/m^2 | 18 / 0 / 0 |

There are several thousand people in that frame. The two detectors agree on the
sector label for 83% of sectors, and they agree on the wrong answer: every sector
reads free. A crowd of that size cannot be free by any definition, so this is a
failure, not a result, and it is reported here instead of being tuned away.

The cause is the domain gap and it is specific. The SVM was trained on heads drawn
by the scene generator: a clean ellipse, a consistent 14 to 22 px wide, a dark
outline against a light background, no occlusion, no motion blur, no shadow. In the
photograph a head is 8 to 20 px wide, frequently white on white (most pilgrims wear
white), often in shade, and half of them are behind somebody else's shoulder. The
same applies to the LoG baseline, which is why it over-fires on tile lines and
lantern edges instead of heads. The count of 327 is roughly what a detector finds
when it only catches the isolated figures at the edges of the crowd.

What would fix it: fine-tune the SVM on a few hundred hand-labelled real heads (this
is the standard approach, and the repo already separates training scenes from
held-out scenes so the split is there), or use a person detector trained on real
imagery such as a YOLO person class, and then apply the same density map and sector
table on top of it. Neither is done here, because both need labelled real data that
this project does not have.

### Second path: perspective-normalised texture density

A failed detector should not leave the operator with nothing, so the real-data path
also ships a second estimator that does not look for heads at all. It measures
texture instead, and it is built to be honest about what it is.

1. The walkway band is split into the same 3 x 6 sector grid.
2. Every cell is illumination-normalised (division by a blurred copy of itself),
   then its Canny edge fraction is measured. Edge fraction is a per-pixel quantity.
3. Each cell is converted to **people per square metre**, not people per pixel, by
   multiplying the fitted density by the cell's ground area from the camera model,
   so a near-field cell and a far-field cell are measured in the same unit.
4. The mapping from edge fraction to p/m^2 is a straight line fitted by least
   squares on four patches whose people **I counted by hand** on this photograph.

The calibration patches, their hand counts and the ground area each one covers:

| patch | where (x, y, w, h) | people I counted | ground area | p/m^2 | edge density |
|---|---|---|---|---|---|
| A | 300, 700, 140, 100 | 22 | 28.32 m^2 | 0.78 | 0.1176 |
| B | 520, 800, 140, 100 | 11 | 21.68 m^2 | 0.51 | 0.0996 |
| C | 760, 660, 140, 100 | 16 | 31.85 m^2 | 0.50 | 0.0798 |
| D | 980, 560, 140, 100 | 44 | 44.24 m^2 | 0.99 | 0.1000 |

Fitted mapping: **p/m^2 = 7.559 * edge_density - 0.055**, R^2 0.24, largest
residual 0.29 p/m^2. The fit is weak and the R^2 is reported rather than hidden:
normalising illumination over the whole frame compresses the four patches into a
narrow band of edge densities (0.080 to 0.118), so a straight line through four
points that close to each other cannot explain much variance. A calibration with
more patches, spread deliberately across the density range, is the fix. The four counts are visual counts of visible people in a
low-resolution night photograph and each is worth roughly plus or minus 30%, which
is why the fitted densities are **estimates and not ground truth**. They are the
author's own hand counts, not an independent annotation.

Applied to the whole band (18 sectors, 1849.9 m^2 of walkway):

| path | estimated people | mean density | sectors free / busy / congested |
|---|---|---|---|
| HOG + SVM | 327 | 0.18 p/m^2 | 18 / 0 / 0 |
| texture, calibrated | **1381** | 0.75 p/m^2 | 14 / 4 / 0 |

![Texture path: per-sector density from perspective-normalised texture](docs/real_texture.jpg)

That is a plausible reading of the photograph: the four busy sectors are the middle
of the far band, where the crowd is packed shoulder to shoulder, and the free
sectors are the near-field edge where people are standing apart. It is also a much
better operator signal than eighteen identical "free" labels.

The per-sector table for both paths is written to `outputs/real/sectors.csv` and
`outputs/real/texture_sectors.csv`, and every number above is in
`outputs/real/real_summary.json`.

**Where the texture path is weak, measured rather than guessed.** Per-sector density
runs 0.18 to 1.50 p/m^2 in the far band, 0.41 to 0.71 in the middle band and 0.54 to
0.66 in the near band. The near and middle bands now agree with each other, which is
what the perspective normalisation is for: before the scale correction the near
field read about twice as dense as the middle field for the same visual crowd. The
far band is where the remaining spread lives, and two things drive it. Canny edge
fraction saturates: once people overlap, the gaps between them fill in and extra
people stop adding edges. And the far band holds the darkest, most compressed part of
the image, where the crowd texture is close to the sensor noise floor. The fix would
be to resample every cell to a fixed physical scale (say 20 px/m) before measuring
texture, so a person is the same number of pixels everywhere in the frame, and to
calibrate on more than four patches; neither is implemented here.

![Head detector on the same photograph](docs/real_crowd.jpg)

## Limitations

* **The data is synthetic.** Every number above comes from a renderer written for
  this project, and the SVM is trained on crops from that same renderer. The counts
  are an upper bound on what this code would do on real Hajj or Umrah video, where
  clothing texture, harsh sun, motion blur and true 3D occlusion all appear. The
  honest next step is to train and test on a real annotated crowd dataset.
* The figures are flat coloured silhouettes. They reproduce perspective, overlap and
  clutter, but not the appearance variation of real people.
* The head-to-ground projection assumes a 1.70 m person. A crowd of children or of
  seated pilgrims would bias the sector attribution.
* The density thresholds are the published walkway level-of-service bands, not
  thresholds validated against real incident data.
* The grid is fixed in the image and there is no tracking between frames, so nothing
  here measures flow, direction or the growth of a crush.
* **What a learned crowd-counting model would add.** A density-regression network
  such as CSRNet or MCNN is trained end to end on real annotated crowds and predicts
  the density map directly, so it does not need to resolve individual heads at all
  and it degrades far more gracefully under heavy occlusion and large scale changes.
  That is where a production system should end up. What this pipeline still offers
  against such a model: it runs on a CPU in about a second per frame with no GPU, no
  pretrained weights and no external dataset, it ships its own training data and
  tests, and it produces per-head locations and a per-sector table an operator can
  audit, which a regression network does not give you for free.

## Project layout

```
crowd_density.py          the whole pipeline and CLI (scene, detectors, density, grid, figures)
test_crowd_density.py     22 property tests, each builds its own synthetic input
models/hog_head_svm.npz   pretrained 900-weight head model (rebuilt by `train`)
docs/pipeline.png         input -> density map -> per-sector result, from a real run
docs/sweep.png            count estimate and count error per crowd level, from the sweep
```

## License

MIT. See [LICENSE](LICENSE). Copyright (c) 2026 Loay Abdelgayed.
