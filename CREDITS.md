# Credits

## Real photograph used for the real-data demo

**File:** `data/real/tawaf_night.jpg`

- **Title:** Masjid al-Haram, Tawaf 20092012 1130PM (8008466944)
- **Author:** Basheer Olakara
- **Licence:** CC BY 2.0 (Creative Commons Attribution 2.0 Generic)
- **Source:** https://commons.wikimedia.org/wiki/File:Masjid_al-Haram,_Tawaf_20092012_1130PM_(8008466944).jpg
- **Licence text:** https://creativecommons.org/licenses/by/2.0/
- **What I changed:** downloaded the 1920x1440 original through Wikimedia's
  `Special:FilePath` endpoint, cropped the black letterbox bars off the top and
  bottom (keeping rows 60 to 1290 of 1440), and resized to 1600x1025 at JPEG quality
  88 so the repo stays small. No other retouching: no colour correction, no
  sharpening, no removal or addition of people. The photograph is unchanged in
  content.

The camera model in `data/real/tawaf_night_camera.json` and the four patch counts in
`data/real/texture_calibration.json` are my own measurements on this photograph, not
part of the original image.

## Synthetic data

All synthetic scenes are generated at runtime by `make_crowd_scene` in
`crowd_density.py`. No third-party images, fonts or datasets are used, and nothing
in the repo is derived from a source that is not listed above.

## Code and models

Written from scratch for this project using OpenCV and NumPy. The HOG descriptor is
OpenCV's `cv2.HOGDescriptor`; the classifier is a linear SVM trained by this repo's
own `train` subcommand on scenes this repo generates. No pretrained weights are
downloaded or redistributed.
