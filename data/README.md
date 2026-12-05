# Data

This folder is intentionally empty because the dataset is too large for GitHub.

## Dataset

The project uses **HAM10000** (Human Against Machine with 10000 training images), a collection of dermatoscopic images of common pigmented skin lesions.

**Download:** https://zenodo.org/records/17702692

The record contains:
- `HAM10000_all_images.zip` (2.8 GB): the images
- `HAM10000_metadata.csv`: the metadata for each image

Extract the images and place everything here as follows:

```
data/
├── HAM10000_metadata.csv
└── HAM10000_all_images/
    └── HAM10000_all_images/
        └── [image files]
```

## Citation

If you use this data, you must cite the original publication:

Tschandl, P., Rosendahl, C. & Kittler, H. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Sci Data* 5, 180161 (2018). https://doi.org/10.1038/sdata.2018.161

> The Zenodo page lists the license as CC BY 4.0 and states that all use remains subject to the original dataset terms. Check the original terms before any commercial use.
