# Models

The trained weights are not stored on GitHub because of their size. They are hosted on Hugging Face:

**https://huggingface.co/HF_USERNAME/skin-lesion-classification**

| File | Architecture |
|---|---|
| `best_convnext.weights.h5` | ConvNeXtTiny |
| `best_efficientnetb0.weights.h5` | EfficientNetB0 |
| `best_efficientnetb2.weights.h5` | EfficientNetB2 |

## How to use

1. Download the files from the Hugging Face page above.
2. Place them in this folder, so it looks like this:

```
outputs/models/
├── best_convnext.weights.h5
├── best_efficientnetb0.weights.h5
└── best_efficientnetb2.weights.h5
```

3. These are weight files only, so rebuild the architecture first (see `notebooks/create_all_final_models.ipynb`), then load them with `model.load_weights(...)`.
