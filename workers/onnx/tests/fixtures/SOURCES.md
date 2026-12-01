# Test fixture sources

| File | Source | License |
|---|---|---|
| `ocr-page.png`, `ocr-rotated.png`, `matte-disc.png` | Rendered by `make_fixtures.py` with Liberation Sans | Synthetic; font SIL OFL 1.1 |
| `ocr-page.txt` | Ground truth written by `make_fixtures.py` | MIT (this repository) |
| `photo-dog-cat.jpg` | [Dog and cat, Arco, Madeira](https://commons.wikimedia.org/wiki/File:Dog_and_cat,_Arco,_Madeira.jpg) by Gerda Arendt, downscaled to 480 px | CC0 1.0 |
| `photo-tabby.jpg` | [Tabby cat with blue eyes](https://commons.wikimedia.org/wiki/File:Tabby_cat_with_blue_eyes-3336579.jpg) (Pixabay 3336579), downscaled to 480 px | CC0 1.0 |
| `embed-reference.json` | Token ids and vectors from Hugging Face `tokenizers` 0.23.3 and ONNX Runtime 1.29.0 (Python) on the pinned bge-small-en-v1.5 files | Derived from MIT model |
