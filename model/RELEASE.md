The model for photo-tagger. `get-model.sh` downloads and checks it.

This is RAM++ (`ram_plus_swin_large_14m`) by the authors of [Recognize Anything](https://github.com/xinyu1205/recognize-anything), under the Apache License 2.0 (`LICENSE`). Changes: converted to ONNX, with the tag descriptions' embeddings computed in advance and 8-bit weights. `model/make.sh` in this repository made it from the authors' file.
