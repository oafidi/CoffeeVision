# SqueezeNet image features

`squeezenet1.1-7.onnx` is the ImageNet pretrained SqueezeNet 1.1 model
from [ONNX Model Zoo](https://github.com/onnx/models/tree/main/validated/vision/classification/squeezenet).
The model is distributed under Apache 2.0. The source model is
[squeezenet1.1-7.onnx](https://github.com/onnx/models/blob/main/validated/vision/classification/squeezenet/model/squeezenet1.1-7.onnx).

SHA256: `1eeff551a67ae8d565ca33b572fc4b66e3ef357b0eb2863bb9ff47a918cc4088`

The finder extracts the final fire module features, averages across spatial
positions, and compares normalized vectors by cosine similarity. Notebook 03
fits the threshold on the labelled pairs and estimates performance using
grouped cross validation.
