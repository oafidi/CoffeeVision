# Augmentation checks

The augmentation API accepts RGB uint8 images, pixel xyxy boxes and one
integer class ID per box. Convert YOLO coordinates using the image width
and height before calling it.

Geometric, photometric and blur transforms run during training. Apply copy-paste
once when preparing training samples, using crops from the training split
only. Leave validation and test samples unchanged.

`cut_drinks` cuts the drinks to paste and skips those hidden by another
box. A pasted drink gets a realistic size: a caffellatte is about 0.6 times
as tall as a water bottle.

The examples are in
[05_augmentation.ipynb](../notebooks/05_augmentation.ipynb).

## Model compatibility

On a small augmented sample from `image_003`, Ultralytics 8.4.270
YOLOv9c computed a finite detection loss. Its batch uses normalized
cxcywh boxes, class IDs and batch indices.

RF-DETR 1.14.3 also computed finite losses after converting the boxes
to normalized cxcywh and labels to int64 tensors. The smoke test used
five classes, one query group and no pretrained detection checkpoint.
This checks the input format and loss calculation. It does not measure
model accuracy or run training.

## Visual check

Ten augmented training images were inspected with boxes and class IDs
drawn. The sample IDs were image_003, image_004, image_005, image_006,
image_008, image_009, image_010, image_011, image_014 and image_015.
The transformations can produce empty borders, and source annotations
can overlap. Copy-paste checks clearance against all existing boxes.
