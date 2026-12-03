"""Constants shared by the type-recognition stage.

The values are the checkpoint constants of
``models/object_station_neural/best_object_model.pt`` (v7 engineering package).
The inference stage re-reads them from the checkpoint and refuses to run if they
differ, so this module is only the writer-side copy used while building the
feature cache.
"""

CLASSES = [f"R{i:02d}" for i in range(1, 9)]
PLATFORMS = [103001, 103002, 104001, 104002]

# [DTOA placeholder, RF MHz, PW us, PA dBm]
NORM_MEAN = [37.84202313373745, 32490.290841965616, 1.157328034753966, 35.30146240023319]
NORM_SCALE = [53.71992607627549, 2724.352459267174, 0.5043202219717235, 12.828608048093274]

SEQUENCE_LENGTH = 512
FEATURE_VERSION = "object_pure_v1"
