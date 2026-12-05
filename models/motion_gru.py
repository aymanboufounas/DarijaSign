from vision.features import FEATURE_DIM


def build(config, classes):
    from keras import Sequential, layers

    return Sequential([
        layers.Input((config["sequence_length"], FEATURE_DIM)),
        layers.Masking(mask_value=0.0),
        layers.Bidirectional(layers.GRU(64, return_sequences=True)),
        layers.GRU(32),
        layers.Dense(64, activation="relu"),
        layers.Dropout(.30),
        layers.Dense(classes, activation="softmax"),
    ])
