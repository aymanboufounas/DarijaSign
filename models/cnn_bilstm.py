def build(config, classes, temporal=True):
    from keras import Sequential, layers

    model = Sequential([layers.Input((config["sequence_length"], config["image_size"], config["image_size"], 3))])
    for channels in (16, 32, 64):
        for layer in (layers.Conv2D(channels, 3, padding="same", use_bias=False),
                      layers.BatchNormalization(), layers.ReLU(), layers.MaxPooling2D()):
            model.add(layers.TimeDistributed(layer))
    model.add(layers.TimeDistributed(layers.GlobalAveragePooling2D()))
    if temporal:
        model.add(layers.Bidirectional(layers.LSTM(128, return_sequences=True)))
        model.add(layers.LSTM(64))
    else:
        model.add(layers.GlobalAveragePooling1D())
    model.add(layers.Dense(128, activation="relu"))
    model.add(layers.Dropout(.35))
    model.add(layers.Dense(classes, activation="softmax"))
    return model
