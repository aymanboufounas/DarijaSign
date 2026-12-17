"""Experimental binary masks only. No pretrained weights or default deployment."""


def build(kind, size=128):
    from keras import Model
    from keras import layers as L

    if size % 16 or size < 32:
        raise ValueError("Taille multiple de 16 requise")
    inputs = L.Input((size, size, 3))

    def block(x, n):
        for _ in range(2):
            x = L.Conv2D(n, 3, padding="same", activation="relu")(x)
        return x

    x = inputs
    skips = []
    for n in (16, 32, 64, 128):
        x = block(x, n)
        skips.append(x)
        x = L.MaxPooling2D()(x)
    if kind == "unet":
        x = block(x, 256)
        for skip in reversed(skips):
            x = block(L.Concatenate()([L.UpSampling2D()(x), skip]), skip.shape[-1])
    elif kind == "deeplabv3plus":
        # Lightweight encoder with output stride 16, ASPP and low-level decoder.
        pooled = L.GlobalAveragePooling2D(keepdims=True)(x)
        branches = [
            L.UpSampling2D(size=size // 16)(L.Conv2D(64, 1, activation="relu")(pooled)),
            L.Conv2D(64, 1, activation="relu")(x),
        ]
        for dilation in (1, 2, 4):
            branches.append(
                L.SeparableConv2D(
                    64, 3, dilation_rate=dilation, padding="same", activation="relu"
                )(x)
            )
        x = L.Conv2D(64, 1, activation="relu")(L.Concatenate()(branches))
        x = L.UpSampling2D(4, interpolation="bilinear")(x)
        detail = L.Conv2D(24, 1, activation="relu")(skips[2])
        x = block(L.Concatenate()([x, detail]), 64)
        x = L.UpSampling2D(4, interpolation="bilinear")(x)
    else:
        raise ValueError("Architecture de segmentation inconnue")
    return Model(
        inputs, L.Conv2D(1, 1, activation="sigmoid", dtype="float32")(x), name=kind
    )
