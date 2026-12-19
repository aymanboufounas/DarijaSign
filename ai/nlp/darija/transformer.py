"""Transformer encoder-decoder written from scratch with Keras 3 (Vaswani et al., 2017).

Everything the course presents is implemented here rather than imported:
sinusoidal positional encoding, scaled dot-product attention, multi-head attention,
padding and look-ahead masks, residual connections, layer normalisation, the
position-wise feed-forward network, weight tying between the embedding and the
output layer, label smoothing and the warm-up learning-rate schedule.

Only ``keras.ops`` is used, so the same code runs on TensorFlow (Docker, RTX 4060)
and on JAX (tests).
"""

import math
import warnings

import keras
import numpy as np
from keras import layers, ops

from ai.nlp.darija.tokenizer import PAD

PACKAGE = "darija"
# The first decoding step attends over a single position: a softmax over size 1 is expected.
warnings.filterwarnings("ignore", message="You are using a softmax over axis -1")

NEG = -1e4  # large negative that stays finite in float16


def positional_encoding(length, depth):
    """PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(pos / 10000^(2i/d))."""
    pos = np.arange(length)[:, None]
    i = np.arange(depth)[None, :]
    angle = pos / np.power(10000.0, (2 * (i // 2)) / depth)
    pe = np.where(i % 2 == 0, np.sin(angle), np.cos(angle))
    return pe.astype("float32")


def padding_mask(ids):
    """(B, 1, 1, S): True where a key position is a real token."""
    return ops.expand_dims(ops.expand_dims(ops.not_equal(ids, PAD), 1), 1)


def look_ahead_mask(length):
    """(1, 1, T, T): position t may only attend to positions ≤ t."""
    # `ops.tril` on bool tensors fails when TensorFlow traces the training graph.
    positions = ops.arange(length)
    allowed = ops.greater_equal(ops.expand_dims(positions, 1), ops.expand_dims(positions, 0))
    return ops.expand_dims(ops.expand_dims(allowed, 0), 0)


def scaled_dot_product_attention(q, k, v, mask):
    """softmax(QKᵀ / √d_k + mask) V, computed in float32 for stability."""
    dtype = q.dtype
    q, k, v = (ops.cast(x, "float32") for x in (q, k, v))
    scores = ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) / math.sqrt(q.shape[-1])
    if mask is not None:
        scores = ops.where(mask, scores, NEG)
    weights = ops.softmax(scores, axis=-1)
    return ops.cast(ops.matmul(weights, v), dtype), weights


@keras.saving.register_keras_serializable(package=PACKAGE)
class MultiHeadAttention(layers.Layer):
    def __init__(self, d_model, heads, dropout=0.0, **kwargs):
        super().__init__(**kwargs)
        if d_model % heads:
            raise ValueError("d_model doit être divisible par le nombre de têtes")
        self.d_model, self.heads, self.rate = d_model, heads, dropout
        self.depth = d_model // heads
        self.wq = layers.Dense(d_model, name="wq")
        self.wk = layers.Dense(d_model, name="wk")
        self.wv = layers.Dense(d_model, name="wv")
        self.wo = layers.Dense(d_model, name="wo")
        self.drop = layers.Dropout(dropout)

    def _split(self, x):
        b, t = ops.shape(x)[0], ops.shape(x)[1]
        return ops.transpose(ops.reshape(x, (b, t, self.heads, self.depth)), (0, 2, 1, 3))

    def call(self, query, key, value, mask=None, training=False):
        q, k, v = self._split(self.wq(query)), self._split(self.wk(key)), self._split(self.wv(value))
        out, _ = scaled_dot_product_attention(q, k, v, mask)
        b, t = ops.shape(out)[0], ops.shape(out)[2]
        out = ops.reshape(ops.transpose(out, (0, 2, 1, 3)), (b, t, self.d_model))
        return self.drop(self.wo(out), training=training)

    def get_config(self):
        return dict(super().get_config(), d_model=self.d_model, heads=self.heads, dropout=self.rate)


@keras.saving.register_keras_serializable(package=PACKAGE)
class FeedForward(layers.Layer):
    """FFN(x) = W₂ · ReLU(W₁ x + b₁) + b₂, applied to each position."""

    def __init__(self, d_model, d_ff, dropout=0.0, **kwargs):
        super().__init__(**kwargs)
        self.d_model, self.d_ff, self.rate = d_model, d_ff, dropout
        self.inner = layers.Dense(d_ff, activation="relu")
        self.outer = layers.Dense(d_model)
        self.drop = layers.Dropout(dropout)

    def call(self, x, training=False):
        return self.drop(self.outer(self.inner(x)), training=training)

    def get_config(self):
        return dict(super().get_config(), d_model=self.d_model, d_ff=self.d_ff, dropout=self.rate)


@keras.saving.register_keras_serializable(package=PACKAGE)
class EncoderLayer(layers.Layer):
    """Pre-norm: x + SelfAttention(LN(x)), then x + FFN(LN(x))."""

    def __init__(self, d_model, heads, d_ff, dropout, **kwargs):
        super().__init__(**kwargs)
        self.cfg = dict(d_model=d_model, heads=heads, d_ff=d_ff, dropout=dropout)
        self.attn = MultiHeadAttention(d_model, heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.ln1 = layers.LayerNormalization(epsilon=1e-6)
        self.ln2 = layers.LayerNormalization(epsilon=1e-6)

    def call(self, x, mask, training=False):
        h = self.ln1(x)
        x = x + self.attn(h, h, h, mask, training=training)
        return x + self.ffn(self.ln2(x), training=training)

    def get_config(self):
        return dict(super().get_config(), **self.cfg)


@keras.saving.register_keras_serializable(package=PACKAGE)
class DecoderLayer(layers.Layer):
    """Masked self-attention, cross-attention on the encoder memory, then FFN."""

    def __init__(self, d_model, heads, d_ff, dropout, **kwargs):
        super().__init__(**kwargs)
        self.cfg = dict(d_model=d_model, heads=heads, d_ff=d_ff, dropout=dropout)
        self.self_attn = MultiHeadAttention(d_model, heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.ln1 = layers.LayerNormalization(epsilon=1e-6)
        self.ln2 = layers.LayerNormalization(epsilon=1e-6)
        self.ln3 = layers.LayerNormalization(epsilon=1e-6)

    def call(self, x, memory, self_mask, memory_mask, training=False):
        h = self.ln1(x)
        x = x + self.self_attn(h, h, h, self_mask, training=training)
        h = self.ln2(x)
        x = x + self.cross_attn(h, memory, memory, memory_mask, training=training)
        return x + self.ffn(self.ln3(x), training=training)

    def get_config(self):
        return dict(super().get_config(), **self.cfg)


@keras.saving.register_keras_serializable(package=PACKAGE)
class Transformer(keras.Model):
    def __init__(self, vocab_size, d_model=256, heads=4, layers_count=3, d_ff=1024,
                 dropout=0.1, max_len=128, **kwargs):
        super().__init__(**kwargs)
        self.cfg = dict(vocab_size=vocab_size, d_model=d_model, heads=heads,
                        layers_count=layers_count, d_ff=d_ff, dropout=dropout, max_len=max_len)
        # One embedding matrix for source, target and output projection (weight tying).
        self.embedding = layers.Embedding(vocab_size, d_model, name="shared_embedding")
        self.pe = ops.convert_to_tensor(positional_encoding(max_len, d_model))
        self.drop = layers.Dropout(dropout)
        self.encoders = [EncoderLayer(d_model, heads, d_ff, dropout, name=f"encoder_{i}") for i in range(layers_count)]
        self.decoders = [DecoderLayer(d_model, heads, d_ff, dropout, name=f"decoder_{i}") for i in range(layers_count)]
        self.enc_norm = layers.LayerNormalization(epsilon=1e-6)
        self.dec_norm = layers.LayerNormalization(epsilon=1e-6)
        self.out_bias = self.add_weight(shape=(vocab_size,), initializer="zeros", name="output_bias")

    def _embed(self, ids, training):
        x = self.embedding(ids) * math.sqrt(self.cfg["d_model"])
        x = x + ops.cast(self.pe[: ops.shape(ids)[1]], x.dtype)
        return self.drop(x, training=training)

    def encode(self, source, training=False):
        mask = padding_mask(source)
        x = self._embed(source, training)
        for layer in self.encoders:
            x = layer(x, mask, training=training)
        return self.enc_norm(x), mask

    def decode(self, target_in, memory, memory_mask, training=False):
        length = ops.shape(target_in)[1]
        self_mask = ops.logical_and(look_ahead_mask(length), padding_mask(target_in))
        x = self._embed(target_in, training)
        for layer in self.decoders:
            x = layer(x, memory, self_mask, memory_mask, training=training)
        x = ops.cast(self.dec_norm(x), "float32")
        # Tied output layer: logits = h · Eᵀ + b, kept in float32.
        weights = ops.cast(self.embedding.embeddings, "float32")
        return ops.matmul(x, ops.transpose(weights)) + ops.cast(self.out_bias, "float32")

    def call(self, inputs, training=False):
        memory, mask = self.encode(inputs["source"], training)
        return self.decode(inputs["target_in"], memory, mask, training)

    def get_config(self):
        return dict(super().get_config(), **self.cfg)

    @classmethod
    def from_config(cls, config):
        return cls(**config)


# ---------------------------------------------------------------- training objects


@keras.saving.register_keras_serializable(package=PACKAGE)
class LabelSmoothedLoss(keras.losses.Loss):
    """Cross-entropy with label smoothing ε, padding positions ignored.

    The true class gets 1 − ε, the other V − 1 classes share ε. This keeps the
    model from becoming over-confident on a small corpus.
    """

    def __init__(self, vocab_size, smoothing=0.1, **kwargs):
        kwargs.setdefault("reduction", "sum_over_batch_size")
        super().__init__(**kwargs)
        self.vocab_size, self.smoothing = vocab_size, smoothing

    def call(self, y_true, y_pred):
        y_true = ops.cast(y_true, "int32")
        logp = ops.log_softmax(ops.cast(y_pred, "float32"), axis=-1)
        confidence = 1.0 - self.smoothing
        low = self.smoothing / (self.vocab_size - 1)
        target = ops.one_hot(y_true, self.vocab_size) * (confidence - low) + low
        per_token = -ops.sum(target * logp, axis=-1)
        mask = ops.cast(ops.not_equal(y_true, PAD), "float32")
        return ops.sum(per_token * mask) / ops.maximum(ops.sum(mask), 1.0)

    def get_config(self):
        return dict(super().get_config(), vocab_size=self.vocab_size, smoothing=self.smoothing)


@keras.saving.register_keras_serializable(package=PACKAGE)
def masked_accuracy(y_true, y_pred):
    y_true = ops.cast(y_true, "int32")
    pred = ops.cast(ops.argmax(y_pred, axis=-1), "int32")
    mask = ops.not_equal(y_true, PAD)
    hits = ops.logical_and(ops.equal(pred, y_true), mask)
    return ops.sum(ops.cast(hits, "float32")) / ops.maximum(ops.sum(ops.cast(mask, "float32")), 1.0)


@keras.saving.register_keras_serializable(package=PACKAGE)
class WarmupSchedule(keras.optimizers.schedules.LearningRateSchedule):
    """lr = d_model^-0.5 · min(step^-0.5, step · warmup^-1.5)  (Noam schedule)."""

    def __init__(self, d_model, warmup=4000, scale=1.0):
        self.d_model, self.warmup, self.scale = d_model, warmup, scale

    def __call__(self, step):
        step = ops.cast(step, "float32") + 1.0
        return self.scale * (self.d_model ** -0.5) * ops.minimum(step ** -0.5, step * self.warmup ** -1.5)

    def get_config(self):
        return {"d_model": self.d_model, "warmup": self.warmup, "scale": self.scale}


def build(vocab_size, **cfg):
    model = Transformer(vocab_size, **cfg)
    model({"source": np.zeros((1, 4), "int32") + 4, "target_in": np.zeros((1, 3), "int32") + 4})
    return model


def compile_model(model, warmup=4000, smoothing=0.1):
    d_model = model.cfg["d_model"]
    model.compile(
        optimizer=keras.optimizers.Adam(WarmupSchedule(d_model, warmup), beta_1=0.9, beta_2=0.98, epsilon=1e-9, clipnorm=1.0),
        loss=LabelSmoothedLoss(model.cfg["vocab_size"], smoothing),
        metrics=[masked_accuracy],
    )
    return model
