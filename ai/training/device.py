"""Fail closed for training. No cloud providers, paid resources or CPU fallback."""

import subprocess


def inventory():
    try:
        result = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=4,
        )
        return [
            {
                "name": name,
                "used": int(used) if used.isdigit() else None,
                "total": int(total) if total.isdigit() else None,
                "utilization": int(util) if util.isdigit() else None,
            }
            for name, used, total, util in (
                line.split(", ") for line in result.splitlines()
            )
        ]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def configure():
    import keras
    import tensorflow as tf

    devices = tf.config.list_physical_devices("GPU")
    selected = next(
        (
            gpu
            for gpu in devices
            if "RTX 4060"
            in tf.config.experimental.get_device_details(gpu).get("device_name", "")
        ),
        None,
    )
    if selected is None:
        raise RuntimeError(
            "RTX 4060 locale non détectée par TensorFlow. Entraînement bloqué."
        )
    tf.config.set_visible_devices([selected], "GPU")
    tf.config.experimental.set_memory_growth(selected, True)
    keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    keras.mixed_precision.set_global_policy("mixed_float16")
    with tf.device("/GPU:0"):
        result = tf.matmul(tf.ones((128, 128)), tf.ones((128, 128)))
    if "GPU:0" not in result.device or result.numpy()[0, 0] != 128:
        raise RuntimeError("Calcul CUDA non vérifié")
    print(
        tf.__version__,
        inventory(),
        result.device,
        keras.mixed_precision.global_policy(),
    )


if __name__ == "__main__":
    configure()
