import numpy as np
import pandas as pd
import pytest

from ai.nlp.translation import aligned, normalize, pairs, seq2seq, translate, vocabulary


def test_partitions(tmp_path):
    path = tmp_path / "text.csv"
    data = pd.DataFrame(
        {
            "arabic": ["أنا", "انا", "هو"],
            "english": ["I", "me", "he"],
            "split": ["train", "val", "test"],
            "reviewed": True,
            "rights_confirmed": True,
            "source": "fixture",
        }
    )
    data.to_csv(path, index=False)
    assert normalize("  أَنـا  ") == "انا"
    with pytest.raises(ValueError, match="Fuite"):
        aligned(path, "english")


@pytest.mark.parametrize("bi", [True, False])
def test_attention(tmp_path, bi):
    data = pd.DataFrame({"arabic": ["انا", "هو"], "english": ["I", "he"]})
    src, dst = [vocabulary(data[key], tmp_path / key) for key in data]
    x, y = pairs(data, src, dst, "english")
    model = seq2seq(len(src), len(dst), bi)
    out = model(x, training=False).numpy()
    assert out.shape == (*y.shape, len(dst))
    short = model({k: v[:, :4] for k, v in x.items()}, training=False).numpy()
    assert np.allclose(out[:, :1], short[:, :1], atol=1e-5)
    assert translate(model, src, dst, "") is None
    assert translate(model, src, dst, "انا " * 100) is None
    data.loc[2] = ["انا " * 100, "I"]
    assert pairs(data, src, dst, "english")[1].shape == y.shape


def test_split_before_fitting_and_exclude_synthetic(tmp_path):
    from ai.preprocessing.parallel import prepare_text

    path = tmp_path / "pairs.csv"
    data = pd.DataFrame(
        {
            "arabic": ["أنا", "انا", "هو", "هي", "صفر"],
            "english": ["I", "me", "he", "she", "zero"],
            "generation_mode": ["human"] * 4 + ["exploratory"],
            "reviewed": True,
            "rights_confirmed": True,
            "source": "fixture",
        }
    )
    data.to_csv(path, index=False)
    rows = prepare_text(path, "text", ["english"], tmp_path)
    assert len(rows) == 4
    assert rows.groupby("arabic").split.nunique().max() == 1
    assert set(rows.split) == {"train", "val", "test"}
