"""English → Darija: offline tests on a small DODa-shaped fixture.

No download, no GPU. Model tests use tiny configurations: they check shapes,
masks, saving and decoding, not translation quality.
"""

import json
import os

import numpy as np
import pandas as pd
import pytest

from ai.nlp.darija import corpus, normalize as nz

PAIRS = [
    ("How are you?", "كيداير؟", "kidayr?"),
    ("How are you?", "لاباس عليك؟", "labas 3lik?"),
    ("I want to drink coffee.", "بغيت نشرب قهوة.", "bghit nchrb qhwa."),
    ("Where is the station?", "فين كاينة المحطة؟", "fin kayna lm7atta?"),
    ("My brother works in Nador.", "خويا خدام فالناظور.", "khouya khddam fnnador."),
    ("I don't understand.", "ما فهمتش.", "ma fhmtch."),
    ("Thank you very much.", "شكرا بزاف.", "chokran bzaf."),
    ("See you tomorrow.", "نتشوفو غدا.", "ntchofo ghda."),
    ("The weather is hot today.", "الجو سخون اليوم.", "ljaw skhoun lyoum."),
    ("Close the door please.", "سد الباب عافاك.", "sedd lbab 3afak."),
    ("I am hungry.", "أنا جيعان.", "ana ji3an."),
    ("Where do you live?", "فين ساكن؟", "fin saken?"),
]


def doda_folder(tmp_path, extra=()):
    raw = tmp_path / "raw"
    folder = raw / "doda" / "fixture"
    (folder / "sentences").mkdir(parents=True)
    rows = list(PAIRS) + [(f"Sentence number {i} is here.", f"الجملة رقم {i} هنا.", f"ljomla raqm {i} hna.") for i in range(60)]
    rows += list(extra)
    pd.DataFrame(rows, columns=["eng", "darija_ar", "darija"])[["darija", "eng", "darija_ar"]].to_csv(
        folder / "sentences" / "sentences.csv", index=False)
    (folder / "source.json").write_text(json.dumps({"source": "doda", "files": {}}), encoding="utf8")
    return raw


@pytest.fixture
def built(tmp_path):
    bad = [
        ("", "كلمة", "kelma"),                                   # english_empty
        ("Hello there.", "hello", "salam"),                      # arabic_column_not_arabic
        ("Good night.", "تصبح على خير", "تصبح على خير"),           # latin_column_not_latin
        ("one two three four five six seven eight nine", "واحد", "wa7ed"),  # length_ratio
    ]
    raw = doda_folder(tmp_path, bad + [PAIRS[2]])               # + an exact duplicate
    out = tmp_path / "processed"
    corpus.build(raw=raw, out=out, lexicon=False, doda10k=False)
    return out


# ------------------------------------------------------------------ normalization

def test_cleaning_keeps_meaning_and_unifies_punctuation():
    assert nz.clean_english("  Hello ,   World !! ") == "Hello, World!!"
    assert nz.clean_arabic("كيـــداير ?") == "كيداير؟"
    assert nz.clean_arabic("مَرْحَبا") == "مرحبا"
    assert nz.clean_latin("  Kidayr  ?") == "kidayr?"


def test_folding_merges_arabizi_spellings_only_for_scoring():
    assert nz.fold_latin("chokran bzaaf") == nz.fold_latin("shokran bzaf")
    assert nz.fold_latin("khouya") == nz.fold_latin("5uya")
    assert nz.fold_latin("bzaf") != nz.fold_latin("chwiya")
    assert nz.clean_latin("bzaaf") == "bzaaf"  # cleaning never folds


def test_script_detection():
    assert nz.is_arabic_script("واش نتا مغربي؟")
    assert not nz.is_arabic_script("wach nta maghribi?")
    assert nz.is_latin_script("wach nta maghribi?")


# ------------------------------------------------------------------ corpus

def test_build_rejects_with_a_reason_and_reports(built):
    rejected = pd.read_csv(built / "rejected.csv", dtype=str, keep_default_na=False)
    reasons = set(rejected.reason)
    assert {"english_empty", "arabic_column_not_arabic", "latin_column_not_latin",
            "length_ratio", "duplicate"} <= reasons
    report = json.loads((built / "report.json").read_text(encoding="utf8"))
    assert report["rejected"]["duplicate"] == 1
    assert (built / "report.md").read_text(encoding="utf8").strip()


def test_splits_have_no_leak_on_any_column(built):
    data = corpus.load(built)
    corpus.check_no_leak(data)
    assert set(data.split) <= {"train", "val", "test"}
    for col, key in (("en", nz.key_english), ("arab", nz.key_arabic), ("latn", nz.key_latin)):
        seen = data.groupby(data[col].map(key)).split.nunique()
        assert (seen[seen.index != ""] == 1).all(), col
    # Two translations of the same English stay together (multi-reference).
    how = data[data.en.map(nz.key_english).eq(nz.key_english("How are you?"))]
    assert len(how) == 2 and how.split.nunique() == 1


def test_check_no_leak_detects_a_shared_sentence(built):
    data = corpus.load(built).copy()
    row = data[data.split.eq("train")].iloc[[0]].assign(split="test")
    with pytest.raises(ValueError):
        corpus.check_no_leak(pd.concat([data, row]))


def test_build_without_doda_stops_clearly(tmp_path):
    with pytest.raises(ValueError, match="prepare"):
        corpus.build(raw=tmp_path / "empty", out=tmp_path / "out")


# ------------------------------------------------------------------ tokenizer

@pytest.fixture
def spm(built, tmp_path):
    from ai.nlp.darija import tokenizer
    data = corpus.load(built)
    texts = list(data.en) + list(data.arab) + list(data.latn)
    return tokenizer.train(texts, tmp_path / "spm.model", vocab_size=200)


def test_tokenizer_round_trip_and_script_tags(spm):
    from ai.nlp.darija import tokenizer as tk
    src = tk.encode_source(spm, "how are you?", "arab", 32)
    assert src[0] == spm.piece_to_id("<2arab>") and src[-1] == tk.EOS
    assert tk.encode_source(spm, "how are you?", "latn", 32)[0] == spm.piece_to_id("<2latn>")
    tgt = tk.encode_target(spm, "كيداير؟", 32)
    assert tgt[0] == tk.BOS and tgt[-1] == tk.EOS
    assert tk.decode(spm, tgt + [tk.PAD, 7, 8]) == "كيداير؟"   # stops at EOS


# ------------------------------------------------------------------ Transformer

keras = pytest.importorskip("keras")


@pytest.fixture
def tiny(spm):
    from ai.nlp.darija import transformer
    model = transformer.build(spm.get_piece_size(), d_model=16, heads=2, layers_count=1, d_ff=32, max_len=32)
    transformer.compile_model(model, warmup=10)
    return model


def test_masks():
    from ai.nlp.darija.transformer import look_ahead_mask, padding_mask
    causal = keras.ops.convert_to_numpy(look_ahead_mask(4))[0, 0]
    assert (causal == np.tril(np.ones((4, 4), bool))).all()
    pad = keras.ops.convert_to_numpy(padding_mask(np.array([[4, 5, 0]])))
    assert pad.shape == (1, 1, 1, 3) and pad[0, 0, 0].tolist() == [True, True, False]


def test_attention_ignores_masked_positions():
    from ai.nlp.darija.transformer import scaled_dot_product_attention
    q = np.random.rand(1, 1, 2, 4).astype("float32")
    k = np.random.rand(1, 1, 3, 4).astype("float32")
    v = np.random.rand(1, 1, 3, 4).astype("float32")
    mask = np.array([True, True, False]).reshape(1, 1, 1, 3)
    _, w = scaled_dot_product_attention(q, k, v, mask)
    w = keras.ops.convert_to_numpy(w)
    assert np.allclose(w.sum(-1), 1) and np.allclose(w[..., 2], 0, atol=1e-4)


def test_causal_decoder_does_not_see_the_future(tiny):
    src = np.array([[5, 6, 7, 3]], "int32")
    a = np.array([[2, 10, 11, 12]], "int32")
    b = np.array([[2, 10, 11, 40]], "int32")      # only the last token differs
    la = keras.ops.convert_to_numpy(tiny({"source": src, "target_in": a}))
    lb = keras.ops.convert_to_numpy(tiny({"source": src, "target_in": b}))
    assert la.shape == (1, 4, tiny.cfg["vocab_size"])
    assert np.allclose(la[:, :3], lb[:, :3], atol=1e-5)


def test_label_smoothed_loss_ignores_padding():
    from ai.nlp.darija.transformer import LabelSmoothedLoss
    loss = LabelSmoothedLoss(10, 0.1)
    logits = np.random.rand(1, 3, 10).astype("float32")
    y = np.array([[4, 5, 0]])
    y_short = np.array([[4, 5]])
    full = float(keras.ops.convert_to_numpy(loss(y, logits)))
    short = float(keras.ops.convert_to_numpy(loss(y_short, logits[:, :2])))
    assert np.isclose(full, short, atol=1e-5)


def test_train_step_save_load_and_decode(tiny, spm, tmp_path):
    from ai.nlp.darija import decoding, scratch
    src = np.array([[5, 6, 7, 3, 0, 0]] * 4, "int32")
    tin = np.array([[2, 8, 9, 0]] * 4, "int32")
    tout = np.array([[8, 9, 3, 0]] * 4, "int32")
    first = tiny.train_on_batch({"source": src, "target_in": tin}, tout)
    path = tmp_path / "model.keras"
    tiny.save(path)
    again = keras.models.load_model(path)
    x = {"source": src[:1], "target_in": tin[:1]}
    assert np.allclose(keras.ops.convert_to_numpy(tiny(x)), keras.ops.convert_to_numpy(again(x)), atol=1e-5)
    assert np.isfinite(np.ravel(first)).all()
    for script in ("arab", "latn"):
        g = decoding.greedy(again, spm, ["how are you?", "thank you"], script, max_len=8)
        b = decoding.beam(again, spm, ["how are you?", "thank you"], script, beam_size=2, max_len=8)
        assert len(g) == len(b) == 2 and all(isinstance(t, str) for t in g + b)
    assert scratch.sha256(path)


# ------------------------------------------------------------------ evaluation

def test_scores_use_every_reference_and_fold_spellings():
    from ai.nlp.darija.evaluate import score
    refs = [["kidayr?", "labas 3lik?"], ["chokran bzaf."]]
    perfect = score(["labas 3lik?", "chokran bzaf."], refs, "latn")
    assert perfect["raw"]["chrf"] == 100
    variant = score(["labas 3lik?", "shokran bzaaf."], refs, "latn")
    assert variant["raw"]["chrf"] < 100 and variant["folded"]["chrf"] == 100
    assert score(["", "x"], refs, "latn")["empty_outputs"] == 1


def test_references_group_by_english(built):
    from ai.nlp.darija.evaluate import references
    data = pd.DataFrame({"en": ["How are you?", "how are you ?", "Thanks."],
                         "arab": ["كيداير؟", "لاباس؟", "شكرا."], "latn": ["kidayr?", "labas?", "chokran."]})
    sources, refs = references(data, "arab")
    assert len(sources) == 2 and sorted(len(r) for r in refs) == [1, 2]


