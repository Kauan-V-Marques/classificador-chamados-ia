import re

from chamados.gerador import CATEGORIES, PRIORITIES, generate_dataset, main


def test_deterministic_for_seed():
    a = generate_dataset(200, seed=3)
    b = generate_dataset(200, seed=3)
    c = generate_dataset(200, seed=4)
    assert a.equals(b)
    assert not a.equals(c)


def test_schema_and_labels():
    df = generate_dataset(1500, seed=1)
    assert list(df.columns) == ["id", "texto", "categoria", "prioridade"]
    assert set(df.categoria) == set(CATEGORIES)
    assert set(df.prioridade) == set(PRIORITIES)
    shares = df.categoria.value_counts(normalize=True)
    assert shares.min() > 0.10 and shares.max() < 0.20  # roughly balanced across 7 classes
    assert df.id.is_unique


def test_text_variability():
    df = generate_dataset(1500, seed=1)
    texts = df.texto
    assert texts.nunique() / len(texts) > 0.9
    assert texts.str.isupper().mean() > 0.02  # shouting
    assert texts.str.contains(r"\b(?:vc|pq|n|td|obg|hj|pc|msg|q)\b").mean() > 0.05  # abbreviations
    no_accents = ~texts.str.contains("[áéíóúâêôãõç]", flags=re.IGNORECASE)
    assert no_accents.mean() > 0.2


def test_noise_zero_is_cleaner():
    noisy = generate_dataset(800, seed=2, noise=1.0).texto
    clean = generate_dataset(800, seed=2, noise=0.0).texto
    abbrev = r"\b(?:vc|pq|td|hj|msgs?)\b"
    assert clean.str.contains(abbrev).sum() == 0
    assert noisy.str.contains(abbrev).sum() > 0


def test_cli_writes_csv(tmp_path, capsys):
    out = tmp_path / "d.csv"
    main(["--n", "50", "--seed", "1", "--out", str(out)])
    assert out.exists() and "50 tickets" in capsys.readouterr().out
