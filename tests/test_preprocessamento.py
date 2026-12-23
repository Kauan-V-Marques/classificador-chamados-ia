import pytest

from chamados.preprocessamento import normalize, normalize_many, strip_accents


def test_strip_accents():
    assert strip_accents("não é possível, ação") == "nao e possivel, acao"


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Não consigo ACESSAR o Sistema!!!", "nao consigo acessar o sistema"),
        ("vc pode ver pq n funciona?", "voce pode ver porque nao funciona"),
        ("meu pc n liga hj", "meu computador nao liga hoje"),
        ("erro na NF 12345 de 10,50", "erro na nota fiscal <num> de <num>"),
        ("mande para joao.silva@exemplo.com.br", "mande para <email>"),
        ("veja https://exemplo.com/erro?id=3 agora", "veja <url> agora"),
        ("  muitos    espaços\n\te quebras ", "muitos espacos e quebras"),
    ],
)
def test_normalize(raw, expected):
    assert normalize(raw) == expected


def test_sem_is_not_expanded():
    # "sem pressa" is a low-priority cue and must survive normalisation
    assert normalize("sem pressa") == "sem pressa"


def test_accented_and_plain_spellings_match():
    assert normalize("Impressão não sai") == normalize("impressao nao sai")


def test_stopwords_optional():
    assert normalize("a impressora do setor", remove_stopwords=True) == "impressora setor"
    assert normalize_many(["Olá", "Tchau"]) == ["ola", "tchau"]
