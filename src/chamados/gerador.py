"""Synthetic generator of Portuguese IT support tickets with category and priority.

Everything here is invented: no real ticket, company or person is used. The
generator deliberately adds the messiness of real help-desk text so that the
classification problem is not trivial:

* many templates and synonyms per category, plus vague tickets that only
  mention a generic "sistema";
* tickets that mention a second category's vocabulary (cross-topic noise);
* typos (swapped, dropped or doubled letters), chat abbreviations
  (``vc``, ``pq``, ``n``, ``msg``...), missing accents, random casing;
* priority cues (impact / urgency) that are present only most of the time;
* a small share of flipped labels, imitating annotation disagreement.
"""

from __future__ import annotations

import argparse
import random
import unicodedata
from pathlib import Path

import pandas as pd

CATEGORIES = ["acesso", "email", "rede", "hardware", "impressora", "software", "financeiro"]
PRIORITIES = ["baixa", "media", "alta", "critica"]

_CORE: dict[str, list[str]] = {
    "acesso": [
        "não consigo entrar no {sistema}, diz que a senha está incorreta",
        "minha senha expirou e não consigo redefinir",
        "meu usuário foi bloqueado depois de várias tentativas de login",
        "preciso de acesso à pasta {pasta} na rede",
        "solicito liberação de acesso ao {sistema} para o novo colaborador",
        "o autenticador de dois fatores não está mandando o código",
        "esqueci minha senha do {sistema}",
        "aparece acesso negado quando tento abrir o {sistema}",
        "preciso redefinir a senha do computador",
        "meu login não funciona desde a troca de senha",
        "perdi o acesso ao {sistema} depois que mudei de setor",
        "conta desativada, preciso reativar meu usuário",
    ],
    "email": [
        "o outlook não está recebendo emails desde {quando}",
        "minha caixa de entrada está cheia e não consigo enviar mensagens",
        "emails estão indo para a pasta de spam",
        "não consigo anexar arquivos no email",
        "preciso criar uma lista de distribuição para o setor {setor}",
        "recebi um email suspeito pedindo meus dados, é phishing?",
        "a assinatura de email sumiu",
        "o email volta com erro de entrega para clientes externos",
        "não sincroniza o email no celular",
        "o calendário do outlook não mostra as reuniões",
        "a caixa compartilhada do {setor} não aparece no outlook",
        "mensagens enviadas ficam presas na caixa de saída",
    ],
    "rede": [
        "a internet está muito lenta {local}",
        "o wifi cai toda hora {local}",
        "não consigo conectar na vpn de casa",
        "sem conexão com a rede no {local2}",
        "o cabo de rede da minha mesa não funciona",
        "a vpn conecta mas não acessa os sistemas internos",
        "sites estão demorando muito para carregar",
        "o ponto de rede da sala de reunião está sem sinal",
        "a rede wifi de visitantes não está funcionando",
        "perda de pacotes e quedas na conexão desde {quando}",
        "não pega a rede corporativa no notebook",
        "videoconferência travando por causa da internet",
    ],
    "hardware": [
        "meu notebook não liga",
        "o monitor está piscando e com listras",
        "o teclado parou de funcionar",
        "o mouse sem fio não responde",
        "o computador está superaquecendo e desligando sozinho",
        "a bateria do notebook não carrega",
        "preciso de um segundo monitor para a minha estação",
        "o headset não é reconhecido pelo computador",
        "a tela do notebook quebrou",
        "o computador faz um barulho estranho e está muito lento",
        "a webcam não funciona nas chamadas",
        "a dockstation não reconhece o carregador",
    ],
    "impressora": [
        "a impressora do {setor} não imprime",
        "papel atolado na impressora do {local2}",
        "a impressora está imprimindo tudo borrado",
        "acabou o toner da impressora",
        "não consigo adicionar a impressora de rede no meu computador",
        "o scanner da multifuncional não envia para o email",
        "documentos ficam parados na fila de impressão",
        "a impressora aparece offline",
        "impressão saindo em branco",
        "preciso instalar o driver da impressora nova",
        "a multifuncional não digitaliza em pdf",
        "a impressora imprime páginas com caracteres estranhos",
    ],
    "software": [
        "o {sistema} trava quando gero o relatório",
        "preciso instalar o {programa} no meu computador",
        "o excel fecha sozinho ao abrir planilhas grandes",
        "erro ao atualizar o {programa}",
        "a licença do {programa} expirou",
        "o {sistema} mostra erro de conexão com o banco de dados",
        "o teams não abre depois da atualização",
        "o navegador não carrega o {sistema}",
        "preciso de uma versão mais nova do {programa}",
        "tela azul ao abrir o {programa}",
        "o {sistema} está muito lento para salvar pedidos",
        "a macro da planilha parou de funcionar",
    ],
    "financeiro": [
        "o boleto do fornecedor veio com valor errado",
        "preciso de segunda via da nota fiscal",
        "meu reembolso de despesas ainda não caiu",
        "erro ao lançar a nota fiscal no {sistema}",
        "solicito estorno de uma cobrança duplicada",
        "o adiantamento de viagem não foi aprovado",
        "a fatura do cartão corporativo está com lançamentos que não reconheço",
        "dúvida sobre o centro de custo para lançar a compra",
        "o pagamento ao fornecedor está atrasado",
        "preciso cancelar uma nota fiscal emitida errada",
        "o relatório de despesas foi recusado sem motivo",
        "a conciliação bancária não bate com o extrato",
    ],
}

# Vague tickets: the category is only implied by a weak hint
_VAGUE: dict[str, list[str]] = {
    "acesso": ["não consigo entrar", "travado na tela de login", "sem acesso"],
    "email": ["não chega nada pra mim", "minhas mensagens sumiram"],
    "rede": ["está tudo sem conexão", "nada carrega"],
    "hardware": ["meu computador morreu", "equipamento com defeito"],
    "impressora": ["não sai a impressão", "a impressão não funciona"],
    "software": ["o sistema deu erro", "o programa não abre"],
    "financeiro": ["problema com pagamento", "valor errado no sistema"],
}

_SLOTS = {
    "sistema": ["ERP", "sistema de pedidos", "portal do RH", "CRM", "sistema de estoque", "sistema financeiro", "SAP"],
    "programa": ["AutoCAD", "Power BI", "Office", "Adobe Reader", "Python", "SolidWorks", "antivírus"],
    "pasta": ["financeiro", "projetos", "engenharia", "qualidade", "compras"],
    "setor": ["financeiro", "comercial", "RH", "compras", "logística", "engenharia", "qualidade"],
    "local": ["no escritório", "no segundo andar", "na filial", "em casa", "na sala de reuniões", ""],
    "local2": ["segundo andar", "almoxarifado", "recepção", "galpão", "laboratório"],
    "quando": ["ontem", "hoje cedo", "segunda-feira", "a última atualização", "a semana passada"],
}

_PRIORITY_CUES = {
    "critica": [
        "o setor inteiro está parado",
        "a produção está parada",
        "todos os usuários foram afetados",
        "sistema fora do ar para toda a empresa",
        "estamos perdendo vendas",
        "clientes não conseguem ser atendidos",
        "risco de perda de dados",
        "fechamento do mês trava sem isso",
    ],
    "alta": [
        "urgente",
        "preciso resolver hoje",
        "tenho uma reunião com cliente em uma hora",
        "não consigo trabalhar",
        "está impedindo meu trabalho",
        "prazo vence hoje",
        "meu gestor está cobrando",
    ],
    "media": [
        "está atrapalhando o trabalho",
        "se possível ainda esta semana",
        "consigo contornar por enquanto",
        "acontece algumas vezes por dia",
    ],
    "baixa": [
        "sem pressa",
        "quando puder",
        "é só uma dúvida",
        "não é urgente",
        "pode ser na próxima semana",
        "apenas uma sugestão de melhoria",
    ],
}

_PRIORITY_WEIGHTS = {  # per category: baixa, media, alta, critica
    "acesso": [0.20, 0.40, 0.30, 0.10],
    "email": [0.25, 0.40, 0.25, 0.10],
    "rede": [0.15, 0.35, 0.30, 0.20],
    "hardware": [0.20, 0.40, 0.30, 0.10],
    "impressora": [0.35, 0.40, 0.20, 0.05],
    "software": [0.20, 0.40, 0.25, 0.15],
    "financeiro": [0.25, 0.40, 0.25, 0.10],
}

_GREETINGS = ["", "", "bom dia,", "boa tarde!", "olá equipe de TI,", "oi,", "prezados,", "bom dia pessoal"]
_CLOSINGS = ["", "", "obrigado", "obrigada!", "aguardo retorno", "att", "valeu", "desde já agradeço", "obg"]

_ABBREV = {
    "você": "vc",
    "porque": "pq",
    "por que": "pq",
    "também": "tb",
    "mensagem": "msg",
    "mensagens": "msgs",
    "não": "n",
    "que": "q",
    "obrigado": "obg",
    "por favor": "pfv",
    "computador": "pc",
    "hoje": "hj",
    "tudo": "td",
}


def _strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def _typo(word: str, rng: random.Random) -> str:
    if len(word) < 4:
        return word
    i = rng.randrange(1, len(word) - 1)
    kind = rng.random()
    if kind < 0.4:  # swap
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    if kind < 0.7:  # drop
        return word[:i] + word[i + 1 :]
    return word[:i] + word[i] + word[i:]  # double


def _messy(text: str, rng: random.Random, level: float) -> str:
    """Apply abbreviations, typos, accent loss and casing noise."""
    if rng.random() < 0.5 * level:
        for full, short in _ABBREV.items():
            if rng.random() < 0.6:
                text = text.replace(f" {full} ", f" {short} ")
                if text.startswith(full + " "):
                    text = short + text[len(full) :]
    words = text.split(" ")
    words = [_typo(w, rng) if rng.random() < 0.06 * level else w for w in words]
    text = " ".join(words)
    if rng.random() < 0.35 * level:
        text = _strip_accents(text)
    r = rng.random()
    if r < 0.08:
        text = text.upper()
    elif r < 0.45:
        text = text.capitalize()
    if rng.random() < 0.3:
        text = text.rstrip(".") + rng.choice(["", ".", "!!", "...", " ?"])
    return text


def _fill(template: str, rng: random.Random) -> str:
    out = template
    for slot, values in _SLOTS.items():
        while "{" + slot + "}" in out:
            out = out.replace("{" + slot + "}", rng.choice(values), 1)
    return " ".join(out.split())


def generate_ticket(rng: random.Random, noise: float = 1.0) -> dict:
    """Generate one ticket ``{"texto", "categoria", "prioridade"}``."""
    cat = rng.choice(CATEGORIES)
    prio = rng.choices(PRIORITIES, weights=_PRIORITY_WEIGHTS[cat])[0]
    parts = []
    if rng.random() < 0.12 * noise:
        parts.append(rng.choice(_VAGUE[cat]))
    else:
        parts.append(_fill(rng.choice(_CORE[cat]), rng))
    if rng.random() < 0.15 * noise:  # cross-topic mention (e.g. VPN while reporting a printer)
        other = rng.choice([c for c in CATEGORIES if c != cat])
        parts.append(
            rng.choice(["e também", "além disso", "antes disso", "mas"]) + " " + _fill(rng.choice(_VAGUE[other]), rng)
        )
    if rng.random() < 0.75:  # the cue for the true priority shows up most of the time
        parts.append(rng.choice(_PRIORITY_CUES[prio]))
    elif rng.random() < 0.15 * noise:  # sometimes a misleading cue
        parts.append(rng.choice(_PRIORITY_CUES[rng.choice(PRIORITIES)]))
    body = ", ".join(parts)
    greet, close = rng.choice(_GREETINGS), rng.choice(_CLOSINGS)
    text = " ".join(x for x in [greet, body, close] if x)
    text = _messy(text, rng, noise)
    if rng.random() < 0.03 * noise:  # annotation disagreement
        cat = rng.choice(CATEGORIES)
    if rng.random() < 0.05 * noise:
        prio = rng.choice(PRIORITIES)
    return {"texto": text, "categoria": cat, "prioridade": prio}


def generate_dataset(n: int = 3000, seed: int = 42, noise: float = 1.0) -> pd.DataFrame:
    """Generate ``n`` labelled tickets, reproducible for a given ``seed``."""
    rng = random.Random(seed)
    rows = [generate_ticket(rng, noise) for _ in range(n)]
    df = pd.DataFrame(rows)
    df.insert(0, "id", [f"CH-{i:05d}" for i in range(1, n + 1)])
    return df


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Generate a synthetic labelled ticket dataset (CSV).")
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--noise", type=float, default=1.0, help="0 = clean text, 1 = default messiness")
    p.add_argument("--out", type=Path, default=Path("data/chamados_sinteticos.csv"))
    a = p.parse_args(argv)
    df = generate_dataset(a.n, a.seed, a.noise)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"{len(df)} tickets written to {a.out}")


if __name__ == "__main__":  # pragma: no cover
    main()
