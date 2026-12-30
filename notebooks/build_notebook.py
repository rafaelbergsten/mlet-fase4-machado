"""Write notebooks/analise_machado.ipynb from the cells below."""

from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent

CELLS = [
    (
        "md",
        """# Um modelo generativo que escreve à maneira de Machado de Assis

Prova substitutiva da Fase 4 de Machine Learning Engineering (FIAP).

O desafio é ajustar um modelo pré-treinado com Hugging Face Transformers para gerar conteúdo
original e criativo, avaliar a qualidade e a originalidade do que ele gera e publicar o
resultado como um playground no Streamlit.

Este notebook percorre as decisões com os artefatos que o pipeline grava. O treino em si roda
fora daqui (`python -m machado.train`), porque leva cerca de uma hora num MacBook M1 Pro.""",
    ),
    (
        "code",
        """import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent))

import pandas as pd
from IPython.display import Image, Markdown, display

from machado import config, corpus, modeling, playground
from machado.originality import NgramIndex, highlight_copied

pd.set_option("display.max_colwidth", 120)
metadata = playground.load_metadata()""",
    ),
    (
        "md",
        """## 1. Tema e modelo

**Tema:** prosa de ficção e crônica no estilo de Machado de Assis. O usuário escreve o começo
de um texto e o modelo continua com o narrador que conversa com o leitor, a ironia e o Rio de
Janeiro do século XIX.

**Modelo pré-treinado:** `TucanoBR/Tucano-160m`, um Llama de 160 milhões de parâmetros treinado
do zero em português. A escolha vem de duas restrições:

- **Deploy:** o Streamlit Community Cloud roda em CPU com no máximo 2,7 GB de memória. Um
  modelo de 160 milhões de parâmetros ocupa 650 MB em float32 e gera algumas dezenas de tokens
  por segundo nessa CPU. Imagem, música e LLMs maiores não cabem.
- **Idioma:** modelos multilíngues pequenos escrevem um português fraco. O Tucano já sabe
  português; o ajuste só precisa ensinar o estilo.""",
    ),
    (
        "md",
        """## 2. Os dados

O corpus é o [ronenfilho/machado-de-assis-corpus](https://huggingface.co/datasets/ronenfilho/machado-de-assis-corpus),
obra de Machado em domínio público (licença CC0). Ele junta duas fontes:""",
    ),
    (
        "code",
        """records = corpus.load_raw()
raw = pd.DataFrame(records)
raw.groupby("fonte").agg(textos=("titulo", "size"), caracteres=("n_caracteres", "sum"))""",
    ),
    (
        "md",
        """### 2.1 Problemas encontrados

1. **Os romances estão duas vezes.** O Gutenberg traz 12 livros inteiros, e o Wikisource traz
   os mesmos romances capítulo a capítulo.
2. **O Gutenberg está em ortografia de época** (*ella*, *titulo*, *chapéo*) e carrega folha de
   rosto, lista de obras e índice. O Wikisource está, na maior parte, em ortografia atual.
3. **Restos de marcação**: caracteres do cp1252 (`\\x92` no lugar de `’`), linhas de template
   (`|página=91`) e letras matemáticas Unicode num título.
4. **Poesia e teatro** têm outra forma (versos curtos, falas com nome do personagem) e
   misturariam formatos no treino.
5. **Quebras de linha de scan.** Parte das páginas foi transcrita de edições escaneadas, com
   uma quebra a cada 50 caracteres, no meio da frase. É o caso de *Dom Casmurro* inteiro. Na
   primeira versão do filtro de prosa, essas páginas pareciam versos e saíam do treino.

Os exemplos abaixo mostram o mesmo trecho nas duas fontes:""",
    ),
    (
        "code",
        """dom = next(record for record in records if record["titulo"] == "Dom Casmurro")
chapter = next(record for record in records if record["titulo"] == "Dom Casmurro/I")
display(Markdown("**Gutenberg:** " + dom["texto"][dom["texto"].index("Uma noite destas") :][:220]))
display(Markdown("**Wikisource:** " + chapter["texto"][:220]))""",
    ),
    (
        "md",
        """O capítulo do Wikisource tem quebras de linha no meio das frases, herdadas do scan:""",
    ),
    (
        "code",
        """print(chapter["texto"][:200])
print("\\nprosa antes de juntar as linhas:", round(corpus.prose_share(chapter["texto"]), 2))
print("prosa depois:", round(corpus.prose_share(corpus.clean_text(chapter["texto"])), 2))""",
    ),
    (
        "md",
        """### 2.2 Tratamento (`machado/corpus.py`)

- Só o Wikisource fica. Ele cobre os mesmos romances e contos, sem a folha de rosto.
- `clean_text` troca os restos do cp1252, normaliza Unicode e espaços e descarta linhas de
  template (quando sobra um parágrafo depois da marcação, ele é mantido).
- `unwrap_hard_breaks` junta as linhas de um bloco quando pelo menos 30% delas continuam em
  minúscula: é prosa quebrada pelo scan. Verso da época começa cada linha com maiúscula e
  fica como está. Isso recuperou 77 páginas, 20 delas de *Dom Casmurro*.
- `prose_share` mede a fração dos caracteres em linhas de parágrafo (100+ caracteres). Textos
  com menos de 70% de prosa (poesia e teatro) saem.
- `deduplicate` descarta uma página quando metade das suas sequências de 8 palavras já
  apareceu num texto mantido.""",
    ),
    (
        "code",
        """report = metadata["corpus"]
pd.Series(
    {
        "registros brutos": report["raw_records"],
        "Gutenberg descartados": report["gutenberg_records_dropped"],
        "páginas curtas descartadas": report["short_pages_dropped"],
        "poesia ou teatro descartados": report["verse_or_drama_pages_dropped"],
        "duplicatas descartadas": report["duplicate_pages_dropped"],
        "textos finais": report["documents"],
        "caracteres finais": report["chars"],
    }
).to_frame("valor")""",
    ),
    (
        "md",
        """Cerca de 13% das páginas de treino (174) seguem em ortografia antiga, 67 delas de *Memórias
Póstumas de Brás Cubas*. Descartá-las tiraria do corpus romances centrais do autor, então elas
ficam e o efeito (o modelo às vezes escreve *elle* ou *cousa*) é registrado como limite.

### 2.3 Treino, validação e teste por obra

Se os blocos de texto fossem sorteados, capítulos do mesmo romance cairiam no treino e no
teste, e a avaliação mediria memória, não generalização. A separação é por **obra**: cada
obra vai inteira para um único conjunto. Validação e teste ficam com cerca de 5% dos
caracteres cada; romances longos (mais de 2% do corpus) ficam sempre no treino.""",
    ),
    (
        "code",
        """pd.DataFrame(report["splits"]).T""",
    ),
    (
        "code",
        """pd.Series({split: ", ".join(works) for split, works in metadata["holdout_works"].items()}).to_frame("obras")""",
    ),
    (
        "md",
        """O teste inclui contos conhecidos como *Missa do galo* e *Conto de escola*, e o romance
curto *Casa Velha*. A sobreposição de sequências de 8 palavras entre treino e
validação/teste é de 0,01% (testada em `tests/test_corpus.py`).

### 2.4 Tokenização

O tokenizador do Tucano gera cerca de 4,2 caracteres por token. Cada texto vira
`<s> texto </s>`, os textos são concatenados e cortados em blocos de 512 tokens.""",
    ),
    (
        "code",
        """tokenizer = modeling.load_tokenizer()
sample = corpus.load_split("test")[0].text[:160]
pd.DataFrame({"token": tokenizer.tokenize(sample)[:24]}).T""",
    ),
    (
        "md",
        """## 3. Ajuste fino com o `Trainer`

`machado/train.py` faz fine-tuning completo (todos os pesos) com o `Trainer` do Hugging Face:

- lotes de 4 blocos com acumulação de 4 passos: 8.192 tokens por atualização;
- AdamW com decaimento de peso de 0,01, aquecimento de 5% e taxa decaindo em cosseno;
- avaliação na validação a cada 50 passos.

**Busca da taxa de aprendizado.** Três taxas (3e-5, 1e-4 e 3e-4) rodam uma época cada. A de
menor perda na validação foi testada depois com 3 épocas, guardando o checkpoint de menor
perda na validação (`load_best_model_at_end`).""",
    ),
    (
        "code",
        """pd.DataFrame(metadata["sweep"]).rename(
    columns={
        "learning_rate": "taxa",
        "initial_validation_loss": "perda inicial",
        "final_validation_loss": "perda após 1 época",
    }
)""",
    ),
    (
        "code",
        """display(Image(str(config.FIGURES_DIR / "training_curves.png")))
training = metadata["training"]
{key: training[key] for key in ("learning_rate", "steps", "best_step", "initial_validation_loss", "final_validation_loss", "final_validation_perplexity")}""",
    ),
    ("md",
        """**Leitura das curvas.**

- Na busca, as três taxas melhoram a validação. A de 3e-5 é lenta (3,636 ao fim da época);
  1e-4 e 3e-4 terminam quase empatadas (3,561 e 3,546). A maior vence por pouco.
- O plano inicial era treinar 3 épocas com a taxa vencedora. O gráfico da direita mostra o que
  aconteceu: a cada nova passada pelos dados, a perda **no treino** cai em degrau (de 3,6 para
  3,0 e depois para 2,3). A da **validação** melhora devagar até o fim da segunda época
  (3,58) e salta para 3,77 na terceira. É overfitting: o modelo passa a decorar as frases do
  treino em vez de aprender o estilo. Com 1,9 milhão de tokens e 160 milhões de parâmetros,
  isso aparece cedo.
- Mesmo o melhor checkpoint dessa execução (3,579, no fim da segunda época) ficou atrás do
  treino de uma época (3,546). Com 3 épocas, o cosseno mantém a taxa alta por mais tempo, e
  o modelo não assenta.
- **Modelo final:** 1 época com taxa 3e-4, decaindo até zero. A perda na validação vai de
  3,918 para 3,546 (perplexidade de 50,3 para 34,7).""",
    ),
    (
        "md",
        """## 4. Avaliação

A avaliação responde três perguntas, sempre com obras que o modelo não viu.

### 4.1 O modelo aprendeu o estilo?

Perplexidade é a exponencial da perda média por token. Ela mede quão surpreso o modelo fica
com um texto. Quanto menor no teste, melhor o modelo prevê a prosa de Machado que nunca viu.""",
    ),
    (
        "code",
        """display(Image(str(config.FIGURES_DIR / "heldout_perplexity.png")))
pd.DataFrame(metadata["heldout_perplexity"]).T""",
    ),
    (
        "md",
        """### 4.2 Quais parâmetros de geração usar?

Para gerar texto, o modelo sorteia cada token. Temperatura, top-p, top-k e penalidade de
repetição mudam o sorteio. Doze combinações de temperatura (0,5 a 1,1) e penalidade de
repetição (1,0 a 1,3) geraram continuações de 100 palavras para os 46 começos da validação,
com duas sementes.

Cada continuação foi medida por:

- **perplexidade no juiz**: um modelo maior e independente (`Tucano-630m`) mede quão fluente
  e previsível é o texto;
- **repetição**: fração de sequências de 4 palavras que já apareceram no mesmo texto;
- **diversidade** (distinct-2): pares de palavras distintos sobre o total;
- **cópia**: fração de sequências de 8 palavras que existem no treino.

O alvo não é a menor perplexidade possível. Texto com temperatura baixa é previsível demais e
entra em laço. Texto humano tem uma perplexidade característica. O critério escolhe a
combinação cuja perplexidade no juiz fica mais perto da do próprio Machado nos mesmos
começos, desde que ela não repita mais que o autor (com 2 pontos de folga) nem copie mais de
1% do treino.""",
    ),
    (
        "code",
        """display(Image(str(config.FIGURES_DIR / "sampling_grid.png")))
grid = pd.DataFrame(metadata["grid"]).sort_values(["temperature", "repetition_penalty"])
grid.round(3)""",
    ),
    (
        "code",
        """pd.Series(metadata["validation_reference"]).to_frame("Machado na validação").round(3), metadata["chosen_settings"]""",
    ),
    ("md",
        """**Leitura da grade.**

- Temperatura 0,5 sem penalidade entra em laço: 20% das sequências de 4 palavras se repetem,
  e a perplexidade no juiz (7,1) fica muito abaixo da do Machado (36,0). É o texto
  "previsível demais". É também a única combinação que copia algo do treino: 0,12% das
  sequências de 8 palavras, com um trecho de 11 palavras. Quando o sorteio fica quase
  determinístico, o modelo cai em frases que decorou.
- Penalidade de repetição de 1,15 já corta os laços em qualquer temperatura.
- Subir a temperatura aumenta a diversidade e a perplexidade. A 1,1 com penalidade 1,3, o texto
  fica mais surpreendente que o do próprio autor (59,1).
- A escolhida é **temperatura 1,1 sem penalidade de repetição**: perplexidade 34,2 contra 36,0
  do Machado, e repetição de 0,24% contra 0,20% do autor. Temperatura 0,9 com penalidade 1,15
  ficou praticamente empatada (34,0, sem nenhuma repetição). A regra foi fixada antes da grade
  e é mantida; a combinação vencedora tem a vantagem de não proibir as repetições que o
  próprio autor faz. Ela é o padrão do playground, e a barra lateral permite testar a outra.""",
    ),
    (
        "md",
        """### 4.3 Qualidade e originalidade no teste

Com os parâmetros escolhidos, o modelo original e o ajustado continuam os 54 começos do
conjunto de teste. A linha **Machado** são as 100 palavras que o autor realmente escreveu
depois de cada começo.""",
    ),
    (
        "code",
        """display(Image(str(config.FIGURES_DIR / "test_comparison.png")))
pd.DataFrame(metadata["test_comparison"]).T.round(4)""",
    ),
    ("md",
        """**Leitura.**

- O **modelo original** tem a menor perplexidade no juiz (25,2): ele escreve o português de
  blog e de notícia com que o juiz foi treinado. Os exemplos mostram isso: resenha de livro,
  política em Curitiba, chegada de avião no aeroporto.
- O **ajustado** (33,5) fica mais perto do **Machado real** (40,5). O texto do autor é menos
  previsível para um modelo treinado na web atual, e o ajustado se aproximou desse
  comportamento.
- **Originalidade:** nenhum dos 108 textos gerados pelo ajustado repete uma sequência de 8
  palavras do treino.
- **Diversidade:** o ajustado volta mais às mesmas combinações de palavras (distinct-2 de
  0,73 contra 0,76 do original e 0,87 do autor). É o ponto em que ele mais se afasta do autor.
- **Repetição** dentro de um texto: 0,22%, menos da metade da do original (0,54%), mas acima
  da do autor (0,04%).""",
    ),
    (
        "code",
        """for example in metadata["test_examples"][:3]:
    display(Markdown(f"#### {example['title']}\\n\\n**Começo:** {example['prompt']}\\n\\n"
                     f"**Machado:** …{example['reference']}\\n\\n**Ajustado:** …{example['fine_tuned']}\\n\\n"
                     f"**Original:** …{example['base']}"))""",
    ),
    (
        "md",
        """### 4.4 O verificador de originalidade

O app compara cada texto gerado com todas as 1,37 milhão de sequências de 8 palavras do
treino (`machado/originality.py`). Um trecho que o modelo copiou aparece destacado. Abaixo,
um texto que mistura uma frase real de *Memórias Póstumas* com uma frase nova:""",
    ),
    (
        "code",
        """index = NgramIndex.load()
text = ("Não tive filhos, não transmiti a nenhuma criatura o legado da nossa miséria. "
        "O conselheiro abriu a janela e olhou a chuva que caía sobre o largo.")
report = index.report(text)
display(Markdown(highlight_copied(text, report)))
report.copy_rate, report.longest_copied_words""",
    ),
    (
        "md",
        """## 5. Exemplos do playground

Os começos de exemplo do app, com os parâmetros escolhidos:""",
    ),
    (
        "code",
        """for item in metadata["showcase"]:
    display(Markdown(f"**{item['prompt']}**\\n\\n*Ajustado:* {item['fine_tuned']}\\n\\n*Original:* {item['base']}"))""",
    ),
    ("md",
        """## 6. Conclusões

1. Um modelo pequeno, já treinado em português, aprende o estilo com pouco dado. Uma época
   sobre 1,9 milhão de tokens reduziu a perplexidade em obras inéditas de 48,7 para 33,9 (30%).
2. Mais épocas pioraram o modelo. A terceira passada pelos dados levou a overfitting claro, e
   a validação por obra foi o que permitiu ver isso.
3. A qualidade dos dados pesou tanto quanto o treino: um filtro de prosa ingênuo tinha tirado
   *Dom Casmurro* do corpus. Inspecionar o que o filtro descartava foi o que revelou isso.
4. Os parâmetros de geração importam tanto quanto o treino. Temperatura baixa gera laços e
   até cópia; a escolha por proximidade com a perplexidade do autor dá um texto variado, com
   repetição próxima da dele.
5. O texto gerado é original: nenhuma sequência de 8 palavras copiada do treino, mesmo
   partindo de frases famosas de romances que estão no corpus.
6. **Limites:** o modelo imita a voz, o vocabulário e a pontuação, mas perde o fio da
   história em poucas frases, troca nomes e gênero do narrador e às vezes usa grafia antiga.
   Um modelo maior (Tucano-630m ou 1b1) melhoraria a coerência, mas não caberia na CPU do
   Streamlit Community Cloud com tempo de resposta aceitável.""",
    ),
]


def main() -> None:
    notebook = nbformat.v4.new_notebook()
    notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    notebook.cells = [
        nbformat.v4.new_markdown_cell(source) if kind == "md" else nbformat.v4.new_code_cell(source)
        for kind, source in CELLS
    ]
    nbformat.write(notebook, HERE / "analise_machado.ipynb")


if __name__ == "__main__":
    main()
