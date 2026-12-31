# Machado de Assis generativo

Prova substitutiva da Fase 4 de Machine Learning Engineering (FIAP). O projeto ajusta um modelo de linguagem pré-treinado em português, com Hugging Face Transformers, sobre a prosa de Machado de Assis. O modelo ajustado continua qualquer começo de texto à maneira machadiana. O resultado está publicado num playground no Streamlit.

- **Playground**: https://mlet-fase4-machado.streamlit.app/
- **Vídeo**: https://drive.google.com/file/d/11_KXLtmjfol-9D_xjjQ0nTeWceH3eIY4/view?usp=sharing
- **Modelo no Hugging Face Hub**: [raftechx42/tucano-160m-machado](https://huggingface.co/raftechx42/tucano-160m-machado)
- **Análise passo a passo**: [`notebooks/analise_machado.ipynb`](notebooks/analise_machado.ipynb)

![Playground](docs/app.png)

## Resultado

Perplexidade em obras de Machado que ficaram fora do treino (quanto menor, melhor o modelo prevê o texto do autor):

| | Tucano-160m original | Ajustado em Machado | Variação |
|---|---|---|---|
| Validação (21 obras) | 50,3 | 34,7 | −31% |
| Teste (17 obras) | 48,7 | 33,9 | −30% |

Nos começos de textos do conjunto de teste, o modelo ajustado não copiou nenhuma sequência de 8 palavras do corpus de treino.

## Passos desenvolvidos

### 1. Tema

Prosa de ficção e crônica no estilo de Machado de Assis (1839-1908). O usuário escreve o começo de um texto e o modelo continua no estilo do autor: o narrador que conversa com o leitor, a ironia, o Rio de Janeiro do século XIX.

### 2. Modelo pré-treinado

[`TucanoBR/Tucano-160m`](https://huggingface.co/TucanoBR/Tucano-160m), um Llama de 160 milhões de parâmetros treinado do zero em português (Apache 2.0). Duas restrições pesaram na escolha:

- **Deploy**: o Streamlit Community Cloud roda em CPU com até 2,7 GB de memória. O app carrega o modelo ajustado e o original lado a lado e ocupa 1,6 GB. Cada modelo gera 160 tokens em poucos segundos. Imagem, música e LLMs maiores não cabem.
- **Idioma**: o Tucano já escreve português. O ajuste só precisa ensinar o estilo, o que funciona com poucos milhões de tokens.

### 3. Dados

O corpus é o [`ronenfilho/machado-de-assis-corpus`](https://huggingface.co/datasets/ronenfilho/machado-de-assis-corpus) (CC0), com a obra de Machado em domínio público. Ele junta 12 livros do Project Gutenberg e 1.781 páginas do Wikisource. O tratamento está em `machado/corpus.py`:

| Problema | Tratamento |
|---|---|
| Os romances aparecem duas vezes: inteiros no Gutenberg e capítulo a capítulo no Wikisource | Só o Wikisource fica |
| O Gutenberg está em grafia de época (*ella*, *titulo*) e traz folha de rosto e índice | Descartado junto com a fonte |
| Restos de cp1252 (`\x92` no lugar de `’`), linhas de template (`\|página=91`), letras matemáticas Unicode | `clean_text` troca, remove ou normaliza |
| Páginas transcritas de scan com quebra de linha a cada 50 caracteres (todo *Dom Casmurro*) | `unwrap_hard_breaks` junta as linhas que continuam em minúscula |
| Poesia e teatro, com outra forma de texto | Saem as páginas com menos de 70% dos caracteres em linhas de parágrafo |
| Páginas repetidas | Sai a página com metade das sequências de 8 palavras já vistas |

A quebra de linha dos scans quase passou despercebida. Na primeira versão do filtro, *Dom Casmurro* inteiro foi classificado como poesia e ficou fora do treino. Juntar as linhas recuperou 77 páginas. Um teste agora garante que o romance está no treino.

Ao fim ficam **1.481 textos e 8,8 milhões de caracteres**. Cerca de 13% das páginas de treino (174) seguem em grafia de época, 67 delas de *Memórias Póstumas de Brás Cubas*. Elas foram mantidas, e o efeito aparece como limite: o modelo às vezes escreve *elle* ou *cousa*.

### 4. Treino, validação e teste por obra

Se os blocos de texto fossem sorteados, capítulos do mesmo romance cairiam no treino e no teste, e a avaliação mediria memória. Por isso cada **obra** vai inteira para um único conjunto. Validação e teste ficam com cerca de 5% dos caracteres cada, e os romances longos ficam no treino.

| Conjunto | Obras | Textos | Caracteres |
|---|---|---|---|
| Treino | 255 | 1.379 | 7.861.967 |
| Validação | 21 | 46 | 470.242 |
| Teste | 17 | 56 | 442.225 |

O teste inclui *Missa do galo*, *Conto de escola* e *Casa Velha*. Validação e teste compartilham com o treino só 0,01% das sequências de 8 palavras.

### 5. Ajuste fino com o `Trainer`

`machado/train.py` faz fine-tuning completo com o `Trainer` do Hugging Face. Os textos viram `<s> texto </s>`, são concatenados e cortados em blocos de 512 tokens: 1,87 milhão de tokens de treino. Cada atualização usa 4 blocos com acumulação de 4 passos (8.192 tokens). O otimizador é AdamW com decaimento de 0,01, aquecimento de 5% e taxa em cosseno. A validação é avaliada a cada 50 passos. O treino rodou num MacBook M1 Pro (MPS), cerca de 12 minutos por época.

**Busca da taxa de aprendizado**, uma época cada:

| Taxa | Perda na validação |
|---|---|
| 3e-05 | 3,636 |
| 1e-04 | 3,561 |
| 3e-04 | 3,546 |

**Overfitting com mais épocas.** Com a taxa vencedora por 3 épocas, a perda no treino cai em degraus a cada passada pelos dados e chega a 2,26. A da validação melhora devagar até o fim da segunda passada (3,579) e salta para 3,77 na terceira. O modelo passou a decorar as frases do treino. Mesmo esse melhor checkpoint ficou atrás do treino de uma época (3,546). Com 3 épocas, o cosseno mantém a taxa alta por mais tempo, e o modelo não assenta.

**Modelo final**: uma época com taxa 3e-04. A perda na validação foi de 3,918 para 3,546.

![Curvas de treino](docs/figures/training_curves.png)

### 6. Avaliação

`machado/evaluate.py` responde três perguntas, sempre com obras que o modelo não viu.

#### 6.1 O modelo aprendeu o estilo?

A perplexidade nas obras de teste caiu de 48,7 para 33,9 (−30%).

![Perplexidade fora do treino](docs/figures/heldout_perplexity.png)

#### 6.2 Quais parâmetros de geração usar?

Para gerar texto, o modelo sorteia cada token. Doze combinações de temperatura e penalidade de repetição continuaram os 46 começos da validação, com duas sementes. Cada continuação foi cortada em 100 palavras e medida por quatro métricas:

- **perplexidade no juiz**: um modelo maior e independente (`TucanoBR/Tucano-630m`) mede quão previsível o texto é;
- **repetição**: fração das sequências de 4 palavras que já apareceram no mesmo texto;
- **diversidade** (distinct-2): pares de palavras distintos sobre o total;
- **cópia**: fração das sequências de 8 palavras que existem no treino.

O alvo não é a menor perplexidade. Texto com temperatura baixa é previsível demais e entra em laço. A escolha é a combinação cuja perplexidade no juiz fica mais perto da do **próprio Machado** nos mesmos começos (36,0). A combinação não pode repetir mais do que o autor, com 2 pontos de folga, nem copiar mais de 1% do treino. A escolhida foi **temperatura 1,1 e penalidade de repetição 1,00**, com top-p 0,95 e top-k 50. Esse é o padrão do playground e do `generation_config.json` publicado.

Temperatura 0,9 com penalidade 1,15 ficou praticamente empatada: perplexidade 34,0 contra 34,2, mas sem nenhuma repetição. A regra foi fixada antes de rodar a grade, por isso foi mantida. A combinação vencedora também tem uma vantagem: não proíbe as repetições que o próprio Machado faz (0,24% contra 0,20% do autor). A única combinação que copiou algo do treino foi temperatura 0,5 sem penalidade, com 0,12% das sequências e um trecho de 11 palavras. Quando o sorteio fica quase determinístico, o modelo cai nas frases que decorou.

Perplexidade no juiz · repetição de 4-gramas, na validação (Machado: 36,0 · 0,2%):

| Temperatura | penalidade 1,00 | penalidade 1,15 | penalidade 1,30 |
|---|---|---|---|
| 0,5 | 7,1 · 20,4% | 17,5 · 0,6% | 25,5 · 0,0% |
| 0,7 | 13,7 · 4,4% | 24,0 · 0,1% | 33,7 · 0,0% |
| 0,9 | 23,3 · 1,0% | 34,0 · 0,0% | 46,2 · 0,0% |
| 1,1 | **34,2 · 0,2%** | 46,6 · 0,0% | 59,1 · 0,0% |

![Grade de parâmetros](docs/figures/sampling_grid.png)

#### 6.3 Qualidade e originalidade no teste

Com esses parâmetros, os dois modelos continuaram os 54 começos do teste, com duas sementes. A linha **Machado** traz as 100 palavras que o autor de fato escreveu depois de cada começo.

| Texto | Perplexidade no juiz | Diversidade (distinct-2) | Repetição de 4-gramas | 8-gramas copiados do treino |
|---|---|---|---|---|
| Machado (texto real) | 40,5 | 0,87 | 0,04% | 0,00% |
| Tucano-160m original | 25,2 | 0,76 | 0,54% | 0,00% |
| Ajustado em Machado | 33,5 | 0,73 | 0,22% | 0,00% |

![Comparação no teste](docs/figures/test_comparison.png)

- O **original** tem a menor perplexidade no juiz porque escreve o português da web atual, o mesmo em que o juiz foi treinado. Nos exemplos, ele produz resenha de livro, notícia de política em Curitiba e chegada de avião no aeroporto.
- O **ajustado** fica entre o original e o autor: o texto de Machado é menos previsível para um modelo treinado na web, e o ajuste aproximou o modelo desse comportamento.
- **Originalidade**: nenhum dos 108 textos do ajustado repete uma sequência de 8 palavras do treino.
- **Diversidade** é o ponto em que o ajustado mais se afasta do autor (distinct-2 de 0,73 contra 0,87): ele volta mais às mesmas combinações de palavras.
- **Repetição** dentro do texto: 0,22%, menos da metade da do original, mas acima da do autor.

#### 6.4 Exemplos

Começo da *Missa do galo*, conto que ficou no conjunto de teste:

> Nunca pude entender a conversação que tive com uma senhora, há muitos anos, contava eu dezessete, ela trinta.

**Ajustado em Machado** (semente 42):

> Era uma moça bonita. Aquele olhar da outra dava para uma pessoa interessante.
>
> — Não sei quem é! exclamou a outra olhando em volta de mim; era um sujeito.
>
> — Não tenho nada que me diga, observou ela; vou contar-lhe a gente da vizinhança toda.

**Tucano-160m original** (mesma semente):

> Ela me disse que ela era casada com um homem que tinha sido presidente das províncias. Ela me disse: “Me diga: o que está pensando em relação ao Estado? Você não tem nada para fazer senão ficar lá”.

O ajustado traz o diálogo com travessão, os verbos *exclamou* e *observou* e o tratamento *contar-lhe*. O original escreve uma conversa contemporânea. Os outros exemplos estão no playground e no notebook.

## Conclusões

1. Um modelo pequeno, já treinado em português, aprende o estilo com pouco dado. Uma época sobre 1,9 milhão de tokens reduziu em 30% a perplexidade em obras que o modelo nunca viu.
2. Mais épocas pioraram o modelo. A terceira passada pelos dados levou a overfitting claro, e foi a validação por obra que mostrou isso.
3. A qualidade dos dados pesou tanto quanto o treino. Um filtro de prosa ingênuo tinha tirado *Dom Casmurro* do corpus. Só olhando o que o filtro descartava apareceu o problema.
4. Os parâmetros de geração importam tanto quanto os pesos. Temperatura baixa gera laços e até cópia. Escolher pela proximidade com a perplexidade do autor dá um texto variado, com repetição perto da dele.
5. O texto gerado é original: nenhuma sequência de 8 palavras copiada do treino nos textos de teste nem nos exemplos do playground.
6. **Limites.** O modelo imita a voz, o vocabulário e a pontuação, mas perde o fio da história em poucas frases, troca nomes e o gênero do narrador e às vezes usa grafia antiga. Um modelo maior (Tucano-630m ou 1b1) melhoraria a coerência, mas não responderia em tempo aceitável na CPU do Streamlit Community Cloud.

## Aplicação

`app.py` tem três abas:

- **Playground**: o usuário escreve o começo ou escolhe um exemplo, ajusta temperatura, top-p, top-k, penalidade de repetição, tamanho e semente na barra lateral, e vê o texto sendo gerado. O modelo original pode aparecer ao lado. Embaixo de cada texto, o verificador de originalidade mostra quanto dele existe no corpus de treino e destaca os trechos copiados. Uma caixa à parte verifica qualquer texto colado.
- **Avaliação**: perplexidade, curvas de treino, grade de parâmetros, comparação no teste e exemplos.
- **Sobre**: tema, dados, modelo e limites.

## Estrutura

```
app.py                       playground Streamlit
machado/
  config.py                  caminhos, modelos e revisões fixadas
  corpus.py                  limpeza, junção de linhas, filtro de prosa, deduplicação e separação por obra
  ngrams.py                  hash de sequências de palavras
  modeling.py                carregamento de modelo e tokenizador, blocos de tokens
  train.py                   fine-tuning com o Trainer
  generation.py              geração em lote e em streaming
  metrics.py                 perplexidade, repetição e diversidade
  originality.py             índice de 8-gramas do treino e verificador de cópia
  evaluate.py                perplexidade fora do treino, grade de parâmetros e comparação no teste
  report.py, plots.py        metadata.json e gráficos
  publish.py                 envio ao Hugging Face Hub com model card
  playground.py              exemplos e carregamento usados pelo app
models/
  metadata.json              métricas, parâmetros escolhidos e revisão publicada
  train_ngrams.npy           índice de originalidade (1,3 milhão de 8-gramas)
reports/                     histórico de cada treino e resultado da avaliação
notebooks/analise_machado.ipynb
tests/                       44 testes (corpus, originalidade, geração, app e dependências)
requirements.txt             dependências do Streamlit Cloud (torch para CPU)
```

## Rodando

Requisitos: Python 3.12 e Poetry.

```bash
poetry install
poetry run python -m machado.corpus        # limpa e separa o corpus
poetry run python -m machado.originality   # índice de 8-gramas do treino
poetry run python -m machado.train --run-name final --learning-rate 3e-4 --epochs 1 --save-model
poetry run python -m machado.evaluate      # perplexidade, grade de parâmetros e teste
poetry run python -m machado.report        # metadata.json e gráficos
poetry run pytest
poetry run streamlit run app.py
```

Sem a pasta `models/tucano-160m-machado`, o app baixa do Hub a revisão fixada em `models/metadata.json`.

## Deploy

O app roda no Streamlit Community Cloud, apontando para `app.py` na branch `main`. O `requirements.txt` instala o torch de CPU direto do índice do PyTorch, sem as bibliotecas de CUDA, com um wheel para cada Python que o Community Cloud oferece (3.12 a 3.14), e fixa as mesmas versões do treino. Um teste confere essa correspondência. Os pesos ficam no Hugging Face Hub, carregados numa revisão fixa.
