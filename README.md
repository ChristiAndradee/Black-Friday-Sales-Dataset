# Sistema Inteligente de Vendas (Black Friday)

A partir das **circunstâncias de uma venda**, o sistema indica — cada uma com um **grau de
certeza** (score da classificação) — três coisas:

1. a **categoria do produto** (`product_category`);
2. a **forma de pagamento** (`payment_method`) mais provável;
3. a **faixa etária** (`age_group`) mais provável do comprador.

Usa um **classificador único: Random Forest**, treinado separadamente para cada alvo. Segue a
arquitetura dos projetos anteriores (`vinho/`, `cartao/`): módulos `dados`, `treinamento`,
`inferencia` e `main`. Base: `retail_black_friday_sales_100k.csv` (100 mil vendas).

## Por que Random Forest (classificador único)

Comparando os três ensembles (RF, Gradient Boosting, Extra Trees), o **Random Forest** foi o que
melhor interagiu com a base: venceu no único alvo com sinal real (`product_category`: 0,33 vs.
0,30 do Extra Trees) e no `payment_method`; no `age_group` a diferença é ruído. Por isso foi
fixado como classificador único dos três alvos.

## Hiperparametrização (validada na documentação oficial do scikit-learn)

A grade de busca foi conferida contra o User Guide oficial (seção 1.11, Ensembles) e a página do
`RandomForestClassifier` (v1.9):

- **`n_estimators`** — um dos dois parâmetros principais; a doc diz "quanto mais árvores, melhor,
  até saturar". Grade: {100, 200, 300, 400} (o default oficial é 100). A busca minuciosa
  (`n_iter=10`) escolheu **100** para `product_category` com desempenho igual ao de 200–400 —
  confirmando empiricamente a saturação precoce que a doc descreve.
- **`max_features`** — o outro parâmetro principal; a doc recomenda **`sqrt(n_features)` para
  classificação**. A busca selecionou exatamente `sqrt`. ✓
- **`max_depth`** — a doc indica que árvores profundas (`None`) costumam ir bem em floresta;
  a grade inclui {None, 20, 30}. ✓
- **`criterion`/`min_samples_split`/`min_samples_leaf`** — variando em torno dos defaults
  oficiais (gini, 2, 1).

**Conclusão da validação:** a hiperparametrização está alinhada com a documentação — foca nos
dois parâmetros que o scikit-learn aponta como principais (`n_estimators`, `max_features`) e a
busca convergiu para os valores recomendados (`sqrt`, ~100 árvores). Não há ganho relevante em ir
além disso para esta base.

## Como rodar

```bash
cd vendas
python main.py        # treina o Random Forest de cada alvo, avalia e salva
python inferencia.py  # demonstra o sistema indicando os 3 alvos com grau de certeza
```

## a) Pipeline

`dados.py` (carrega; subamostra estratificada de 15 mil para 1 CPU — `n_amostra=None` usa as
100 mil; deriva `weekday`/`day`; descarta IDs e a data crua; one-hot em `gender`/`city`/
`customer_segment`; split estratificado 70/30 + SMOTE) → `treinamento.py` (Random Forest via
RandomizedSearchCV, cv=3, otimizando F1-macro; imprime melhores hiperparâmetros; avalia) →
`main.py` (treina e salva o modelo de cada alvo). Os atributos são as **circunstâncias da venda**;
os três alvos nunca entram como atributo.

> SMOTE: os alvos já são praticamente balanceados, então o SMOTE tem efeito quase nulo aqui
> (adiciona ~1–4% de amostras sintéticas); foi mantido por consistência com os projetos
> anteriores. Aplicado sobre os atributos já codificados — para dados mistos, o `SMOTENC` seria
> o ideal, mas é irrelevante dado o efeito mínimo.

## b) Métricas (via matriz de confusão, one-vs-rest)

Para cada classe: sensibilidade = VP/(VP+FN) (= acurácia da classe) e especificidade =
VN/(VN+FP). Matrizes de confusão em `plots/`.

| Alvo | Acurácia | Baseline | F1-macro | Sensib. (macro) | Especif. (macro) |
|------|:--------:|:--------:|:--------:|:---------------:|:----------------:|
| product_category | **0,3235** | 0,1041 | 0,3234 | 0,3235 | 0,9248 |
| payment_method   | 0,1856 | 0,1714 | 0,1853 | 0,1856 | 0,8371 |
| age_group        | 0,2084 | 0,2028 | 0,2082 | 0,2084 | 0,8021 |

**Leitura honesta (ponto central):**
- **`product_category` tem sinal real** — ~3× o baseline. Dirigido pelo **preço**: cada categoria
  tem faixa de preço própria (Books ≈ \$62 → Electronics ≈ \$1350). Categorias de preço distinto
  são bem acertadas (Books sens ≈ 0,71; Electronics ≈ 0,55); as de preço sobreposto (Toys,
  Clothing ≈ 0,16) se confundem.
- **`payment_method` e `age_group` NÃO têm sinal** — ficam no nível do acaso. Nesta base
  sintética esses rótulos foram atribuídos aleatoriamente em relação às circunstâncias; nenhum
  algoritmo, hiperparâmetro ou balanceamento muda isso. (A especificidade alta é só efeito do
  one-vs-rest com muitas classes.)

## c) Sistema inteligente em funcionamento (grau de certeza)

```
=== Venda 1 (compra de ~$980) ===
  Categoria do produto      : Electronics   (certeza 88.4%)
  Forma de pagamento        : Debit Card    (certeza 36.6%)
  Faixa etaria do comprador : 46-55         (certeza 25.8%)

=== Venda 2 (compra de ~$49) ===
  Categoria do produto      : Books         (certeza 22.1%)
```

O grau de certeza reflete os dados: alto onde há sinal (Electronics 88%), baixo onde não há
(pagamento/faixa etária, perto do acaso).

## Licença

MIT.
