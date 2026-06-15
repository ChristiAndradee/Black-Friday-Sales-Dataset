from utils import save, ALVOS
from dados import PreparadorDados
from treinamento import Treinador

if __name__ == "__main__":
    print('==================================================')
    print('  Sistema inteligente de vendas (Black Friday)')
    print('  Alvos: product_category, payment_method, age_group')
    print('==================================================\n')

    prep      = PreparadorDados()
    df        = prep.load()
    X         = prep.build_features(df)
    treinador = Treinador()

    resumo = []
    for alvo in ALVOS:
        print(f'\n########## ALVO: {alvo} ##########')
        Xtr, Xte, ytr, yte = prep.split(X, df[alvo], alvo)
        modelo    = treinador.fit(Xtr, ytr)
        resultado = treinador.evaluate(modelo, Xte, yte, 'Random Forest', alvo)
        save(modelo, f'modelo_{alvo}')
        resumo.append(resultado)

        baseline = df[alvo].value_counts(normalize=True).max()
        print(f'  (baseline classe majoritaria = {baseline:.4f})')
        if alvo == 'product_category':
            treinador.importance(modelo, list(X.columns), alvo)

    print('\n==================================================')
    print('  Quadro final (Random Forest por alvo)')
    print('==================================================')
    print(f"  {'Alvo':<18}{'Acur.':>8}{'F1-mac':>9}{'Sens.':>8}{'Espec.':>8}")
    for r in resumo:
        print(f"  {r['alvo']:<18}{r['acuracia']:>8.4f}{r['f1_macro']:>9.4f}"
              f"{r['sensibilidade']:>8.4f}{r['especificidade']:>8.4f}")
    print('==================================================')
