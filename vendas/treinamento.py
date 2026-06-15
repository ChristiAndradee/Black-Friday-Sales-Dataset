import os
from pprint import pprint
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             ConfusionMatrixDisplay)

from utils import save, PASTA_PLOTS

METRICA_BUSCA = 'f1_macro'


class Treinador:
    """Treina um unico classificador (Random Forest) por alvo, via RandomizedSearchCV,
    e avalia com acuracia global, acuracia por classe, sensibilidade, especificidade e
    f1-score."""

    def __init__(self, cv=3, semente=42, verbose=0, n_jobs=-1):
        self.cv      = cv
        self.semente = semente
        self.verbose = verbose
        self.n_jobs  = n_jobs

    def fit(self, X_train, y_train, n_iter=10, nome='Random Forest'):
        grade = {
            'n_estimators':     [100, 200, 300, 400],
            'max_features':     ['sqrt', 'log2'],
            'max_depth':        [None, 20, 30],
            'min_samples_split':[2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'criterion':        ['gini', 'entropy'],
        }
        busca = RandomizedSearchCV(
            estimator=RandomForestClassifier(random_state=self.semente, n_jobs=self.n_jobs),
            param_distributions=grade, n_iter=n_iter, cv=self.cv, scoring=METRICA_BUSCA,
            verbose=self.verbose, n_jobs=self.n_jobs, random_state=self.semente)
        busca.fit(X_train, y_train)
        print(f'  Melhores hiperparametros :: {nome}')
        pprint(busca.best_params_)
        return busca.best_estimator_

    def evaluate(self, modelo, X_test, y_test, nome_modelo='Random Forest', alvo='alvo'):
        """Acuracia global e por classe (sensibilidade e especificidade via matriz de confusao)."""
        y_pred  = modelo.predict(X_test)
        rotulos = sorted(y_test.unique())
        mc      = confusion_matrix(y_test, y_pred, labels=rotulos)
        total   = mc.sum()

        acuracia = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average='macro')
        f1_pond  = f1_score(y_test, y_pred, average='weighted')

        sens, espec = [], []
        for i in range(len(rotulos)):
            vp = mc[i, i]
            fn = mc[i, :].sum() - vp
            fp = mc[:, i].sum() - vp
            vn = total - vp - fn - fp
            sens.append(vp / (vp + fn) if (vp + fn) else 0.0)
            espec.append(vn / (vn + fp) if (vn + fp) else 0.0)

        print(f'\n[ {alvo} :: {nome_modelo} ]')
        print(f'  Acuracia global ...... {acuracia:.4f}')
        print(f'  F1-score (macro) ..... {f1_macro:.4f}')
        print(f'  F1-score (ponderado).. {f1_pond:.4f}')
        print(f'  Sensibilidade (macro). {np.mean(sens):.4f}')
        print(f'  Especificidade (macro) {np.mean(espec):.4f}')
        print(f'  Por classe:')
        for r, s, e in zip(rotulos, sens, espec):
            print(f'    {str(r):<16} sens={s:.4f}  espec={e:.4f}')

        os.makedirs(PASTA_PLOTS, exist_ok=True)
        ConfusionMatrixDisplay(mc, display_labels=rotulos).plot(xticks_rotation=45)
        plt.title(f'Matriz de Confusao :: {alvo}')
        plt.tight_layout()
        plt.savefig(os.path.join(PASTA_PLOTS, f'Vendas_{alvo}_cm.png'))
        plt.close()

        return {'alvo': alvo, 'modelo': nome_modelo, 'acuracia': acuracia,
                'f1_macro': f1_macro, 'f1_ponderado': f1_pond,
                'sensibilidade': float(np.mean(sens)),
                'especificidade': float(np.mean(espec)),
                'estimador': modelo}

    def importance(self, modelo, nomes_colunas, alvo='alvo'):
        imp = pd.Series(modelo.feature_importances_,
                        index=nomes_colunas).sort_values(ascending=False)
        print(f'\n[ Importancia dos atributos :: {alvo} ]')
        for attr, peso in imp.head(8).items():
            print(f'  {attr:<22} {peso:.4f}')

        os.makedirs(PASTA_PLOTS, exist_ok=True)
        plt.figure(figsize=(8, 5))
        imp.head(12).sort_values().plot(kind='barh', color='#7b1e3a')
        plt.title(f'Importancia dos atributos :: {alvo}')
        plt.xlabel('Importancia')
        plt.tight_layout()
        plt.savefig(os.path.join(PASTA_PLOTS, f'Vendas_{alvo}_importancias.png'))
        plt.close()
        return imp
