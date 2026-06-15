import pandas as pd
from collections import Counter
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

from utils import save, PASTA_DATASETS, ALVOS, COLUNAS_CATEGORICAS

ARQUIVO = 'retail_black_friday_sales_100k.csv'

# Identificadores (sem poder preditivo / causariam vazamento) e a data crua
COLUNAS_DESCARTAR = ['transaction_id', 'customer_id', 'product_id', 'purchase_date']


class PreparadorDados:
    """Le a base de vendas, deriva atributos de data, descarta identificadores,
    codifica as variaveis categoricas (one-hot) e prepara treino/teste balanceado
    para cada um dos tres alvos."""

    COLUNA_ALVO = 'quality'

    def __init__(self, proporcao_teste=0.3, semente=42, n_amostra=15000,
                 smote_antes_split=True):
        self.proporcao_teste   = proporcao_teste
        self.semente           = semente
        self.n_amostra         = n_amostra
        self.smote_antes_split = smote_antes_split
        self.caminho           = f'{PASTA_DATASETS}/{ARQUIVO}'

    def load(self):
        df = pd.read_csv(self.caminho)
        if self.n_amostra and self.n_amostra < len(df):
            df = df.sample(self.n_amostra, random_state=self.semente).reset_index(drop=True)
        print(f'Base carregada -> {df.shape[0]} amostras, {df.shape[1]} colunas')
        print(f'Valores ausentes: {int(df.isnull().sum().sum())}\n')
        return df

    def build_features(self, df):
        """Deriva atributos de data, descarta IDs e os alvos, e aplica one-hot
        nas categoricas. Retorna a matriz de atributos X (igual para os 3 alvos)."""
        d = df.copy()
        d['purchase_date'] = pd.to_datetime(d['purchase_date'])
        d['weekday'] = d['purchase_date'].dt.weekday
        d['day']     = d['purchase_date'].dt.day

        X = d.drop(columns=COLUNAS_DESCARTAR + ALVOS)
        X = pd.get_dummies(X, columns=COLUNAS_CATEGORICAS, dtype=int)

        save(list(X.columns), 'colunas_features')
        return X

    def split(self, X, y, nome_alvo='alvo'):
        """Split estratificado + SMOTE (antes ou depois do split, conforme a flag)."""
        if self.smote_antes_split:
            menor = min(Counter(y).values())
            k = min(5, menor - 1)
            X_bal, y_bal = SMOTE(random_state=self.semente, k_neighbors=k).fit_resample(X, y)
            X_train, X_test, y_train, y_test = train_test_split(
                X_bal, y_bal, test_size=self.proporcao_teste,
                random_state=self.semente, stratify=y_bal)
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=self.proporcao_teste,
                random_state=self.semente, stratify=y)
            menor = min(Counter(y_train).values())
            k = min(5, menor - 1)
            X_train, y_train = SMOTE(random_state=self.semente,
                                     k_neighbors=k).fit_resample(X_train, y_train)

        print(f'[{nome_alvo}] treino={X_train.shape[0]} teste={X_test.shape[0]} '
              f'| classes={dict(sorted(Counter(y_train).items()))}')
        return X_train, X_test, y_train, y_test
