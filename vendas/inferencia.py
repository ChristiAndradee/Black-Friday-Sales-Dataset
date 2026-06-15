import pandas as pd

from utils import load, ALVOS, ROTULOS_ALVO, COLUNAS_CATEGORICAS


class Inferidor:
    """Sistema inteligente: a partir da circunstancia de uma venda, indica a
    categoria do produto, a forma de pagamento e a faixa etaria mais provaveis,
    cada uma com um grau de certeza (score = maior probabilidade da classificacao)."""

    def __init__(self):
        self.colunas_features = load('colunas_features')
        self.modelos = {alvo: load(f'modelo_{alvo}') for alvo in ALVOS}

    def _prep(self, df_vendas):
        df = df_vendas.copy()
        if 'purchase_date' in df.columns:
            df['purchase_date'] = pd.to_datetime(df['purchase_date'])
            df['weekday'] = df['purchase_date'].dt.weekday
            df['day']     = df['purchase_date'].dt.day
            df = df.drop(columns=['purchase_date'])
        df = pd.get_dummies(
            df, columns=[c for c in COLUNAS_CATEGORICAS if c in df.columns], dtype=int)
        return df.reindex(columns=self.colunas_features, fill_value=0)

    def predict(self, df_vendas):
        dados = self._prep(df_vendas)
        saida = {}
        for alvo, modelo in self.modelos.items():
            probas  = modelo.predict_proba(dados)
            classes = modelo.classes_
            for i in range(len(dados)):
                idx = probas[i].argmax()
                saida.setdefault(i, {})[alvo] = (classes[idx], float(probas[i][idx]))
        return saida

    def report(self, df_vendas):
        saida = self.predict(df_vendas)
        for i, indicacoes in saida.items():
            print(f'\n=== Venda {i + 1} ===')
            for alvo in ALVOS:
                classe, score = indicacoes[alvo]
                print(f'  {ROTULOS_ALVO[alvo]:<28}: {classe:<16} (certeza {score:.1%})')


if __name__ == "__main__":

    vendas_novas = pd.DataFrame([
        {  # homem VIP, compra cara na Black Friday a noite -> Electronics
            'gender': 'Male', 'city': 'New York', 'customer_segment': 'VIP',
            'original_price': 1800.0, 'discount_pct': 25, 'final_price': 1350.0,
            'quantity': 1, 'purchase_amount': 1350.0, 'purchase_hour': 22,
            'is_weekend': 0, 'is_black_friday': 1, 'purchase_date': '2025-11-28',
        },
        {  # mulher nova, compra barata no fim de semana -> Books/Groceries
            'gender': 'Female', 'city': 'Austin', 'customer_segment': 'New',
            'original_price': 38.0, 'discount_pct': 5, 'final_price': 36.1,
            'quantity': 3, 'purchase_amount': 108.3, 'purchase_hour': 11,
            'is_weekend': 1, 'is_black_friday': 0, 'purchase_date': '2025-11-29',
        },
        {  # cliente fiel, preco intermediario, dia util de manha -> Clothing
            'gender': 'Female', 'city': 'Seattle', 'customer_segment': 'Loyal',
            'original_price': 190.0, 'discount_pct': 15, 'final_price': 161.5,
            'quantity': 2, 'purchase_amount': 323.0, 'purchase_hour': 10,
            'is_weekend': 0, 'is_black_friday': 0, 'purchase_date': '2025-11-18',
        },
        {  # genero Other, cidade menor, desconto alto -> Home & Kitchen
            'gender': 'Other', 'city': 'Denver', 'customer_segment': 'Regular',
            'original_price': 320.0, 'discount_pct': 40, 'final_price': 192.0,
            'quantity': 1, 'purchase_amount': 192.0, 'purchase_hour': 16,
            'is_weekend': 0, 'is_black_friday': 1, 'purchase_date': '2025-11-28',
        },
    ])

    inferidor = Inferidor()
    print('=== SISTEMA INTELIGENTE DE VENDAS — indicacoes com grau de certeza ===')
    inferidor.report(vendas_novas)
