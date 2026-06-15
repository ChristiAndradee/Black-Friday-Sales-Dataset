import os
from pickle import dump, load as pkl_load

# Caminhos calculados uma única vez e importados por todos os módulos.
_RAIZ          = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASTA_DATASETS = os.path.join(_RAIZ, 'datasets')
PASTA_MODELOS  = os.path.join(_RAIZ, 'models')
PASTA_PLOTS    = os.path.join(_RAIZ, 'plots')

# Única fonte de verdade para alvos e colunas categóricas.
ALVOS = ['product_category', 'payment_method', 'age_group']

ROTULOS_ALVO = {
    'product_category': 'Categoria do produto',
    'payment_method':   'Forma de pagamento',
    'age_group':        'Faixa etaria do comprador',
}

COLUNAS_CATEGORICAS = ['gender', 'city', 'customer_segment']


def save(objeto, nome_arquivo):
    """Persiste qualquer objeto em models/Vendas_<nome_arquivo>.pkl."""
    os.makedirs(PASTA_MODELOS, exist_ok=True)
    caminho = os.path.join(PASTA_MODELOS, f'Vendas_{nome_arquivo}.pkl')
    dump(objeto, open(caminho, 'wb'))


def load(nome_arquivo):
    """Carrega models/Vendas_<nome_arquivo>.pkl."""
    caminho = os.path.join(PASTA_MODELOS, f'Vendas_{nome_arquivo}.pkl')
    return pkl_load(open(caminho, 'rb'))
