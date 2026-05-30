import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import NearestNeighbors
from imblearn.over_sampling import SMOTE
import random

# ==========================================================
# PASSO 1 - CARREGAMENTO
# ==========================================================

print("\n--- Passo 1: Carregamento ---")

df_emprestimos = pd.read_csv("emprestimos.csv", sep=";")
df_serasa = pd.read_csv("serasa.csv", sep=";")
df_anteriores = pd.read_csv("emprestimos_anteriores.csv", sep=";")

# remover espaços em branco dos cabeçalhos
df_emprestimos.columns = df_emprestimos.columns.str.strip()
df_serasa.columns = df_serasa.columns.str.strip()
df_anteriores.columns = df_anteriores.columns.str.strip()

print(f"Emprestimos: {len(df_emprestimos)} linhas")
print(f"Serasa: {len(df_serasa)} linhas")
print(f"Historico Interno: {len(df_anteriores)} linhas")

# ==========================================================
# PASSO 2 - AGREGAÇÃO SERASA
# ==========================================================

print("\n--- Passo 2: Agregação Serasa ---")

df_serasa["IS_ACTIVE"] = (
    df_serasa["CREDIT_ACTIVE"]
    .fillna("")
    .str.upper()
    .eq("ACTIVE")
    .astype(int)
)

agg_serasa = (
    df_serasa
    .groupby("SK_ID_CURR")
    .agg(
        Qtde_emprestimos_bureau=("SK_ID_BUREAU", "count"),
        Divida_atrasada_bureau=("AMT_CREDIT_SUM_OVERDUE", "sum"),
        Qtde_creditos_ativos_bureau=("IS_ACTIVE", "sum"),

        Media_dias_credito_bureau=("DAYS_CREDIT", "mean"),
        Max_dias_atraso_bureau=("CREDIT_DAY_OVERDUE", "max"),
        Max_valor_atraso_bureau=("AMT_CREDIT_MAX_OVERDUE", "max"),

        Soma_divida_bureau=("AMT_CREDIT_SUM_DEBT", "sum"),
        Soma_credito_bureau=("AMT_CREDIT_SUM", "sum"),
        Media_prorrogacoes=("CNT_CREDIT_PROLONG", "mean")
    )
    .reset_index()
)

print("Agregação Serasa concluída.")

# ==========================================================
# PASSO 3 - AGREGAÇÃO HISTÓRICO INTERNO
# ==========================================================

print("\n--- Passo 3: Agregação Interna ---")

df_anteriores["IS_REFUSED"] = (
    df_anteriores["NAME_CONTRACT_STATUS"]
    .fillna("")
    .str.upper()
    .eq("REFUSED")
    .astype(int)
)

df_anteriores["IS_NEW_CLIENT"] = (
    df_anteriores["NAME_CLIENT_TYPE"]
    .fillna("")
    .str.upper()
    .eq("NEW")
    .astype(int)
)

agg_anteriores = (
    df_anteriores
    .groupby("SK_ID_CURR")
    .agg(
        Qtde_tentativas_internas=("SK_ID_PREV", "count"),
        Total_recusados=("IS_REFUSED", "sum"),
        Soma_solicitado=("AMT_APPLICATION", "sum"),
        Soma_aprovado=("AMT_CREDIT", "sum"),

        Qtde_seguros_contratados=("NFLAG_INSURED_ON_APPROVAL", "sum"),
        Vezes_como_cliente_novo=("IS_NEW_CLIENT", "sum")
    )
    .reset_index()
)

agg_anteriores["Taxa_rejeicao_interna"] = (
    agg_anteriores["Total_recusados"]
    / agg_anteriores["Qtde_tentativas_internas"]
)

agg_anteriores["Diferenca_pedido_aprovado"] = (
    agg_anteriores["Soma_solicitado"]
    - agg_anteriores["Soma_aprovado"]
)

agg_anteriores_final = agg_anteriores[
    [
        "SK_ID_CURR",
        "Qtde_tentativas_internas",
        "Taxa_rejeicao_interna",
        "Diferenca_pedido_aprovado",
        "Qtde_seguros_contratados",
        "Vezes_como_cliente_novo"
    ]
]

print("Agregação Interna concluída.")

# ==========================================================
# PASSO 4 - MERGE
# ==========================================================

print("\n--- Passo 4: Merge ---")

colunas_principais = [
    "SK_ID_CURR",
    "TARGET",
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "NAME_EDUCATION_TYPE",
    "DAYS_BIRTH",
    "CODE_GENDER",
    "FLAG_OWN_CAR",
    "CNT_CHILDREN"
]

df_base = df_emprestimos[colunas_principais].copy()

df_final = pd.merge(
    df_base,
    agg_serasa,
    on="SK_ID_CURR",
    how="left"
)

df_final = pd.merge(
    df_final,
    agg_anteriores_final,
    on="SK_ID_CURR",
    how="left"
)

df_final.fillna(0, inplace=True)

print(
    f"Base final: {df_final.shape[0]} linhas x "
    f"{df_final.shape[1]} colunas"
)

# ==========================================================
# PASSO 5 - ENCODING
# ==========================================================

print("\n--- Passo 5: Encoding ---")

colunas_categoricas = (
    df_final
    .select_dtypes(include=["object"])
    .columns
    .tolist()
)

df_final_encoded = pd.get_dummies(
    df_final,
    columns=colunas_categoricas,
    drop_first=True
)

for col in df_final_encoded.columns:
    if df_final_encoded[col].dtype == bool:
        df_final_encoded[col] = (
            df_final_encoded[col]
            .astype(int)
        )

print(
    f"Encoding concluído. "
    f"{len(df_final_encoded.columns)} colunas."
)

# ==========================================================
# PASSO 6 - SMOTE
# ==========================================================

print("\n--- Passo 6: SMOTE ---")

X = df_final_encoded.drop(
    columns=["SK_ID_CURR", "TARGET"]
)

y = df_final_encoded["TARGET"]

print("Distribuição original:")
print(y.value_counts())

min_class = y.value_counts().min()

if min_class > 1:

    k = min(5, min_class - 1)

    smote = SMOTE(
        random_state=42,
        k_neighbors=k
    )

    X_resampled, y_resampled = (
        smote.fit_resample(X, y)
    )

    df_balanceado = X_resampled.copy()
    df_balanceado["TARGET"] = y_resampled

    print("\nDistribuição após SMOTE:")
    print(y_resampled.value_counts())

else:
    print("SMOTE não executado.")
    df_balanceado = df_final_encoded.copy()

# ==========================================================
# PASSO 7 - SCORE CUSTOMIZADO
# ==========================================================

print("\n--- Passo 7: Score ---")

df_metrica = df_balanceado.copy()

campos_metrica = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "DAYS_BIRTH",
    "CNT_CHILDREN",
    "Qtde_emprestimos_bureau",
    "Divida_atrasada_bureau",
    "Qtde_tentativas_internas",
    "Taxa_rejeicao_interna",
    "Diferenca_pedido_aprovado",
    "Qtde_seguros_contratados"
]

campos_metrica = [
    c for c in campos_metrica
    if c in df_metrica.columns
]

scaler = MinMaxScaler()

esc = pd.DataFrame(
    scaler.fit_transform(
        df_metrica[campos_metrica]
    ),
    columns=campos_metrica
)

pesos = {
    "AMT_INCOME_TOTAL": 0.20,
    "AMT_CREDIT": -0.10,
    "DAYS_BIRTH": -0.05,
    "CNT_CHILDREN": -0.05,
    "Qtde_emprestimos_bureau": 0.10,
    "Divida_atrasada_bureau": -0.25,
    "Qtde_tentativas_internas": 0.05,
    "Taxa_rejeicao_interna": -0.15,
    "Diferenca_pedido_aprovado": -0.05,
    "Qtde_seguros_contratados": 0.10
}

df_metrica["SCORE_CUSTOMIZADO"] = 0

for campo in campos_metrica:
    df_metrica["SCORE_CUSTOMIZADO"] += (
        esc[campo] * pesos[campo]
    )

score_scaler = MinMaxScaler(
    feature_range=(0, 1000)
)

df_metrica["SCORE_CUSTOMIZADO"] = (
    score_scaler.fit_transform(
        df_metrica[["SCORE_CUSTOMIZADO"]]
    )
)

print(
    df_metrica[
        ["TARGET", "SCORE_CUSTOMIZADO"]
    ].head()
)

# ==========================================================
# PASSO 8 - HOPKINS
# ==========================================================

print("\n--- Passo 8: Hopkins ---")

def hopkins_statistic(X):

    X = X.values

    X_std = np.std(X, axis=0)
    X = X[:, X_std > 0]

    n = len(X)

    if n < 10:
        return np.nan

    m = min(int(0.1 * n), 100)

    nbrs = NearestNeighbors(
        n_neighbors=2
    ).fit(X)

    rand_X = random.sample(
        range(n),
        m
    )

    ujd = []
    wjd = []

    for i in range(m):

        artificial = np.random.uniform(
            np.min(X, axis=0),
            np.max(X, axis=0)
        )

        u_dist, _ = nbrs.kneighbors(
            artificial.reshape(1, -1)
        )

        w_dist, _ = nbrs.kneighbors(
            X[rand_X[i]].reshape(1, -1)
        )

        ujd.append(u_dist[0][0])
        wjd.append(w_dist[0][1])

    return (
        sum(ujd)
        /
        (sum(ujd) + sum(wjd))
    )

try:

    amostra = esc.sample(
        min(1000, len(esc)),
        random_state=42
    )

    h = hopkins_statistic(amostra)

    print(f"Hopkins = {h:.4f}")

except Exception as e:
    print("Erro Hopkins:", e)

# ==========================================================
# SALVAR RESULTADO
# ==========================================================

df_metrica.to_csv(
    "base_final_processada.csv",
    index=False
)

print("\nArquivo salvo:")
print("base_final_processada.csv")