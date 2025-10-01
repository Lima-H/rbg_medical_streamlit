import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt


st.title("Previsão de Demanda e Gestão de Estoque")


# --- Carregar CSV ---
df_resultados = pd.read_csv("resultados_previstos_vs_reais.csv")
df_resultados = df_resultados[df_resultados["AnoMes"] != "2025-06"]
clientes_ruins = ["C000212", "C000275", "C000898", "C00011103","C000320"] 
df_resultados = df_resultados[~df_resultados["CardCode_x"].isin(clientes_ruins)] 

# --- Filtros ---
clientes = st.multiselect(
    "Selecione Cliente(s)", 
    options=df_resultados["CardCode_x"].unique()
)

produtos = st.multiselect(
    "Selecione Produto(s)", 
    options=df_resultados["itemcode"].unique()
)

meses = st.multiselect(
    "Selecione Ano/Mês", 
    options=df_resultados["AnoMes_pred"].unique()
)

# --- Aplicar filtros ---
df_filtrado = df_resultados.copy()

if clientes:
    df_filtrado = df_filtrado[df_filtrado["CardCode_x"].isin(clientes)]

if produtos:
    df_filtrado = df_filtrado[df_filtrado["itemcode"].isin(produtos)]

if meses:
    
    df_filtrado = df_filtrado[df_filtrado["AnoMes_pred"].isin(meses)]

# --- Renomear colunas para exibição ---
df_exibir = df_filtrado.drop(columns=["AnoMes"]).rename(columns={
    "CardCode_x": "Cliente",
    "itemcode": "Produto",
    "AnoMes_pred": "Ano/Mês",
    "y_true": "Qtd Real",
    "y_pred": "Qtd Prevista"
})

# --- Mostrar tabela ---
st.subheader("📑 Tabela de Resultados")
st.dataframe(df_exibir, use_container_width=True)


# --- Estatísticas básicas ---
# --- Estatísticas básicas ---
if not df_filtrado.empty:
    st.subheader("📈 Estatísticas do Filtro")

    # MAE
    mae = (df_filtrado['y_true'] - df_filtrado['y_pred']).abs().mean()

    # Totais
    total_real = df_filtrado['y_true'].sum()
    total_previsto = df_filtrado['y_pred'].sum()

    # Média do realizado por mês
    media_real_mes = df_filtrado.groupby("AnoMes_pred")['y_true'].mean().mean()

    # % Erro relativo à média mensal
    perc_erro = (mae / media_real_mes) * 100 if media_real_mes > 0 else 0
    assertividade = 100 - perc_erro 
    # Mostrar estatísticas
    st.write(f"Total de registros: {len(df_filtrado)}")
    st.write(f"Total Real: {total_real:,.0f}")
    st.write(f"Total Previsto: {total_previsto:,.0f}")
    st.write(f"MAE médio: {mae:.2f}")
    # st.write(f"Erro Relativo (%): {perc_erro:.2f}%")
    st.write(f"Assertividade: {assertividade:.2f}%")

else:
    st.warning("⚠️ Nenhum registro encontrado com esse filtro!")

# --- Gráfico y_true vs y_pred ---
st.subheader("📈Avaliação do Modelo")

fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(df_resultados["y_true"], df_resultados["y_pred"], alpha=0.3, color='blue')
ax.plot(
    [0, df_resultados["y_true"].max()],
    [0, df_resultados["y_true"].max()],
    'r--', label='y = x'
)
ax.set_xlabel("Número de produtos reais (y_true)")
ax.set_ylabel("Número de produtos previstos (y_pred)")
ax.set_title("Distribuição de y_true vs y_pred - Previsão de demanda")
ax.legend()
ax.grid(True)

st.pyplot(fig)