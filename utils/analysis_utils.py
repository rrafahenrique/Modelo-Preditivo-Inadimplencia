import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt

def df_summary_report(df):
    """
    Descreve valores estatísticos da dataframe.

    Parâmetros
    ----------
    df : pd.DataFrame
        DataFrame a ser analisado.
    Retorno
    -------
    pd.Series
        Valores estatísticos e quantitativos estilizados.
    """

    moda = df.mode().iloc[0]

    mem_consumo = df.memory_usage(deep=True, index=False)/1024**2
    total = sum(mem_consumo)

    freq = df.apply(
        lambda col: col.value_counts(dropna=True).iloc[0]
        if not col.dropna().empty else None
    )


    resumo = pd.DataFrame({
        'Coluna': df.columns,            #Lista os nomes das colunas do DataFrame.
        'Tipo': df.dtypes.values,        #Retorna o tipo de dado (dtype) de cada coluna.
        'Quantidade de Dados Não Vazios': df.notna().sum().values,  #Conta a quantidade de valores não nulos por coluna.
        'Quantidade de Dados Vazios': df.isna().sum().values,       #Conta a quantidade de valores nulos (NaN) por coluna.
        'Valores Únicos': df.nunique().values,       #Conta a quantidade de valores únicos de cada coluna
        'Valor mais Frequente': moda,    #Calcula a moda de cada coluna    
        'Frequência': freq,               #Mostra a frequência da moda
        'Porcentagem de Unicidade': ((df.nunique() / len(df)) * 100).round(2).values,    #Cardinalidade - baixa cardinalidade indica alta repetição; alta cardinalidade indica baixa repetição
        'Porcentagem de Valor Vazios (%)': (df.isna().mean() * 100).round(2).values,  #Calcula a porcentagem de valores nulos por coluna.
        f'Consumo de Memória - Total: {total:.2f} (MB)': mem_consumo    #Calcula a quantidade de memória usada pelo dataset
    }).reset_index(drop=True)

    #colormaps
    cmap_vazios = sns.light_palette("#BD2A2E", as_cmap=True)
    cmap_unicidade = sns.light_palette("#13678A", as_cmap=True)
    cmap_unique = sns.light_palette("#1f77b4", as_cmap=True)
    cmap_freq = sns.light_palette("#13678A", as_cmap=True)

    styled = (resumo.style
        .set_properties(**{
            'background-color': "#101719",
            'color': '#E0E0E0',  
            'border': '1px solid #2F3D40',
            'text-align': 'center'
        })
        .background_gradient(subset=['Porcentagem de Valor Vazios (%)'], cmap=cmap_vazios, vmin=0, vmax=100)
        .background_gradient(subset=['Porcentagem de Unicidade'], cmap=cmap_unicidade, vmin=0, vmax=100)
        .background_gradient(subset=["Valores Únicos"],cmap=cmap_unique)
        .background_gradient(subset=["Frequência"],cmap=cmap_freq)
        .background_gradient(subset=[f"Consumo de Memória - Total: {total:.2f} (MB)"], cmap=cmap_freq)
        .bar(subset=['Quantidade de Dados Vazios'], color="#BD2A2E")
        .format({'Porcentagem de Valor Vazios (%)': '{:.2f}', 'Porcentagem de Unicidade': '{:.2f}'})
        .set_table_styles([{
                'selector': 'th',
                'props': [
                    ('background-color', "#0c2845"),
                    ('color', 'white'),
                    ('text-align', 'center'),
                    ('font-size', '13px')
                ]
            }
        ])
        .set_properties(
            subset=pd.IndexSlice[:, resumo.columns[0]],**{
                'background-color': '#012030',
                'font-weight': 'bold',
                'color': '#FFFFFF'
            })
        
    )
    return styled
#----------------------------------------------------------------------------------------------------------------------
def plot_missing_values(df):
    """
    Plota a proporção de valores ausentes (%) por coluna em um DataFrame.

    Considera apenas as colunas com pelo menos um valor ausente, ordenadas
    de forma crescente. Se nenhuma coluna tiver valores ausentes, exibe 
    uma mensagem e não plota.

    Parâmetros
    ----------
    df : pd.DataFrame
        DataFrame a ser analisado.

    Retorno
    -------
    pd.Series
        Percentual de valores ausentes por coluna (0 a 100), ordenado de
        forma crescente e contendo apenas colunas com ausência. Retorna uma
        Series vazia caso não haja valores ausentes.
    """

    # Percentual de ausência apenas das colunas que têm algum valor ausente
    dados_ausentes = df.isnull().mean() * 100
    dados_ausentes = dados_ausentes[dados_ausentes > 0].sort_values()

    # Tratamento de erro
    if dados_ausentes.empty:
        print("Nenhuma coluna com valores ausentes encontrada.")
        return pd.Series(dtype=float)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    barras = ax.barh(dados_ausentes.index, dados_ausentes.values, color="#BD2A2E")

    # Rótulos nas barras
    ax.bar_label(barras, fmt="%.2f%%", padding=4, fontsize=10)

    # Título e eixos
    ax.set_title("Proporção de Valores Vazios por Coluna (%)", fontsize=16, fontweight="bold")
    ax.set_xlabel("Percentual de Ausência (%)", fontsize=14)
    ax.set_ylabel("Colunas", fontsize=14)

    # Margem à direita para o rótulo da maior barra não ser cortado
    ax.set_xlim(0, dados_ausentes.max() * 1.15)

    # Grade atrás das barras e sem bordas desnecessárias
    ax.grid(axis="x", linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.show()
#----------------------------------------------------------------------------------
def plot_distribuicao_alvo(df, alvo):
    """
    Plota a proporção de cada classe da variável alvo binária.

    Parâmetros
    ----------
    df : pd.DataFrame
        DataFrame de entrada.
    alvo : str
        Coluna binária (0/1) a ser analisada.

    """
    # Rótulo e cor de cada classe
    rotulos = {0: "Adimplente", 1: "Inadimplente"}
    cores = {0: "#00898A", 1: "#BD2A2E"}

    contagem = df[alvo].value_counts().sort_index()
    prop = contagem / contagem.sum() * 100

    fig, ax = plt.subplots(figsize=(7, 6))
    barras = ax.bar(
        [rotulos[i] for i in prop.index],
        prop.values,
        color=[cores[i] for i in prop.index],
    )

    ax.bar_label(barras, fmt="%.2f%%", padding=4, fontsize=11)

    ax.set_title("Distribuição da Inadimplência (%)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Proporção (%)", fontsize=12)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.show()
#---------------------------------------------------------------------------------
def plot_inadimplencia(df):
    """
    Plota lado a lado:
    São 3 gráficos de barras que representam a inadimplência em relação: Segmento industrial,
    taxa e porte da empresa

    Parâmetros
    ----------
    df : pd.DataFrame
        DataFrame de entrada.
    Retorno
    -------
    pd.Series
        Série com a média por categoria.
    """
    fig, axes = plt.subplots(1, 3, figsize=(20,6))

    #---------------------Gráfico 1---------------------------------------------
    seg_inadimplencia = df.groupby("SEGMENTO_INDUSTRIAL")["Inadimplente"].value_counts().unstack()

    seg_inadimplencia = seg_inadimplencia[1]/seg_inadimplencia.sum(axis=1)*100

    x = np.arange(len(seg_inadimplencia.index))

    axes[0].bar(x, seg_inadimplencia, width=0.5, color="#D92525", label="Inadimplência")

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(seg_inadimplencia.index)

    axes[0].set_title('Inadimplência por Segmento Industrial')
    axes[0].set_xlabel('Segmento')
    axes[0].set_ylabel('Percentual')

    axes[0].legend()

    # Adicionar valores nas barras
    for p in axes[0].patches:
        axes[0].annotate(
            f'{p.get_height():.2f}%',                # valor
            (p.get_x() + p.get_width() / 2, p.get_height()),  # posição
            ha='center',
            va='bottom',
            fontsize=9
        )

    #------------------Gráfico 2-----------------------------------------------
    taxa = df.groupby("TAXA")["Inadimplente"].value_counts().unstack()

    taxa = taxa[1]/taxa.sum(axis=1)*100

    x = np.arange(len(taxa.index))

    axes[1].bar(x, taxa, width=0.5, color="#D92525", label="Inadimplência")

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(taxa.index)

    axes[1].set_title('Indimplência por Taxa')
    axes[1].set_xlabel('Taxa de Juros')

    axes[1].legend()

    # Adicionar valores nas barras
    for p in axes[1].patches:
        axes[1].annotate(
            f'{p.get_height():.2f}%',                # valor
            (p.get_x() + p.get_width() / 2, p.get_height()),  # posição
            ha='center',
            va='bottom',
            fontsize=9
        )

    #----------------Gráfico 3----------------------------------------------
    porte_inadimplencia = df.groupby("PORTE")["Inadimplente"].value_counts().unstack()

    porte_inadimplencia = porte_inadimplencia[1]/porte_inadimplencia.sum(axis=1)*100

    x = np.arange(len(porte_inadimplencia.index))

    axes[2].bar(x, porte_inadimplencia, width=0.5, color="#D92525", label="Inadimplência")

    axes[2].set_xticks(x)
    axes[2].set_xticklabels(porte_inadimplencia.index)

    axes[2].set_title('Inadimplência por Porte da Empresa')
    axes[2].set_xlabel('Porte')

    axes[2].legend()

    # Adicionar valores nas barras
    for p in axes[2].patches:
        axes[2].annotate(
            f'{p.get_height():.2f}%',                # valor
            (p.get_x() + p.get_width() / 2, p.get_height()),  # posição
            ha='center',
            va='bottom',
            fontsize=9
        )

    plt.tight_layout()
    plt.show()


