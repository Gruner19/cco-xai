import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from ui import (
    COLORS,
    PLOTLY_CONFIG,
    TARGET_LABELS,
    TARGET_UNITS,
    page_header,
    plotly_theme,
)

page_header(
    "XAI Explorer",
    "Explicabilidade global, local e estabilidade das explicações.",
    icon="hub",
)

BASE_DIR = Path(__file__).resolve().parents[2]
TAB_DIR = BASE_DIR / "resultados" / "tabelas"

FEATURES = ["deltaP_mmHg", "gamma", "Q_ml_min", "Nterm"]
SLUG = {"volume_mm3": "volume", "raio_root_mm": "raio"}

FEATURE_SCALE = [
    [0.0, COLORS["teal"]],
    [0.5, COLORS["sand"]],
    [1.0, COLORS["primary"]],
]


def carregar(nome: str):
    """Carrega uma tabela de resultados/tabelas, se existir.

    Sem cache: os arquivos são pequenos e assim a página reflete
    imediatamente uma nova execução dos scripts 04–06.
    """
    caminho = TAB_DIR / nome
    if not caminho.exists():
        return None
    return pd.read_csv(caminho)


def aviso_execucao(script: str) -> None:
    st.warning(
        f"Os artefatos de XAI ainda não foram gerados. Execute "
        f"`python scripts/{script}` e recarregue a página.",
        icon=":material/hourglass_empty:",
    )


# ── Aba 1: explicabilidade global ──────────────────────────────────────────

def render_global() -> None:
    alvo = st.radio(
        "Alvo analisado",
        list(SLUG.keys()),
        format_func=lambda t: TARGET_LABELS[t],
        horizontal=True,
    )
    slug = SLUG[alvo]

    imp = carregar(f"xai_shap_importancia_{slug}.csv")
    perm = carregar(f"xai_permutacao_{slug}.csv")
    valores = carregar(f"xai_shap_valores_{slug}.csv")
    if imp is None or perm is None:
        aviso_execucao("04_xai_global.py")
        return

    top_shap = imp.sort_values("rank_shap").iloc[0]
    top_perm = perm.sort_values("rank_permutacao").iloc[0]
    n_arvores = len(valores) if valores is not None else 0

    c1, c2, c3 = st.columns(3)
    c1.metric("Entrada mais importante (SHAP)", top_shap["feature"])
    c2.metric("Entrada mais importante (permutação)", top_perm["feature"])
    c3.metric("Árvores no teste final", f"{n_arvores}")

    st.caption(
        "Modelo: XGBoost. Conjunto de avaliação: teste final (20 configurações, "
        "100 árvores), nunca usado no ajuste. SHAP e permutação medem o "
        "comportamento do modelo, não relações causais."
    )

    col1, col2 = st.columns(2)

    with col1:
        ordem = imp.sort_values("mean_abs_shap")
        fig_bar = px.bar(
            ordem,
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            text="mean_abs_shap",
            color_discrete_sequence=[COLORS["primary"]],
            labels={"mean_abs_shap": "|SHAP| médio", "feature": "Entrada"},
            title="SHAP — importância média absoluta",
        )
        fig_bar.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        fig_bar.update_yaxes(showgrid=False)
        fig_bar = plotly_theme(fig_bar, height=340, showlegend=False)
        st.plotly_chart(fig_bar, width="stretch", config=PLOTLY_CONFIG, theme=None)

    with col2:
        ordem_p = perm.sort_values("importance_mean")
        fig_perm = px.bar(
            ordem_p,
            x="importance_mean",
            y="feature",
            orientation="h",
            error_x="importance_std",
            color_discrete_sequence=[COLORS["teal"]],
            labels={
                "importance_mean": f"ΔMAE ({TARGET_UNITS[alvo]})",
                "feature": "Entrada",
            },
            title="Permutação — perda de desempenho no teste",
        )
        fig_perm.update_yaxes(showgrid=False)
        fig_perm = plotly_theme(fig_perm, height=340, showlegend=False)
        st.plotly_chart(fig_perm, width="stretch", config=PLOTLY_CONFIG, theme=None)

    if valores is not None:
        st.markdown("#### Beeswarm — distribuição das contribuições SHAP")
        long = []
        for feature in FEATURES:
            long.append(pd.DataFrame({
                "feature": feature,
                "shap": valores[f"shap_{feature}"],
                "valor": valores[feature],
            }))
        long = pd.concat(long, ignore_index=True)

        # Beeswarm aproximado: jitter vertical determinístico por entrada.
        posicao = {feature: i for i, feature in enumerate(FEATURES)}
        long["y"] = long["feature"].map(posicao)
        rng = np.random.default_rng(42)
        long["y_jitter"] = long["y"] + rng.uniform(-0.28, 0.28, len(long))

        fig_bee = px.scatter(
            long,
            x="shap",
            y="y_jitter",
            color="valor",
            color_continuous_scale=FEATURE_SCALE,
            hover_data=["feature"],
            labels={"shap": "Contribuição SHAP", "y_jitter": "", "valor": "Valor da entrada"},
            title="Cada ponto é uma árvore do teste; cor = valor da entrada",
        )
        fig_bee.update_traces(marker=dict(size=5, opacity=0.8))
        fig_bee.update_yaxes(
            tickmode="array",
            tickvals=list(range(len(FEATURES))),
            ticktext=FEATURES,
            range=[-0.6, len(FEATURES) - 0.4],
            showgrid=False,
        )
        fig_bee.update_xaxes(showgrid=True, gridcolor=COLORS["border"])
        fig_bee = plotly_theme(fig_bee, height=380)
        fig_bee.update_layout(coloraxis_colorbar=dict(title="Valor", thickness=12, len=0.7))
        st.plotly_chart(fig_bee, width="stretch", config=PLOTLY_CONFIG, theme=None)

        st.markdown("#### Dependência SHAP")
        dep_col1, dep_col2 = st.columns([1, 1])
        with dep_col1:
            feature_dep = st.selectbox("Entrada no eixo x", FEATURES, index=2, key="dep_x")
        with dep_col2:
            feature_cor = st.selectbox("Cor por", FEATURES, index=1, key="dep_cor")

        df_dep = valores[[feature_dep, f"shap_{feature_dep}", feature_cor]].copy()
        fig_dep = px.scatter(
            df_dep,
            x=feature_dep,
            y=f"shap_{feature_dep}",
            color=feature_cor,
            color_continuous_scale=FEATURE_SCALE,
            labels={
                feature_dep: feature_dep,
                f"shap_{feature_dep}": f"SHAP de {feature_dep}",
                feature_cor: feature_cor,
            },
            title=f"SHAP de {feature_dep} em função de {feature_dep}",
        )
        fig_dep.update_traces(marker=dict(size=7, line=dict(width=0.4, color="white")), opacity=0.85)
        fig_dep.update_xaxes(showgrid=True, gridcolor=COLORS["border"])
        fig_dep.update_yaxes(showgrid=True, gridcolor=COLORS["border"])
        fig_dep = plotly_theme(fig_dep, height=420)
        fig_dep.update_layout(coloraxis_colorbar=dict(title=feature_cor, thickness=12, len=0.7))
        st.plotly_chart(fig_dep, width="stretch", config=PLOTLY_CONFIG, theme=None)

    if alvo == "volume_mm3":
        comp = carregar("xai_ranking_comparacao_volume.csv")
        if comp is not None:
            st.markdown("#### Comparação de rankings — SHAP × permutação")
            tabela = comp[["feature", "rank_shap", "rank_permutacao",
                           "mean_abs_shap", "importance_mean"]].rename(columns={
                "feature": "Entrada",
                "rank_shap": "Rank SHAP",
                "rank_permutacao": "Rank permutação",
                "mean_abs_shap": "|SHAP| médio",
                "importance_mean": "ΔMAE",
            })
            st.dataframe(
                tabela.style.format({"|SHAP| médio": "{:.1f}", "ΔMAE": "{:.1f}"}),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "Q_ml_min lidera ambos os rankings. gamma sobe no SHAP e cai na "
                "permutação: a permutação destrói a estrutura conjunta da entrada "
                "(e depende da correlação com as demais), enquanto o SHAP reparte "
                "a contribuição condicionalmente ao modelo."
            )

        pdp_feats = [f for f in FEATURES if (TAB_DIR / f"xai_pdp_ice_{f}_volume.csv").exists()]
        if pdp_feats:
            st.markdown("#### PDP e ICE — efeito marginal de uma entrada")
            feat_pdp = st.selectbox("Entrada para PDP/ICE", pdp_feats, index=0)
            df_pdp = carregar(f"xai_pdp_ice_{feat_pdp}_volume.csv")
            if df_pdp is not None:
                fig_pdp = go.Figure()
                for coluna in [c for c in df_pdp.columns if c.startswith("ice_")]:
                    fig_pdp.add_trace(go.Scatter(
                        x=df_pdp["grid"], y=df_pdp[coluna], mode="lines",
                        line=dict(color="#9CA3AF", width=0.6), opacity=0.25,
                        showlegend=False, hoverinfo="skip",
                    ))
                fig_pdp.add_trace(go.Scatter(
                    x=df_pdp["grid"], y=df_pdp["pdp_media"], mode="lines",
                    line=dict(color=COLORS["primary"], width=3), name="PDP (média)",
                ))
                fig_pdp.update_layout(
                    title=f"PDP (média) e curvas ICE — {feat_pdp}",
                    xaxis_title=feat_pdp,
                    yaxis_title="volume_mm3 previsto (mm³)",
                )
                fig_pdp.update_xaxes(showgrid=True, gridcolor=COLORS["border"])
                fig_pdp = plotly_theme(fig_pdp, height=430)
                st.plotly_chart(fig_pdp, width="stretch", config=PLOTLY_CONFIG, theme=None)
                st.caption(
                    "A linha espessa é o efeito médio (PDP); as linhas finas são "
                    "trajetórias individuais (ICE). A dispersão das ICE revela "
                    "heterogeneidade: o efeito marginal não é idêntico para todas "
                    "as árvores."
                )
    else:
        st.info(
            "Para raio_root_mm, a Etapa 4 exige ao menos a importância global "
            "(SHAP e permutação), exibida acima, além da dependência SHAP. "
            "PDP/ICE e a comparação formal de rankings foram produzidas para o "
            "alvo principal (volume_mm3).",
            icon=":material/info:",
        )


# ── Aba 2: explicabilidade local ───────────────────────────────────────────

def figura_waterfall(df_caso: pd.DataFrame):
    """Waterfall SHAP com barras flutuantes a partir de E[f(X)]."""
    base = float(df_caso["valor_base"].iloc[0])
    pred = float(df_caso["predicao"].iloc[0])
    ordem = df_caso.reindex(df_caso["shap"].abs().sort_values(ascending=False).index)

    inicios, larguras, cores, rotulos, textos = [], [], [], [], []
    acumulado = base
    for _, linha in ordem.iterrows():
        valor = float(linha["shap"])
        inicios.append(min(acumulado, acumulado + valor))
        larguras.append(abs(valor))
        cores.append(COLORS["primary"] if valor >= 0 else COLORS["teal"])
        rotulos.append(f"{linha['valor']:.2f} = {linha['feature']}")
        textos.append(f"{valor:+.1f}")
        acumulado += valor

    fig = go.Figure(go.Bar(
        x=larguras, y=rotulos, base=inicios, orientation="h",
        marker_color=cores, text=textos, textposition="outside",
        hovertemplate="%{y}<br>contribuição = %{text} mm³<extra></extra>",
    ))
    fig.add_vline(x=base, line_dash="dot", line_color=COLORS["muted"])
    fig.add_vline(x=pred, line_dash="dash", line_color=COLORS["ink"])
    fig.update_layout(
        title="SHAP waterfall — decomposição da predição",
        xaxis_title="volume_mm3 (mm³)",
        yaxis_title="",
        showlegend=False,
    )
    fig.update_xaxes(showgrid=True, gridcolor=COLORS["border"])
    fig.update_yaxes(showgrid=False)
    fig = plotly_theme(fig, height=380, showlegend=False)
    return fig, base, pred


def render_local() -> None:
    casos = carregar("xai_casos_locais.csv")
    if casos is None or casos.empty:
        aviso_execucao("05_xai_local.py")
        return

    def rotulo(linha):
        return (
            f"Caso {linha['caso']} — árvore {int(linha['id_arvore'])} "
            f"(V observado = {linha['volume_observado_mm3']:.1f} mm³)"
        )

    casos = casos.reset_index(drop=True)
    escolha = st.radio(
        "Caso do teste final",
        range(len(casos)),
        format_func=lambda i: rotulo(casos.iloc[i]),
        horizontal=True,
    )
    caso = casos.iloc[escolha]
    nome_caso = caso["caso"]

    m1, m2, m3 = st.columns(3)
    m1.metric("Volume observado", f"{caso['volume_observado_mm3']:.2f} mm³")
    m2.metric("Volume previsto", f"{caso['volume_previsto_mm3']:.2f} mm³")
    erro = caso["volume_previsto_mm3"] - caso["volume_observado_mm3"]
    m3.metric("Erro (previsto − observado)", f"{erro:+.2f} mm³")

    st.caption(
        f"Critério de seleção: {caso['criterio']} entre as 100 árvores do teste. "
        f"Configuração {int(caso['id_configuracao'])}, semente {int(caso['seed'])}."
    )

    with st.expander("Entradas do caso"):
        df_entrada = pd.DataFrame({
            "Entrada": FEATURES,
            "Valor": [caso[f] for f in FEATURES],
        })
        st.dataframe(df_entrada, hide_index=True, width="stretch")

    df_shap = carregar(f"xai_shap_local_caso_{nome_caso}.csv")
    df_lime = carregar(f"xai_lime_local_caso_{nome_caso}.csv")

    col1, col2 = st.columns([1.05, 1])
    with col1:
        if df_shap is not None:
            fig, base, pred = figura_waterfall(df_shap)
            st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, theme=None)
            st.caption(f"E[f(X)] = {base:.2f} mm³ · f(x) = {pred:.2f} mm³.")
    with col2:
        if df_lime is not None:
            df_l = df_lime.copy()
            df_l["sinal"] = np.where(df_l["peso_lime"] >= 0, "Aumenta", "Reduz")
            fig_lime = px.bar(
                df_l.sort_values("peso_lime"),
                x="peso_lime",
                y="condicao_lime",
                orientation="h",
                color="sinal",
                color_discrete_map={"Aumenta": COLORS["primary"], "Reduz": COLORS["teal"]},
                labels={"peso_lime": "Peso local (mm³)", "condicao_lime": "Condição"},
                title="LIME — aproximação linear local",
            )
            fig_lime.add_vline(x=0, line_color=COLORS["ink"], line_width=1)
            fig_lime.update_yaxes(showgrid=False)
            fig_lime = plotly_theme(fig_lime, height=380)
            st.plotly_chart(fig_lime, width="stretch", config=PLOTLY_CONFIG, theme=None)
            score = float(df_lime["score_local"].iloc[0])
            st.caption(
                f"R² local do substituto LIME = {score:.2f}. Quanto menor, menos "
                "fiel é a aproximação linear; os pesos não são diretamente "
                "comparáveis em magnitude aos valores SHAP."
            )

    comp = carregar("xai_local_comparacao.csv")
    if comp is not None:
        sub = comp[comp["caso"] == nome_caso].copy()
        sub["rank_shap"] = sub["shap_local"].abs().rank(ascending=False, method="min").astype(int)
        sub["rank_lime"] = sub["peso_lime"].abs().rank(ascending=False, method="min").astype(int)
        tabela = sub[["feature", "valor", "shap_local", "rank_shap",
                      "peso_lime", "rank_lime", "condicao_lime"]].rename(columns={
            "feature": "Entrada",
            "valor": "Valor",
            "shap_local": "SHAP (mm³)",
            "rank_shap": "Rank SHAP",
            "peso_lime": "LIME (mm³)",
            "rank_lime": "Rank LIME",
            "condicao_lime": "Condição LIME",
        })
        st.markdown("#### Comparação SHAP × LIME")
        st.dataframe(
            tabela.style.format({"Valor": "{:.2f}", "SHAP (mm³)": "{:+.2f}",
                                 "LIME (mm³)": "{:+.2f}"}),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "As duas técnicas concordam no sinal das contribuições principais "
            "deste caso, mas divergem na magnitude e no ranking das entradas "
            "menos relevantes. O LIME explica um substituto local, não o modelo "
            "global."
        )


# ── Aba 3: estabilidade ────────────────────────────────────────────────────

def heatmap_rank(detalhe: pd.DataFrame, coluna: str, titulo: str):
    matriz = (
        detalhe.pivot(index="feature", columns="fold", values=coluna)
        .reindex(FEATURES)
    )
    z = matriz.to_numpy()
    fig = go.Figure(go.Heatmap(
        z=z,
        x=[f"Fold {c}" for c in matriz.columns],
        y=matriz.index,
        colorscale=list(reversed(px.colors.sequential.Reds)),
        zmin=1,
        zmax=len(FEATURES),
        text=z.astype(int).astype(str),
        texttemplate="%{text}",
        colorbar=dict(title="Rank", thickness=12),
        hovertemplate="%{y} · %{x}<br>rank = %{z}<extra></extra>",
    ))
    fig.update_layout(title=titulo)
    fig.update_yaxes(showgrid=False)
    fig.update_xaxes(showgrid=False)
    return plotly_theme(fig, height=360, showlegend=False)


def render_estabilidade() -> None:
    alvo = st.radio(
        "Alvo analisado",
        list(SLUG.keys()),
        format_func=lambda t: TARGET_LABELS[t],
        horizontal=True,
        key="estab_alvo",
    )
    slug = SLUG[alvo]
    resumo = carregar(f"estabilidade_{slug}.csv")
    detalhe = carregar(f"estabilidade_{slug}_detalhe.csv")
    if resumo is None or detalhe is None:
        aviso_execucao("06_xai_estabilidade.py")
        return

    st.caption(
        "Três folds agrupados (GroupKFold) no conjunto de desenvolvimento "
        "(80 configurações). O teste final não foi reutilizado em nenhum ajuste. "
        "Cada fold treina um XGBoost com os hiperparâmetros já ajustados."
    )

    col1, col2 = st.columns(2)
    with col1:
        fig_s = heatmap_rank(detalhe, "rank_shap", "SHAP — rank por fold")
        st.plotly_chart(fig_s, width="stretch", config=PLOTLY_CONFIG, theme=None)
    with col2:
        fig_p = heatmap_rank(detalhe, "rank_permutacao", "Permutação — rank por fold")
        st.plotly_chart(fig_p, width="stretch", config=PLOTLY_CONFIG, theme=None)

    st.markdown("#### Resumo da estabilidade")
    tabela = resumo[[
        "feature", "rank_shap_medio", "rank_shap_desvio",
        "rank_permutacao_medio", "rank_permutacao_desvio",
        "freq_top2_shap", "freq_top2_permutacao",
    ]].rename(columns={
        "feature": "Entrada",
        "rank_shap_medio": "Rank SHAP médio",
        "rank_shap_desvio": "Desvio SHAP",
        "rank_permutacao_medio": "Rank perm. médio",
        "rank_permutacao_desvio": "Desvio perm.",
        "freq_top2_shap": "Freq. top-2 SHAP",
        "freq_top2_permutacao": "Freq. top-2 perm.",
    })
    st.dataframe(
        tabela.style.format({
            "Rank SHAP médio": "{:.2f}",
            "Desvio SHAP": "{:.2f}",
            "Rank perm. médio": "{:.2f}",
            "Desvio perm.": "{:.2f}",
            "Freq. top-2 SHAP": "{:.0%}",
            "Freq. top-2 perm.": "{:.0%}",
        }),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "A posição média e a frequência no top-2 resumem a repetibilidade. "
        "Q_ml_min é estável em primeiro lugar para volume; a disputa entre "
        "deltaP_mmHg e gamma depende do método, o que deve ser discutido como "
        "limitação da interpretação, não como evidência causal."
    )


tab_global, tab_local, tab_estab = st.tabs(
    ["Explicabilidade global", "Explicabilidade local", "Estabilidade"]
)

with tab_global:
    render_global()

with tab_local:
    render_local()

with tab_estab:
    render_estabilidade()

st.markdown("---")
st.caption(
    "Referência: Kamath & Liu (2021). SHAP, LIME e permutação descrevem o "
    "comportamento do modelo preditivo; não provam causalidade nem mecanismos "
    "físicos do CCO."
)
