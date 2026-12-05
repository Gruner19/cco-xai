#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
05_xai_local.py — Explicabilidade local (Etapa 5 da Parte II)
=============================================================
Projeto CCO-XAI  •  Universidade Federal de Ouro Preto (UFOP)

Seleciona duas árvores do conjunto de teste (menor e maior volume observado),
gera explicações locais com SHAP (waterfall) e LIME (aproximação tabular) e
compara as duas técnicas para cada caso.

Saídas em ../resultados/tabelas/ e ../resultados/figuras/.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from xai_common import (
    CORES,
    FEATURES,
    carregar_dados,
    carregar_modelo,
    configurar_estilo,
    garantir_diretorios,
    reconstruir_split,
    salvar_figura,
    salvar_tabela,
)

MODELO_XAI = "xgboost"
ALVO = "volume_mm3"
NUM_SAMPLES_LIME = 5000


# ── Seleção dos casos ───────────────────────────────────────────────────────

def selecionar_casos(df_test: pd.DataFrame):
    """
    Critério documentado: entre as 100 árvores do teste final, escolhem-se a
    de menor e a de maior volume_mm3 observado. Isso contrasta os extremos da
    distribuição e facilita a comparação das narrativas locais.
    """
    ordem = df_test[ALVO].argsort()
    pos_baixo = int(ordem.iloc[0])
    pos_alto = int(ordem.iloc[-1])
    return pos_baixo, pos_alto


def registrar_casos(df_test, X_test, predicoes, pos_baixo, pos_alto) -> pd.DataFrame:
    """Salva metadados dos dois casos (identificação e valores)."""
    registros = []
    for caso, pos in [("baixo", pos_baixo), ("alto", pos_alto)]:
        linha = df_test.iloc[pos]
        registro = {
            "caso": caso,
            "criterio": "menor volume observado" if caso == "baixo" else "maior volume observado",
            "id_arvore": int(linha["id_arvore"]),
            "id_configuracao": int(linha["id_configuracao"]),
            "seed": int(linha["seed"]),
            "volume_observado_mm3": float(linha[ALVO]),
            "volume_previsto_mm3": float(predicoes[pos]),
        }
        for feature in FEATURES:
            registro[feature] = float(X_test.iloc[pos][feature])
        registros.append(registro)
    df_casos = pd.DataFrame(registros)
    salvar_tabela(df_casos, "xai_casos_locais.csv")
    return df_casos


# ── SHAP local ──────────────────────────────────────────────────────────────

def shap_local(explainer, X_test, pos: int, caso: str) -> pd.DataFrame:
    """Waterfall SHAP e tabela de contribuições para um caso."""
    explicacao = explainer(X_test)
    exp_caso = explicacao[pos]

    contribuicoes = pd.DataFrame({
        "feature": FEATURES,
        "valor": np.asarray(exp_caso.data, dtype=float),
        "shap": np.asarray(exp_caso.values, dtype=float),
    })
    contribuicoes["valor_base"] = float(np.ravel(exp_caso.base_values)[0])
    contribuicoes["predicao"] = float(exp_caso.base_values + exp_caso.values.sum())
    salvar_tabela(contribuicoes, f"xai_shap_local_caso_{caso}.csv")

    shap.plots.waterfall(exp_caso, max_display=len(FEATURES), show=False)
    fig = plt.gcf()
    fx = float(np.ravel(exp_caso.base_values)[0] + np.sum(exp_caso.values))
    # Em versões recentes de SHAP/Matplotlib os dois ticks de f(x) colapsam e
    # o rótulo "f(x)" some; reposicionamos o valor final manualmente.
    for ax in fig.axes:
        rotulos = ax.get_xticklabels()
        if len(rotulos) == 2 and "=" in rotulos[0].get_text() and "=" in rotulos[1].get_text():
            ax.set_xticks([])
            ax.text(1.0, 1.03, f"$f(x) = {fx:.3f}$", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=12)
    salvar_figura(fig, f"xai_shap_waterfall_caso_{caso}.png")
    return contribuicoes


# ── LIME local ──────────────────────────────────────────────────────────────

def _feature_da_condicao(condicao: str) -> str:
    """Mapeia a condição textual do LIME para o nome da entrada."""
    for feature in FEATURES:
        if feature in condicao:
            return feature
    return "desconhecida"


def lime_local(explainer_lime, modelo, X_test, pos: int, caso: str) -> pd.DataFrame:
    """Explicação LIME tabular e figura de barras para um caso."""
    instancia = X_test.iloc[pos].to_numpy()
    exp = explainer_lime.explain_instance(
        instancia,
        modelo.predict,
        num_features=len(FEATURES),
        num_samples=NUM_SAMPLES_LIME,
        labels=(0,),
    )

    registros = []
    for condicao, peso in exp.as_list():
        registros.append({
            "caso": caso,
            "feature": _feature_da_condicao(condicao),
            "condicao_lime": condicao,
            "peso_lime": float(peso),
        })
    df_lime = pd.DataFrame(registros)
    df_lime["score_local"] = float(exp.score)
    df_lime["intercepto"] = float(exp.intercept[0])
    df_lime["predicao_local"] = float(exp.predicted_value)
    salvar_tabela(df_lime, f"xai_lime_local_caso_{caso}.csv")

    ordem = df_lime.reindex(df_lime["peso_lime"].abs().sort_values().index)
    cores = [CORES["primaria"] if v >= 0 else CORES["teal"] for v in ordem["peso_lime"]]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    barras = ax.barh(ordem["condicao_lime"], ordem["peso_lime"], color=cores)
    ax.bar_label(barras, fmt="%+.1f", padding=3, fontsize=8, color=CORES["tinta"])
    ax.axvline(0, color=CORES["tinta"], linewidth=1)
    ax.set_xlabel("Peso local do LIME (contribuição para o volume previsto)")
    ax.set_title(
        f"LIME — caso {caso} · R² local = {exp.score:.2f}",
        fontsize=12, fontweight="bold",
    )
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.18)
    salvar_figura(fig, f"xai_lime_local_caso_{caso}.png")
    return df_lime


# ── Comparação SHAP × LIME ──────────────────────────────────────────────────

def comparar_local(shap_baixo, shap_alto, lime_baixo, lime_alto) -> pd.DataFrame:
    """Consolida contribuições SHAP e pesos LIME por caso e entrada."""
    partes = []
    for caso, shap_df, lime_df in [
        ("baixo", shap_baixo, lime_baixo),
        ("alto", shap_alto, lime_alto),
    ]:
        shap_sel = shap_df[["feature", "valor", "shap"]].rename(columns={"shap": "shap_local"})
        lime_sel = lime_df[["feature", "condicao_lime", "peso_lime"]].drop_duplicates("feature")
        merged = shap_sel.merge(lime_sel, on="feature", how="left")
        merged.insert(0, "caso", caso)
        partes.append(merged)
    comp = pd.concat(partes, ignore_index=True)
    salvar_tabela(comp, "xai_local_comparacao.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), sharey="row")
    for linha, (caso, shap_df, lime_df) in enumerate([
        ("baixo", shap_baixo, lime_baixo),
        ("alto", shap_alto, lime_alto),
    ]):
        ordem_shap = shap_df.reindex(shap_df["shap"].abs().sort_values().index)
        ax_s = axes[linha, 0]
        cores_s = [CORES["primaria"] if v >= 0 else CORES["teal"] for v in ordem_shap["shap"]]
        ax_s.barh(ordem_shap["feature"], ordem_shap["shap"], color=cores_s)
        ax_s.axvline(0, color=CORES["tinta"], linewidth=1)
        ax_s.set_title(f"SHAP — caso {caso}")
        ax_s.set_xlabel("Contribuição SHAP (mm³)")

        ordem_lime = lime_df.reindex(lime_df["peso_lime"].abs().sort_values().index)
        ax_l = axes[linha, 1]
        cores_l = [CORES["primaria"] if v >= 0 else CORES["teal"] for v in ordem_lime["peso_lime"]]
        ax_l.barh(ordem_lime["feature"], ordem_lime["peso_lime"], color=cores_l)
        ax_l.axvline(0, color=CORES["tinta"], linewidth=1)
        ax_l.set_title(f"LIME — caso {caso}")
        ax_l.set_xlabel("Peso local (mm³)")

    fig.suptitle("Comparação local: SHAP × LIME (volume_mm3)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    salvar_figura(fig, "xai_local_shap_vs_lime.png")
    return comp


# ── Execução principal ──────────────────────────────────────────────────────

def main() -> None:
    print("=" * 70)
    print("  SCRIPT 05 — Explicabilidade local (SHAP waterfall + LIME)")
    print("=" * 70)

    configurar_estilo()
    garantir_diretorios()

    df = carregar_dados()
    df_train, df_test, _, _ = reconstruir_split(df)
    X_train = df_train[FEATURES]
    X_test = df_test[FEATURES]

    modelo = carregar_modelo(MODELO_XAI, ALVO)
    predicoes = modelo.predict(X_test)

    pos_baixo, pos_alto = selecionar_casos(df_test)
    df_casos = registrar_casos(df_test, X_test, predicoes, pos_baixo, pos_alto)
    print("\nCasos selecionados:")
    print(df_casos[["caso", "id_arvore", "id_configuracao", "seed",
                    "volume_observado_mm3", "volume_previsto_mm3"]].to_string(index=False))

    # SHAP
    explainer = shap.TreeExplainer(modelo)
    shap_baixo = shap_local(explainer, X_test, pos_baixo, "baixo")
    shap_alto = shap_local(explainer, X_test, pos_alto, "alto")

    # LIME
    explainer_lime = LimeTabularExplainer(
        X_train.to_numpy(),
        feature_names=FEATURES,
        mode="regression",
        discretize_continuous=True,
        random_state=42,
    )
    lime_baixo = lime_local(explainer_lime, modelo, X_test, pos_baixo, "baixo")
    lime_alto = lime_local(explainer_lime, modelo, X_test, pos_alto, "alto")

    print("\nComparação SHAP × LIME:")
    comp = comparar_local(shap_baixo, shap_alto, lime_baixo, lime_alto)
    print(comp[["caso", "feature", "shap_local", "peso_lime"]].to_string(index=False))

    print("\n" + "=" * 70)
    print("OK - Explicabilidade local concluída.")
    print("=" * 70)


if __name__ == "__main__":
    main()
