#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
04_xai_global.py — Explicabilidade global (Etapa 4 da Parte II)
==============================================================
Projeto CCO-XAI  •  Universidade Federal de Ouro Preto (UFOP)

Para o modelo XGBoost selecionado (volume_mm3), produz:
  1. SHAP: importância média absoluta (bar), beeswarm/summary e dependência.
  2. Importância por permutação no conjunto de teste (com repetições).
  3. PDP/ICE para as entradas mais relevantes nos dois rankings (até três).
  4. Comparação de rankings SHAP × permutação.
E, para raio_root_mm, ao menos a importância global (SHAP + permutação).

Saídas em ../resultados/tabelas/ e ../resultados/figuras/.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import partial_dependence, permutation_importance

from xai_common import (
    CORES,
    FEATURES,
    TARGET_LABELS,
    TARGET_UNITS,
    carregar_dados,
    carregar_modelo,
    configurar_estilo,
    garantir_diretorios,
    reconstruir_split,
    salvar_figura,
    salvar_tabela,
    slug_target,
)

MODELO_XAI = "xgboost"
ALVO_PRINCIPAL = "volume_mm3"
N_REPEATS = 30
N_ICE = 60


# ── SHAP ────────────────────────────────────────────────────────────────────

def calcular_shap(modelo, X: pd.DataFrame):
    """Retorna (explainer, matriz de valores SHAP, valor base)."""
    explainer = shap.TreeExplainer(modelo)
    valores = np.asarray(explainer.shap_values(X))
    base = float(np.ravel(explainer.expected_value)[0])
    return explainer, valores, base


def salvar_shap_tabelas(target: str, X: pd.DataFrame, valores: np.ndarray,
                        base: float, predicoes: np.ndarray) -> pd.DataFrame:
    """Salva a matriz SHAP e a importância média absoluta por entrada."""
    slug = slug_target(target)

    df_valores = X.reset_index(drop=True).copy()
    for i, feature in enumerate(FEATURES):
        df_valores[f"shap_{feature}"] = valores[:, i]
    df_valores["valor_base"] = base
    df_valores["predicao"] = predicoes
    salvar_tabela(df_valores, f"xai_shap_valores_{slug}.csv")

    importancia = pd.DataFrame({
        "feature": FEATURES,
        "mean_abs_shap": np.abs(valores).mean(axis=0),
        "mean_shap": valores.mean(axis=0),
    })
    importancia = importancia.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    importancia["rank_shap"] = np.arange(1, len(importancia) + 1)
    salvar_tabela(importancia, f"xai_shap_importancia_{slug}.csv")
    return importancia


def figura_shap_bar(importancia: pd.DataFrame, target: str) -> None:
    """Gráfico de barras horizontais da importância média absoluta (SHAP)."""
    ordem = importancia.sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    barras = ax.barh(ordem["feature"], ordem["mean_abs_shap"], color=CORES["primaria"])
    ax.bar_label(barras, fmt="%.1f", padding=3, fontsize=8, color=CORES["tinta"])
    ax.set_xlabel("Importância média |SHAP|")
    ax.set_title(f"SHAP — importância global · {TARGET_LABELS[target]}")
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.15)
    salvar_figura(fig, f"xai_shap_bar_{slug_target(target)}.png")


def figura_shap_beeswarm(valores: np.ndarray, X: pd.DataFrame, target: str) -> None:
    """Beeswarm/summary SHAP (pontos por árvore do conjunto de teste)."""
    shap.summary_plot(valores, X, feature_names=FEATURES, show=False, plot_size=(8, 4.2))
    fig = plt.gcf()
    fig.suptitle(f"SHAP — beeswarm · {TARGET_LABELS[target]}", fontsize=12, fontweight="bold")
    salvar_figura(fig, f"xai_shap_beeswarm_{slug_target(target)}.png")


def figura_shap_dependencia(valores: np.ndarray, X: pd.DataFrame,
                            feature: str, target: str) -> None:
    """Gráfico de dependência SHAP para uma entrada."""
    shap.dependence_plot(feature, valores, X, feature_names=FEATURES, show=False)
    fig = plt.gcf()
    fig.suptitle(
        f"SHAP — dependência de {feature} · {TARGET_LABELS[target]}",
        fontsize=12, fontweight="bold",
    )
    salvar_figura(fig, f"xai_shap_dependencia_{feature}_{slug_target(target)}.png")


# ── Importância por permutação ──────────────────────────────────────────────

def calcular_permutacao(modelo, X: pd.DataFrame, y: pd.Series, target: str) -> pd.DataFrame:
    """Importância por permutação no conjunto de teste (perda de MAE)."""
    resultado = permutation_importance(
        modelo,
        X,
        y,
        scoring="neg_mean_absolute_error",
        n_repeats=N_REPEATS,
        random_state=42,
        n_jobs=1,
    )
    df = pd.DataFrame({
        "feature": FEATURES,
        "importance_mean": resultado.importances_mean,
        "importance_std": resultado.importances_std,
    })
    df = df.sort_values("importance_mean", ascending=False).reset_index(drop=True)
    df["rank_permutacao"] = np.arange(1, len(df) + 1)
    salvar_tabela(df, f"xai_permutacao_{slug_target(target)}.csv")
    return df


def figura_permutacao(df: pd.DataFrame, target: str) -> None:
    """Barras horizontais da importância por permutação, com desvio padrão."""
    ordem = df.sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.barh(
        ordem["feature"], ordem["importance_mean"],
        xerr=ordem["importance_std"], color=CORES["teal"],
        error_kw={"ecolor": CORES["tinta"], "elinewidth": 1, "capsize": 3},
    )
    ax.set_xlabel(f"Aumento de MAE após permutar ({TARGET_UNITS[target]})")
    ax.set_title(f"Permutação — {TARGET_LABELS[target]} · teste (n_repeats={N_REPEATS})")
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.15)
    salvar_figura(fig, f"xai_permutacao_{slug_target(target)}.png")


# ── PDP / ICE ───────────────────────────────────────────────────────────────

def pdp_ice(modelo, X: pd.DataFrame, feature: str, target: str) -> None:
    """Salva dados e figura de PDP (média) + curvas ICE individuais."""
    resultado = partial_dependence(
        modelo, X, [feature], kind="both", grid_resolution=40,
        response_method="auto",
    )
    grade = np.asarray(resultado["grid_values"][0])
    media = np.asarray(resultado["average"][0])
    individuais = np.asarray(resultado["individual"][0])

    # Subamostra determinística das curvas ICE para não poluir a figura
    n_ice = min(N_ICE, individuais.shape[0])
    idx = np.linspace(0, individuais.shape[0] - 1, n_ice).astype(int)
    individuais = individuais[idx]

    df = pd.DataFrame({"grid": grade, "pdp_media": media})
    for j in range(individuais.shape[0]):
        df[f"ice_{j}"] = individuais[j]
    salvar_tabela(df, f"xai_pdp_ice_{feature}_{slug_target(target)}.csv")

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for j in range(individuais.shape[0]):
        ax.plot(grade, individuais[j], color=CORES["cinza"], linewidth=0.5, alpha=0.18)
    ax.plot(grade, media, color=CORES["primaria"], linewidth=2.4, label="PDP (média)")
    ax.set_xlabel(feature)
    ax.set_ylabel(f"Predição de {TARGET_LABELS[target]}")
    ax.set_title(f"PDP e ICE — efeito de {feature}")
    ax.legend(loc="best")
    salvar_figura(fig, f"xai_pdp_ice_{feature}_{slug_target(target)}.png")


# ── Comparação SHAP × permutação ────────────────────────────────────────────

def comparar_rankings(shap_imp: pd.DataFrame, perm_imp: pd.DataFrame) -> pd.DataFrame:
    """Tabela e figura comparando os rankings SHAP e de permutação."""
    comp = shap_imp[["feature", "mean_abs_shap", "rank_shap"]].merge(
        perm_imp[["feature", "importance_mean", "rank_permutacao"]], on="feature"
    )
    comp["shap_norm"] = comp["mean_abs_shap"] / comp["mean_abs_shap"].max()
    comp["perm_norm"] = comp["importance_mean"] / comp["importance_mean"].max()
    comp = comp.sort_values("rank_shap").reset_index(drop=True)
    salvar_tabela(comp, "xai_ranking_comparacao_volume.csv")

    ordem = comp.sort_values("shap_norm")
    y = np.arange(len(ordem))
    altura = 0.38
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.barh(y + altura / 2, ordem["shap_norm"], height=altura,
            color=CORES["primaria"], label="SHAP (|valor| médio)")
    ax.barh(y - altura / 2, ordem["perm_norm"], height=altura,
            color=CORES["teal"], label="Permutação (ΔMAE)")
    ax.set_yticks(y)
    ax.set_yticklabels(ordem["feature"])
    ax.set_xlabel("Importância normalizada (1 = maior)")
    ax.set_title("Comparação de rankings — volume_mm3")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    salvar_figura(fig, "xai_comparacao_importancia_volume.png")
    return comp


# ── Execução principal ──────────────────────────────────────────────────────

def main() -> None:
    print("=" * 70)
    print("  SCRIPT 04 — Explicabilidade global (SHAP / Permutação / PDP-ICE)")
    print("=" * 70)

    configurar_estilo()
    garantir_diretorios()

    df = carregar_dados()
    _, df_test, _, _ = reconstruir_split(df)
    X_test = df_test[FEATURES]

    # ── Alvo principal: volume_mm3 (XGBoost) ───────────────────────────────
    print(f"\n[1] SHAP e permutação — {ALVO_PRINCIPAL}")
    modelo_vol = carregar_modelo(MODELO_XAI, ALVO_PRINCIPAL)
    y_test_vol = df_test[ALVO_PRINCIPAL]
    pred_vol = modelo_vol.predict(X_test)

    _, shap_vol, base_vol = calcular_shap(modelo_vol, X_test)
    shap_imp_vol = salvar_shap_tabelas(ALVO_PRINCIPAL, X_test, shap_vol, base_vol, pred_vol)
    figura_shap_bar(shap_imp_vol, ALVO_PRINCIPAL)
    figura_shap_beeswarm(shap_vol, X_test, ALVO_PRINCIPAL)

    top_shap = shap_imp_vol["feature"].head(2).tolist()
    for feature in top_shap:
        figura_shap_dependencia(shap_vol, X_test, feature, ALVO_PRINCIPAL)

    perm_vol = calcular_permutacao(modelo_vol, X_test, y_test_vol, ALVO_PRINCIPAL)
    figura_permutacao(perm_vol, ALVO_PRINCIPAL)

    print("\n[2] PDP/ICE — volume_mm3")
    top_perm = perm_vol["feature"].head(2).tolist()
    # Cobre as entradas mais relevantes nos dois rankings (até três curvas).
    features_pdp = list(dict.fromkeys(top_shap + top_perm))[:3]
    for feature in features_pdp:
        pdp_ice(modelo_vol, X_test, feature, ALVO_PRINCIPAL)

    print("\n[3] Comparação de rankings — volume_mm3")
    comp = comparar_rankings(shap_imp_vol, perm_vol)
    print(comp[["feature", "rank_shap", "rank_permutacao"]].to_string(index=False))

    # ── Alvo secundário: raio_root_mm (importância global) ─────────────────
    print(f"\n[4] SHAP e permutação — raio_root_mm")
    modelo_raio = carregar_modelo(MODELO_XAI, "raio_root_mm")
    y_test_raio = df_test["raio_root_mm"]
    pred_raio = modelo_raio.predict(X_test)

    _, shap_raio, base_raio = calcular_shap(modelo_raio, X_test)
    shap_imp_raio = salvar_shap_tabelas(
        "raio_root_mm", X_test, shap_raio, base_raio, pred_raio
    )
    figura_shap_bar(shap_imp_raio, "raio_root_mm")
    figura_shap_beeswarm(shap_raio, X_test, "raio_root_mm")

    perm_raio = calcular_permutacao(modelo_raio, X_test, y_test_raio, "raio_root_mm")
    figura_permutacao(perm_raio, "raio_root_mm")

    print("\n" + "=" * 70)
    print("OK - Explicabilidade global concluída.")
    print("=" * 70)


if __name__ == "__main__":
    main()
