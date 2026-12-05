#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
06_xai_estabilidade.py — Estabilidade das explicações (Etapa 6 da Parte II)
==========================================================================
Projeto CCO-XAI  •  Universidade Federal de Ouro Preto (UFOP)

Repete a análise de importância em três divisões agrupadas (GroupKFold) do
conjunto de desenvolvimento (80 configurações), SEM reutilizar o teste final.
Para cada fold, treina um XGBoost com os hiperparâmetros já ajustados e calcula:
  - importância por permutação no fold de validação;
  - importância média |SHAP| no fold de validação.

Compara rankings (posição média e frequência no top-2) para volume_mm3 e
raio_root_mm.

Saídas em ../resultados/tabelas/ e ../resultados/figuras/.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold

from xai_common import (
    CORES,
    FEATURES,
    GROUP_COL,
    TARGET_LABELS,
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
N_FOLDS = 3
N_REPEATS = 20


def analisar_fold(modelo_base, X, y, grupos, fold: int) -> list[dict]:
    """Treina um fold agrupado e registra importâncias SHAP e por permutação."""
    gkf = GroupKFold(n_splits=N_FOLDS)
    divisoes = list(gkf.split(X, y, groups=grupos))
    tr, va = divisoes[fold - 1]

    modelo = clone(modelo_base)
    modelo.fit(X.iloc[tr], y.iloc[tr])

    X_val, y_val = X.iloc[va], y.iloc[va]

    perm = permutation_importance(
        modelo,
        X_val,
        y_val,
        scoring="neg_mean_absolute_error",
        n_repeats=N_REPEATS,
        random_state=42 + fold,
        n_jobs=1,
    )
    perm_rank = pd.Series(perm.importances_mean).rank(ascending=False, method="min")

    explainer = shap.TreeExplainer(modelo)
    valores_shap = np.asarray(explainer.shap_values(X_val))
    shap_abs = np.abs(valores_shap).mean(axis=0)
    shap_rank = pd.Series(shap_abs).rank(ascending=False, method="min")

    registros = []
    for i, feature in enumerate(FEATURES):
        registros.append({
            "fold": fold,
            "feature": feature,
            "n_treino": len(tr),
            "n_validacao": len(va),
            "perm_importance": float(perm.importances_mean[i]),
            "perm_std": float(perm.importances_std[i]),
            "rank_permutacao": int(perm_rank.iloc[i]),
            "shap_mean_abs": float(shap_abs[i]),
            "rank_shap": int(shap_rank.iloc[i]),
        })
    return registros


def agregar(detalhe: pd.DataFrame, target: str) -> pd.DataFrame:
    """Resume posição média e frequência no top-2 por entrada."""
    resumo = (
        detalhe.groupby("feature")
        .agg(
            rank_shap_medio=("rank_shap", "mean"),
            rank_shap_desvio=("rank_shap", "std"),
            rank_permutacao_medio=("rank_permutacao", "mean"),
            rank_permutacao_desvio=("rank_permutacao", "std"),
            shap_mean_abs=("shap_mean_abs", "mean"),
            perm_importance=("perm_importance", "mean"),
            freq_top2_shap=("rank_shap", lambda s: float((s <= 2).mean())),
            freq_top2_permutacao=("rank_permutacao", lambda s: float((s <= 2).mean())),
        )
        .reset_index()
    )
    resumo = resumo.sort_values("rank_shap_medio").reset_index(drop=True)
    salvar_tabela(resumo, f"estabilidade_{slug_target(target)}.csv")
    return resumo


def figura_estabilidade(detalhe: pd.DataFrame, target: str) -> None:
    """Heatmap dos rankings por fold (SHAP e permutação)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ax, coluna, titulo in [
        (axes[0], "rank_shap", "SHAP (|valor| médio)"),
        (axes[1], "rank_permutacao", "Permutação (ΔMAE)"),
    ]:
        matriz = (
            detalhe.pivot(index="feature", columns="fold", values=coluna)
            .reindex(FEATURES)
        )
        imagem = ax.imshow(matriz.to_numpy(), cmap="Reds_r", vmin=1, vmax=len(FEATURES))
        ax.set_xticks(range(matriz.shape[1]))
        ax.set_xticklabels([f"Fold {c}" for c in matriz.columns])
        ax.set_yticks(range(matriz.shape[0]))
        ax.set_yticklabels(matriz.index)
        ax.set_title(titulo)
        ax.grid(False)
        for i in range(matriz.shape[0]):
            for j in range(matriz.shape[1]):
                valor = int(matriz.iloc[i, j])
                cor = "white" if valor <= 2 else CORES["tinta"]
                ax.text(j, i, str(valor), ha="center", va="center",
                        fontsize=11, fontweight="bold", color=cor)
        fig.colorbar(imagem, ax=ax, ticks=range(1, len(FEATURES) + 1),
                     label="Posição no ranking (1 = mais importante)")

    fig.suptitle(
        f"Estabilidade dos rankings — {TARGET_LABELS[target]} · "
        f"{N_FOLDS} folds agrupados no desenvolvimento",
        fontsize=12, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    salvar_figura(fig, f"xai_estabilidade_{slug_target(target)}.png")


def executar_target(df_dev: pd.DataFrame, target: str) -> pd.DataFrame:
    """Executa a análise de estabilidade para um alvo."""
    print(f"\n--- Alvo: {TARGET_LABELS[target]} ---")
    X = df_dev[FEATURES]
    y = df_dev[target]
    grupos = df_dev[GROUP_COL]

    modelo_base = carregar_modelo(MODELO_XAI, target)
    registros = []
    for fold in range(1, N_FOLDS + 1):
        print(f"   Fold {fold}/{N_FOLDS}...")
        registros.extend(analisar_fold(modelo_base, X, y, grupos, fold))

    detalhe = pd.DataFrame(registros)
    salvar_tabela(detalhe, f"estabilidade_{slug_target(target)}_detalhe.csv")
    resumo = agregar(detalhe, target)
    figura_estabilidade(detalhe, target)

    print(resumo[["feature", "rank_shap_medio", "rank_permutacao_medio",
                  "freq_top2_shap", "freq_top2_permutacao"]].to_string(index=False))
    return resumo


def main() -> None:
    print("=" * 70)
    print("  SCRIPT 06 — Estabilidade das explicações (3 folds agrupados)")
    print("=" * 70)

    configurar_estilo()
    garantir_diretorios()

    df = carregar_dados()
    df_train, df_test, _, _ = reconstruir_split(df)
    print(f"Desenvolvimento: {df_train[GROUP_COL].nunique()} configurações "
          f"({len(df_train)} árvores) | Teste final intocado: "
          f"{df_test[GROUP_COL].nunique()} configurações ({len(df_test)} árvores)")

    for target in ["volume_mm3", "raio_root_mm"]:
        executar_target(df_train, target)

    print("\n" + "=" * 70)
    print("OK - Análise de estabilidade concluída.")
    print("=" * 70)


if __name__ == "__main__":
    main()
