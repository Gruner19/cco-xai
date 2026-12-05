#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
xai_common.py — Utilitários compartilhados dos scripts de XAI (Parte II)
=======================================================================
Projeto CCO-XAI  •  Universidade Federal de Ouro Preto (UFOP)

Centraliza caminhos, constantes, carregamento de dados/modelos e o estilo
visual usado pelos scripts 04 (global), 05 (local) e 06 (estabilidade).
"""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# ── Caminhos (relativos à raiz do repositório) ──────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
DATA_PATH = ROOT_DIR / "dados" / "banco_CCO_XAI_final_500_arvores.csv"
MODELS_DIR = ROOT_DIR / "modelos"
FIGURAS_DIR = ROOT_DIR / "resultados" / "figuras"
TABELAS_DIR = ROOT_DIR / "resultados" / "tabelas"

# ── Constantes do estudo ────────────────────────────────────────────────────
FEATURES = ["deltaP_mmHg", "gamma", "Q_ml_min", "Nterm"]
TARGETS = ["volume_mm3", "raio_root_mm"]
GROUP_COL = "id_configuracao"
RANDOM_STATE = 42
DPI = 150

TARGET_LABELS = {
    "volume_mm3": "volume_mm3 (V_intra)",
    "raio_root_mm": "raio_root_mm (r_root)",
}
TARGET_UNITS = {"volume_mm3": "mm³", "raio_root_mm": "mm"}
TARGET_SLUG = {"volume_mm3": "volume", "raio_root_mm": "raio"}

FEATURE_LABELS = {
    "deltaP_mmHg": "ΔP (mmHg)",
    "gamma": "γ (adim.)",
    "Q_ml_min": "Q_perf (mL/min)",
    "Nterm": "N_term",
}

# ── Paleta institucional (coerente com o dashboard) ─────────────────────────
CORES = {
    "primaria": "#8C1D24",
    "tinta": "#14233C",
    "teal": "#2F6F6B",
    "areia": "#A98F6F",
    "cinza": "#6B7280",
    "borda": "#E5E7EB",
}
PALETA = [CORES["primaria"], CORES["tinta"], CORES["teal"], CORES["areia"]]


def garantir_diretorios() -> None:
    """Cria os diretórios de saída caso não existam."""
    FIGURAS_DIR.mkdir(parents=True, exist_ok=True)
    TABELAS_DIR.mkdir(parents=True, exist_ok=True)


def carregar_dados() -> pd.DataFrame:
    """Carrega o banco oficial de 500 árvores CCO."""
    df = pd.read_csv(DATA_PATH, encoding="utf-8")
    return df


def reconstruir_split(df: pd.DataFrame):
    """
    Reconstrói a divisão agrupada do 02_modelos.py (GroupShuffleSplit,
    test_size=0.2, random_state=42). Retorna as fatias de treino e teste
    já com todas as colunas originais (incluindo id_arvore/seed), o que
    permite identificar os casos do teste final.
    """
    X = df[FEATURES]
    groups = df[GROUP_COL]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss.split(X, groups=groups))
    df_train = df.iloc[train_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].reset_index(drop=True)
    return df_train, df_test, train_idx, test_idx


def carregar_modelo(nome: str, target: str):
    """Carrega um modelo serializado (ex.: 'xgboost', 'volume_mm3')."""
    caminho = MODELS_DIR / f"{nome}_{target}.joblib"
    if not caminho.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado: {caminho}. Execute scripts/02_modelos.py."
        )
    return joblib.load(caminho)


def configurar_estilo() -> None:
    """Aplica um estilo Matplotlib sóbrio e consistente nas figuras."""
    plt.rcParams.update({
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#D1D5DB",
        "axes.grid": True,
        "grid.color": CORES["borda"],
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "legend.frameon": False,
    })


def salvar_tabela(df: pd.DataFrame, nome: str) -> Path:
    """Salva um DataFrame em resultados/tabelas com UTF-8-SIG."""
    garantir_diretorios()
    caminho = TABELAS_DIR / nome
    df.to_csv(caminho, index=False, encoding="utf-8-sig")
    print(f"[SALVO] {caminho}")
    return caminho


def salvar_figura(fig, nome: str) -> Path:
    """Salva uma figura Matplotlib em resultados/figuras."""
    garantir_diretorios()
    caminho = FIGURAS_DIR / nome
    fig.savefig(caminho, dpi=DPI)
    plt.close(fig)
    print(f"[SALVO] {caminho}")
    return caminho


def slug_target(target: str) -> str:
    """Nome curto do alvo usado nos arquivos (volume/raio)."""
    return TARGET_SLUG[target]
