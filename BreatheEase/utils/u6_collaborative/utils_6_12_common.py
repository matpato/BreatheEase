#########################################################################################
#                                                                                       #
#   BreatheEase Scholar                                                                 #
#   Dissertação de Mestrado em Engenharia Informática e de Computadores (MEIC)          #
#   ISEL - Instituto Superior de Engenharia de Lisboa                                   #
#                                                                                       #
#   @author:       Fábio Rainho                                                         #
#   @email:                                                                             #
#   @date:         23 MAR 2025                                                          #
#   @version:      1.0                                                                  #
#                                                                                       #
#   @supervisors:  Matilde Pós-de-Mina Pato, Nuno Miguel Soares Datia                   #
#   @license:      MIT (ver LICENSE.txt)                                                #
#                                                                                       #
#########################################################################################

"""
    Funções partilhadas por toda a fase colaborativa (fase 06).

    Objetivo: garantir que TODOS os scripts (treino, avaliação, recomendação, ensemble,
    artigos) constroem as matrizes, as máscaras e as listas da MESMA forma, evitando
    discrepâncias entre o que é avaliado e o que é entregue.

    Conteúdo:
        - sementes e reprodutibilidade
        - construção da matriz de interações (soma de duplicados) e máscara de itens "frios"
        - embeddings de itens independentes do modelo (para diversidade e MMR)
        - normalização de scores (rank / min-max) e seleção MMR
        - caminhos dos modelos e dos pesos do ensemble
        - escrita de JSON segura (NaN, tipos numpy)
"""
import os
import json
import random
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import sparse


#   Nomes usados para as diretorias dos modelos
CANONICAL_MODEL_NAMES = {
    'bpr':      'BPR',
    'wmf':      'WMF',
    'cdae':     'CDAE',
    'mostpop':  'MostPop',
    'random':   'Random',
    'itemknn':  'ItemKNN',
    'ensemble': 'Ensemble',
}


# ************************************************************************************* #
# *********************************   REPRODUTIBILIDADE   ***************************** #
# ************************************************************************************* #
def get_seed(cfg) -> Optional[int]:
    """
        Devolve a semente configurada (int >= 0) ou None se random_state < 0
        (modo aleatório, resultados variam entre execuções).
    """
    value = getattr(cfg, 'random_state', 42)
    if value is None:
        return None
    value = int(value)
    return value if value >= 0 else None


def set_global_seed(seed: Optional[int]) -> None:
    """Fixa as sementes de random, numpy e (se disponível) TensorFlow."""
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
    except Exception:
        pass


# ************************************************************************************* #
# ***********************************   CAMINHOS   ************************************ #
# ************************************************************************************* #
def canonical_model_name(model_type: str) -> str:
    return CANONICAL_MODEL_NAMES.get(str(model_type).lower(), str(model_type))


def get_model_dir(cfg, model_type: str) -> str:
    """
        Diretoria onde ficam modelo, avaliação e recomendações de um modelo.
        O ensemble usa a diretoria própria do ensemble.
    """
    if str(model_type).lower() == 'ensemble':
        return cfg.dir_06_collaborative_ensemble
    return os.path.join(cfg.dir_06_collaborative_model, canonical_model_name(model_type))


def get_model_path(cfg, model_type: str) -> str:
    """Caminho do ficheiro .npz (ou .h5) do modelo."""
    mt = str(model_type).lower()
    attr = f'path_06_collaborative_model_{mt}'
    if hasattr(cfg, attr):
        return getattr(cfg, attr)
    return os.path.join(get_model_dir(cfg, model_type), f'model_{mt}.npz')


def get_ensemble_weights_path(cfg) -> str:
    attr = 'path_06_collaborative_ensemble_weights_json_file'
    if hasattr(cfg, attr):
        return getattr(cfg, attr)
    return os.path.join(cfg.dir_06_collaborative_ensemble, 'ensemble_weights.json')


def get_validation_path(cfg) -> str:
    return cfg.path_06_collaborative_train_csv_file.replace('train.csv', 'validation.csv')


# ************************************************************************************* #
# ************************************   DADOS   ************************************** #
# ************************************************************************************* #
def load_mappings(cfg) -> Tuple[Dict, Dict]:
    with open(cfg.path_06_collaborative_user_mapping, 'rb') as f:
        user_to_idx = pickle.load(f)
    with open(cfg.path_06_collaborative_item_mapping, 'rb') as f:
        item_to_idx = pickle.load(f)
    return user_to_idx, item_to_idx


def read_split(path: str) -> pd.DataFrame:
    """Lê um CSV de split; devolve DataFrame vazio se não existir."""
    if path and os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame(columns=['user', 'item', 'user_idx', 'item_idx', 'rating', 'year'])


def build_interaction_matrix(df: pd.DataFrame, n_users: int, n_items: int,
                             binary: bool = False, dtype=np.float32) -> np.ndarray:
    """
        Matriz densa utilizador x item.
        Linhas duplicadas (mesmo utilizador/item em anos diferentes) são SOMADAS, tal como
        o scipy.sparse.csr_matrix usado no treino. (Antes, o ciclo com iterrows fazia
        sobrescrever, ficando só o último valor.)
    """
    matrix = np.zeros((n_users, n_items), dtype=dtype)
    if df is None or len(df) == 0:
        return matrix

    users = df['user_idx'].to_numpy(dtype=np.int64)
    items = df['item_idx'].to_numpy(dtype=np.int64)
    ok = (users >= 0) & (users < n_users) & (items >= 0) & (items < n_items)

    if binary or 'rating' not in df.columns:
        matrix[users[ok], items[ok]] = 1
    else:
        values = df['rating'].fillna(0).to_numpy(dtype=np.float64)
        np.add.at(matrix, (users[ok], items[ok]), values[ok])
    return matrix


def build_sparse_matrix(df: pd.DataFrame, n_users: int, n_items: int,
                        binary: bool = False) -> sparse.csr_matrix:
    """Versão esparsa de build_interaction_matrix (duplicados somados)."""
    if df is None or len(df) == 0:
        return sparse.csr_matrix((n_users, n_items), dtype=np.float32)
    values = np.ones(len(df), dtype=np.float32) if binary else df['rating'].fillna(0).to_numpy(dtype=np.float32)
    matrix = sparse.csr_matrix(
        (values, (df['user_idx'].to_numpy(), df['item_idx'].to_numpy())),
        shape=(n_users, n_items), dtype=np.float32
    )
    if binary:
        matrix.data = np.ones_like(matrix.data)
    return matrix


def load_train_matrix(cfg, n_users: int, n_items: int) -> np.ndarray:
    train_df = pd.read_csv(cfg.path_06_collaborative_train_csv_file)
    return build_interaction_matrix(train_df, n_users, n_items)


def get_cold_items_mask(train_matrix: np.ndarray, min_item_interactions: int) -> np.ndarray:
    """
        True para itens com menos de 'min_item_interactions' utilizadores distintos no TREINO.
        Esses itens não têm sinal para o modelo e não devem ser recomendados.
        Usada de forma idêntica na avaliação e na geração de recomendações.
    """
    counts = (train_matrix > 0).sum(axis=0)
    return counts < int(min_item_interactions)


# ************************************************************************************* #
# ***************************   EMBEDDINGS INDEPENDENTES DO MODELO   ****************** #
# ************************************************************************************* #
def build_item_embeddings(train_matrix: np.ndarray, dim: int = 64, seed: Optional[int] = 42) -> np.ndarray:
    """
        Embeddings de itens obtidos SÓ da matriz de treino (SVD truncada dos vetores
        item->utilizadores, normalizados). São iguais para todos os modelos, o que torna a
        métrica de diversidade comparável entre BPR, WMF, CDAE, baselines e ensemble.
    """
    from sklearn.decomposition import TruncatedSVD

    binary = (train_matrix > 0).astype(np.float32)
    items_by_users = sparse.csr_matrix(binary.T)
    norms = np.sqrt(np.asarray(items_by_users.multiply(items_by_users).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    items_by_users = sparse.diags(1.0 / norms) @ items_by_users

    n_components = int(max(2, min(dim, min(items_by_users.shape) - 1)))
    svd = TruncatedSVD(n_components=n_components, random_state=0 if seed is None else seed)
    return svd.fit_transform(items_by_users).astype(np.float32)


def cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normalized = embeddings / norms
    return (normalized @ normalized.T).astype(np.float32)


# ************************************************************************************* #
# *********************************   SCORES E MMR   ********************************** #
# ************************************************************************************* #
def rank_normalize_rows(scores: np.ndarray) -> np.ndarray:
    """Normaliza cada linha pela posição no ranking: 0 = pior item, 1 = melhor item."""
    n_rows, n_cols = scores.shape
    if n_cols <= 1:
        return np.zeros_like(scores, dtype=np.float32)
    order = np.argsort(scores, axis=1, kind='stable')
    ranks = np.empty((n_rows, n_cols), dtype=np.float32)
    rows = np.arange(n_rows)[:, None]
    ranks[rows, order] = np.arange(n_cols, dtype=np.float32)[None, :]
    return ranks / (n_cols - 1)


def minmax_rows(scores: np.ndarray) -> np.ndarray:
    """Normalização min-max por linha (linhas constantes ficam a 0.5)."""
    low = scores.min(axis=1, keepdims=True)
    high = scores.max(axis=1, keepdims=True)
    span = high - low
    out = np.where(span > 0, (scores - low) / np.where(span > 0, span, 1.0), 0.5)
    return out.astype(np.float32)


def mmr_select(scores: np.ndarray, item_similarity: np.ndarray, top_k: int,
               diversity_factor: float, pool_size: int = 200) -> np.ndarray:
    """
        Seleção MMR (Maximal Marginal Relevance) para UM utilizador.

        diversity_factor em [0, 1] = grau de diversificação:
            0 -> sem diversificação (top-k por relevância)
            1 -> diversidade máxima
        A relevância é normalizada (min-max) entre os candidatos, para o mesmo fator ter o
        mesmo significado em todos os modelos (BPR tem scores sem limite, CDAE usa sigmoid).

        scores: vetor com -inf nos itens excluídos (vistos / frios).
        pool_size: o MMR re-ordena apenas os 'pool_size' melhores candidatos (re-ranking do
                   top-N). Evita matrizes de similaridade de milhares x milhares por utilizador
                   e, com top_k=10, não altera o resultado de forma relevante.
    """
    candidates = np.where(np.isfinite(scores))[0]
    if len(candidates) == 0:
        return np.array([], dtype=np.int64)
    if pool_size and len(candidates) > pool_size:
        keep = np.argpartition(-scores[candidates], pool_size - 1)[:pool_size]
        candidates = candidates[keep]

    top_k = min(top_k, len(candidates))
    lam = 1.0 - float(np.clip(diversity_factor, 0.0, 1.0))

    cand_scores = scores[candidates].astype(np.float64)
    span = cand_scores.max() - cand_scores.min()
    relevance = (cand_scores - cand_scores.min()) / span if span > 0 else np.full(len(candidates), 0.5)

    sim = item_similarity[np.ix_(candidates, candidates)]
    max_sim = np.zeros(len(candidates))
    taken = np.zeros(len(candidates), dtype=bool)
    selected = []

    for _ in range(top_k):
        mmr = lam * relevance - (1.0 - lam) * max_sim
        mmr[taken] = -np.inf
        best = int(np.argmax(mmr))
        selected.append(candidates[best])
        taken[best] = True
        max_sim = np.maximum(max_sim, sim[:, best])

    return np.array(selected, dtype=np.int64)


def top_k_indices(scores: np.ndarray, top_k: int) -> np.ndarray:
    """Top-k de um vetor (com -inf nos excluídos), ordenado por score decrescente."""
    top_k = min(top_k, len(scores))
    idx = np.argpartition(-scores, top_k - 1)[:top_k]
    idx = idx[np.argsort(-scores[idx], kind='stable')]
    return idx[np.isfinite(scores[idx])]


# ************************************************************************************* #
# ***********************************   ENSEMBLE   ************************************ #
# ************************************************************************************* #
def save_ensemble_weights(cfg, weights: Dict[str, float], meta: Optional[Dict] = None) -> str:
    path = get_ensemble_weights_path(cfg)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {'weights': {k: float(v) for k, v in weights.items()}}
    if meta:
        payload.update(meta)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=4, ensure_ascii=False)
    return path


def load_ensemble_weights(cfg) -> Optional[Dict[str, float]]:
    path = get_ensemble_weights_path(cfg)
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        weights = data.get('weights', data)
        return {k: float(v) for k, v in weights.items()}
    except Exception:
        return None


# ************************************************************************************* #
# ************************************   JSON   *************************************** #
# ************************************************************************************* #
def sanitize_for_json(obj):
    """Converte tipos numpy e substitui NaN/Inf por None (JSON estrito)."""
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize_for_json(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return value if np.isfinite(value) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    return obj


def save_json(path: str, data, indent: int = 4) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(sanitize_for_json(data), f, indent=indent, ensure_ascii=False)


def load_json(path: str, default=None):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return default
