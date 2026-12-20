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

import numpy as np
import pandas as pd
from scipy import sparse
import os
import time
import implicit

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print
from utils.u6_collaborative.utils_6_12_common import (
    get_seed, load_mappings, build_sparse_matrix, get_model_path
)

"""
    A implementação manual do ALS colapsava para rank ~1. Usa-se a biblioteca 'implicit'
    (ALS de Hu, Koren & Volinsky, 2008). Requer implicit==0.7.0.
"""
class WMFModel:
    """
        Inicializa o modelo WMF (ALS via biblioteca implicit)
    """
    def __init__(self, config: MyConfiguration):
        self.cfg = config

        self.n_users    =   0
        self.n_items    =   0

        self.user_factors   =   None
        self.item_factors   =   None

    """
        Treina o modelo WMF usando ALS da biblioteca implicit
    """
    def train(self, interaction_matrix: sparse.csr_matrix, factors: int = None, iterations: int = None,
              alpha: float = None, reg: float = None):
        path_log    =   self.cfg.path_log
        log_and_print(path_log, "A treinar modelo WMF...", "normal")
        start_time = time.time()

        if factors is None:
            factors     =   self.cfg.wmf_factors
        if iterations is None:
            iterations  =   self.cfg.wmf_iterations
        if alpha is None:
            alpha       =   self.cfg.wmf_alpha
        if reg is None:
            reg         =   self.cfg.wmf_reg

        use_log1p   =   bool(getattr(self.cfg, 'wmf_use_log1p', True))

        message =   (
            f"Parâmetros: factors={factors}, iterations={iterations}, alpha={alpha}, "
            f"reg={reg}, log1p={use_log1p}"
        )
        log_and_print(path_log, message, "info")

        #   Semente: random_state >= 0 -> reprodutível; < 0 -> aleatório (implicit aceita None)
        random_state    =   get_seed(self.cfg)
        if random_state is not None:
            message =   f"Semente aleatória fixa (reprodutível): {random_state}"
        else:
            message =   "Semente aleatória: modo aleatório (random_state < 0), resultados vão variar entre execuções"
        log_and_print(path_log, message, "info")

        #   A confiança é 1 + alpha * valor (o alpha é aplicado internamente pelo implicit)
        conf_matrix = interaction_matrix.astype(np.float64).tocsr()
        if use_log1p:
            conf_matrix.data    =   np.log1p(conf_matrix.data)

        model = implicit.als.AlternatingLeastSquares(
            factors=factors,
            regularization=reg,
            alpha=alpha,
            iterations=iterations,
            random_state=random_state,
            calculate_training_loss=True,
            use_gpu=False
        )
        model.fit(conf_matrix)

        self.user_factors   =   np.asarray(model.user_factors)
        self.item_factors   =   np.asarray(model.item_factors)

        message =   f"Treino concluído em {time.time() - start_time:.2f} segundos"
        log_and_print(path_log, message, "info")

        #   Verificar qualidade dos fatores (deteta colapso/degeneração)
        self.check_factor_quality()

    """
        Verifica a qualidade dos fatores aprendidos
    """
    def check_factor_quality(self):
        path_log    =   self.cfg.path_log
        if self.user_factors is None or self.item_factors is None:
            return

        log_and_print(path_log, "=== Análise de Qualidade dos Fatores ===", "normal")

        message =   (
            f"Fatores de utilizadores - Média: {np.mean(self.user_factors):.4f}, Std: {np.std(self.user_factors):.4f}\n"
            f"Fatores de itens - Média: {np.mean(self.item_factors):.4f}, Std: {np.std(self.item_factors):.4f}"
        )
        log_and_print(path_log, message, "info")

        rng     =   np.random.default_rng(0)
        n_users =   self.user_factors.shape[0]
        sample  =   rng.choice(n_users, size=min(200, n_users), replace=False)
        emb     =   self.user_factors[sample]
        norms   =   np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0]   =   1.0
        emb     =   emb / norms
        sim     =   emb @ emb.T
        n       =   len(sample)
        mean_sim    =   float((sim.sum() - np.trace(sim)) / max(n * (n - 1), 1))

        log_and_print(path_log, f"Semelhança média (cosseno) entre utilizadores: {mean_sim:.4f}", "normal")

        if mean_sim > 0.9:
            log_and_print(path_log, "Fatores de utilizadores quase idênticos: possível colapso do ALS", "warning")
        else:
            log_and_print(path_log, "Diversidade de fatores adequada", "success")

    """
        Guarda o modelo treinado
    """
    def save_model(self, model_path: str = None):
        if model_path is None:
            model_path  =   get_model_path(self.cfg, 'WMF')

        os.makedirs(os.path.dirname(model_path), exist_ok=True)

        np.savez(model_path,
                 user_factors=self.user_factors,
                 item_factors=self.item_factors)
        log_and_print(self.cfg.path_log, f"Modelo WMF guardado em {model_path}", "success")

    """
        Scores de TODOS os itens para um conjunto de utilizadores (n_users_batch x n_items)
    """
    def predict_scores(self, user_indices: np.ndarray) -> np.ndarray:
        if self.user_factors is None or self.item_factors is None:
            message =   "O modelo precisa de ser treinado antes de fazer previsões"
            log_and_print(self.cfg.path_log, message, "error")
            raise ValueError(message)

        return self.user_factors[np.asarray(user_indices)] @ self.item_factors.T

    """
        Gera previsões para um utilizador
    """
    def predict(self, user_idx: int, top_k: int = 10):
        scores      =   self.predict_scores(np.array([user_idx]))[0]
        top_indices =   np.argsort(scores)[-top_k:][::-1]
        return top_indices, scores[top_indices]

    """
        Carrega um modelo treinado
    """
    def load_model(self, model_path: str = None):
        if model_path is None:
            model_path  =   get_model_path(self.cfg, 'WMF')

        data    =   np.load(model_path)
        self.user_factors   =   data['user_factors']
        self.item_factors   =   data['item_factors']
        self.n_users, self.n_items  =   self.user_factors.shape[0], self.item_factors.shape[0]

        log_and_print(self.cfg.path_log, f"Modelo WMF carregado de {model_path}", "success")


def main():
    #   Carregar configuração
    cfg =   MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)

    cfg.set_path_log(cfg.path_log_collaborative_1_main)
    path_log    =   cfg.path_log

    #   Carregar mapeamentos
    user_to_idx, item_to_idx    =   load_mappings(cfg)

    n_users =   len(user_to_idx)
    n_items =   len(item_to_idx)
    message =   f"A carregar dados de treino com {n_users} utilizadores e {n_items} itens..."
    log_and_print(path_log, message, "normal")

    #   Matriz de contagens (duplicados somados)
    train_df            =   pd.read_csv(cfg.path_06_collaborative_train_csv_file)
    interaction_matrix  =   build_sparse_matrix(train_df, n_users, n_items, binary=False)

    #   Construir e treinar modelo
    model           =   WMFModel(cfg)
    model.n_users   =   n_users
    model.n_items   =   n_items

    log_and_print(path_log, "A iniciar treino do modelo...", "normal")
    model.train(interaction_matrix)
    model.save_model()
    log_and_print(path_log, "Treino do modelo concluído e guardado.", "success")


if __name__ == "__main__":
    main()
