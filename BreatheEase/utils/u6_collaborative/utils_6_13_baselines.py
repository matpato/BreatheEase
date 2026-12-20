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
import os

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print
from utils.u6_collaborative.utils_6_12_common import (
    get_seed, load_mappings, build_interaction_matrix, get_model_path
)


class RandomModel:
    """
        Baseline aleatório (limite inferior). Os scores de cada utilizador são determinísticos
        para a mesma semente (gerador por utilizador), por isso avaliação e recomendação dão
        as mesmas listas.
    """
    def __init__(self, config: MyConfiguration):
        self.cfg    =   config
        self.n_users    =   0
        self.n_items    =   0
        self.seed   =   0

    def train(self, n_users: int, n_items: int):
        self.n_users, self.n_items  =   n_users, n_items
        seed    =   get_seed(self.cfg)
        self.seed   =   int(seed) if seed is not None else int(np.random.default_rng().integers(0, 2**31 - 1))

    def predict_scores(self, user_indices: np.ndarray) -> np.ndarray:
        user_indices    =   np.asarray(user_indices)
        scores  =   np.empty((len(user_indices), self.n_items), dtype=np.float32)
        for row, user_idx in enumerate(user_indices):
            scores[row] =   np.random.default_rng([self.seed, int(user_idx)]).random(self.n_items)
        return scores

    def save_model(self, model_path: str = None):
        model_path  =   model_path or get_model_path(self.cfg, 'Random')
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        np.savez(model_path, seed=self.seed, n_users=self.n_users, n_items=self.n_items)
        log_and_print(self.cfg.path_log, f"Modelo Random guardado em {model_path}", "success")

    def load_model(self, model_path: str = None):
        model_path  =   model_path or get_model_path(self.cfg, 'Random')
        data    =   np.load(model_path)
        self.seed, self.n_users, self.n_items   =   int(data['seed']), int(data['n_users']), int(data['n_items'])
        log_and_print(self.cfg.path_log, f"Modelo Random carregado de {model_path}", "success")


class ItemKNNModel:
    """
        Baseline ItemKNN: semelhança de cosseno entre itens (colunas da matriz binária de
        treino), mantendo os K vizinhos mais próximos de cada item.
        score(u, j) = soma das semelhanças entre j e os itens que u já viu.
    """
    def __init__(self, config: MyConfiguration):
        self.cfg    =   config
        self.n_users    =   0
        self.n_items    =   0
        self.similarity     =   None
        self.train_binary   =   None

    def set_train_matrix(self, train_matrix: np.ndarray):
        self.train_binary   =   (np.asarray(train_matrix) > 0).astype(np.float32)

    def train(self, train_matrix: np.ndarray, neighbors: int = None):
        neighbors   =   int(neighbors or getattr(self.cfg, 'itemknn_neighbors', 100))
        binary  =   (np.asarray(train_matrix) > 0).astype(np.float32)
        self.n_users, self.n_items  =   binary.shape
        self.train_binary   =   binary

        co_occurrence   =   binary.T @ binary
        norms   =   np.sqrt(np.diag(co_occurrence))
        norms[norms == 0]   =   1.0
        similarity  =   co_occurrence / np.outer(norms, norms)
        np.fill_diagonal(similarity, 0.0)

        #   Manter só os K vizinhos mais próximos de cada item
        if neighbors < self.n_items:
            drop    =   np.argpartition(-similarity, neighbors - 1, axis=1)[:, neighbors:]
            np.put_along_axis(similarity, drop, 0.0, axis=1)

        self.similarity =   similarity.astype(np.float32)

    def predict_scores(self, user_indices: np.ndarray) -> np.ndarray:
        if self.similarity is None or self.train_binary is None:
            raise ValueError("ItemKNN não foi treinado/carregado")
        return self.train_binary[np.asarray(user_indices)] @ self.similarity

    def save_model(self, model_path: str = None):
        model_path  =   model_path or get_model_path(self.cfg, 'ItemKNN')
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        np.savez_compressed(model_path, similarity=self.similarity)
        log_and_print(self.cfg.path_log, f"Modelo ItemKNN guardado em {model_path}", "success")

    def load_model(self, model_path: str = None):
        model_path  =   model_path or get_model_path(self.cfg, 'ItemKNN')
        self.similarity =   np.load(model_path)['similarity']
        self.n_items    =   self.similarity.shape[0]
        log_and_print(self.cfg.path_log, f"Modelo ItemKNN carregado de {model_path}", "success")


def main():
    cfg =   MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)
    cfg.set_path_log(cfg.path_log_collaborative_1_main)
    path_log    =   cfg.path_log

    user_to_idx, item_to_idx    =   load_mappings(cfg)
    n_users, n_items    =   len(user_to_idx), len(item_to_idx)

    train_df        =   pd.read_csv(cfg.path_06_collaborative_train_csv_file)
    train_matrix    =   build_interaction_matrix(train_df, n_users, n_items)

    random_model    =   RandomModel(cfg)
    random_model.train(n_users, n_items)
    random_model.save_model()

    knn_model   =   ItemKNNModel(cfg)
    log_and_print(path_log, "A treinar baseline ItemKNN...", "normal")
    knn_model.train(train_matrix)
    knn_model.save_model()

    log_and_print(path_log, "Baselines Random e ItemKNN treinados e guardados.", "success")


if __name__ == "__main__":
    main()
