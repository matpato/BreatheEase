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

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print
from utils.u6_collaborative.utils_6_12_common import (
    get_seed, load_mappings, build_sparse_matrix, get_model_path
)


class BPRModel:
    """
        Modelo BPR (Bayesian Personalized Ranking) com mini-batch SGD.
    """
    def __init__(self, config: MyConfiguration):
        self.cfg = config

        self.n_users    =   0
        self.n_items    =   0

        self.user_factors   =   None
        self.item_factors   =   None
        self.user_biases    =   None
        self.item_biases    =   None

    """
        Amostra um item negativo por utilizador, garantindo que não é positivo no treino
    """
    @staticmethod
    def _sample_negatives(users: np.ndarray, n_items: int, positive_keys: np.ndarray, rng) -> np.ndarray:
        neg_items   =   rng.integers(0, n_items, size=len(users))
        keys        =   users.astype(np.int64) * n_items + neg_items

        for _ in range(100):
            pos     =   np.searchsorted(positive_keys, keys)
            pos[pos == len(positive_keys)]  =   len(positive_keys) - 1
            is_pos  =   positive_keys[pos] == keys
            if not is_pos.any():
                break
            neg_items[is_pos]   =   rng.integers(0, n_items, size=int(is_pos.sum()))
            keys    =   users.astype(np.int64) * n_items + neg_items

        return neg_items

    """
        Treina o modelo BPR com amostragem negativa
    """
    def train(self, interaction_matrix: sparse.csr_matrix, factors: int = None, iterations: int = None,
              learning_rate: float = None, reg: float = None):
        path_log    =   self.cfg.path_log
        log_and_print(path_log, "A treinar modelo BPR...", "normal")
        start_time = time.time()

        #   Obter parâmetros da configuração se não forem fornecidos
        if factors is None:
            factors         =   self.cfg.bpr_factors
        if iterations is None:
            iterations      =   self.cfg.bpr_iterations
        if learning_rate is None:
            learning_rate   =   self.cfg.bpr_learning_rate
        if reg is None:
            reg             =   self.cfg.bpr_reg

        batch_size  =   self.cfg.bpr_batch_size

        #   Semente: random_state >= 0 -> reprodutível; < 0 -> aleatório
        seed    =   get_seed(self.cfg)
        rng     =   np.random.default_rng(seed)
        if seed is not None:
            log_and_print(path_log, f"Semente aleatória fixa (reprodutível): {seed}", "info")
        else:
            log_and_print(path_log, "Semente aleatória: modo aleatório (random_state < 0), resultados vão variar entre execuções", "info")

        #   Inicializar fatores com escala adequada
        init_scale          =   0.1 / np.sqrt(factors)
        self.user_factors   =   rng.normal(0, init_scale, (self.n_users, factors))
        self.item_factors   =   rng.normal(0, init_scale, (self.n_items, factors))

        #   Interações positivas (binárias)
        csr     =   interaction_matrix.tocsr().copy()
        csr.data    =   (csr.data > 0).astype(np.float32)
        csr.eliminate_zeros()
        coo         =   csr.tocoo()
        positives   =   np.stack([coo.row, coo.col], axis=1).astype(np.int64)
        n_positives =   len(positives)
        positive_keys   =   np.sort(coo.row.astype(np.int64) * self.n_items + coo.col.astype(np.int64))

        log_and_print(path_log, f"Número de interações positivas: {n_positives}", "info")

        updates_per_epoch   =   int(np.ceil(n_positives / batch_size))
        total_updates       =   updates_per_epoch * iterations
        log_and_print(
            path_log,
            f"Atualizações por iteração: {updates_per_epoch} | total: {total_updates} "
            f"(batch_size={batch_size}, iterações={iterations})",
            "info"
        )
        if total_updates < 5000:
            log_and_print(
                path_log,
                "Poucas atualizações de gradiente: o modelo pode ficar sub-treinado. "
                "Experimente reduzir bpr_batch_size (ex: 1024) ou aumentar bpr_iterations.",
                "warning"
            )

        #   Biases (o do utilizador não é treinado - ver docstring)
        user_biases =   np.zeros(self.n_users)
        item_biases =   np.zeros(self.n_items)

        for it in range(iterations):
            iteration_start =   time.time()

            rng.shuffle(positives)

            total_loss          =   0.0
            processed_samples   =   0

            for start_idx in range(0, n_positives, batch_size):
                end_idx =   min(start_idx + batch_size, n_positives)
                batch   =   positives[start_idx:end_idx]
                batch_size_actual   =   len(batch)

                users       =   batch[:, 0]
                pos_items   =   batch[:, 1]
                neg_items   =   self._sample_negatives(users, self.n_items, positive_keys, rng)

                user_emb    =   self.user_factors[users]
                pos_emb     =   self.item_factors[pos_items]
                neg_emb     =   self.item_factors[neg_items]

                #   x_uij = score(u,i) - score(u,j); o bias do utilizador cancela-se
                pos_scores  =   np.sum(user_emb * pos_emb, axis=1) + item_biases[pos_items]
                neg_scores  =   np.sum(user_emb * neg_emb, axis=1) + item_biases[neg_items]
                x_uij       =   pos_scores - neg_scores

                z       =   np.clip(x_uij, -10, 10)
                sigmoid =   1.0 / (1.0 + np.exp(-z))

                total_loss  +=  -np.sum(np.log(sigmoid + 1e-8))

                #   Gradientes (o update final multiplica por learning_rate uma única vez)
                grad_coeff  =   (sigmoid - 1.0)[:, np.newaxis]

                grad_user   =   grad_coeff * (pos_emb - neg_emb) + reg * user_emb
                grad_pos    =   grad_coeff * user_emb + reg * pos_emb
                grad_neg    =   -grad_coeff * user_emb + reg * neg_emb

                grad_pos_bias   =   grad_coeff.ravel()
                grad_neg_bias   =   -grad_coeff.ravel()

                #   Acumular por índice e aplicar a MÉDIA (um update por batch por item)
                grad_user_acc   =   np.zeros_like(self.user_factors)
                grad_item_acc   =   np.zeros_like(self.item_factors)
                grad_item_bias_acc  =   np.zeros_like(item_biases)

                count_user_acc  =   np.zeros(self.n_users)
                count_item_acc  =   np.zeros(self.n_items)

                np.add.at(grad_user_acc, users, grad_user)
                np.add.at(count_user_acc, users, 1.0)

                np.add.at(grad_item_acc, pos_items, grad_pos)
                np.add.at(grad_item_bias_acc, pos_items, grad_pos_bias)
                np.add.at(count_item_acc, pos_items, 1.0)

                np.add.at(grad_item_acc, neg_items, grad_neg)
                np.add.at(grad_item_bias_acc, neg_items, grad_neg_bias)
                np.add.at(count_item_acc, neg_items, 1.0)

                count_user_acc[count_user_acc == 0] = 1.0
                count_item_acc[count_item_acc == 0] = 1.0

                grad_user_acc       /=  count_user_acc[:, np.newaxis]
                grad_item_acc       /=  count_item_acc[:, np.newaxis]
                grad_item_bias_acc  /=  count_item_acc

                self.user_factors   -=  learning_rate * grad_user_acc
                self.item_factors   -=  learning_rate * grad_item_acc
                item_biases         -=  learning_rate * 0.01 * grad_item_bias_acc

                processed_samples   +=  batch_size_actual

            iteration_time  =   time.time() - iteration_start
            avg_loss    =   total_loss / processed_samples if processed_samples > 0 else 0

            if it % 5 == 0 or it == iterations - 1:
                message =   f"Iteração {it+1}/{iterations} - Loss: {avg_loss:.4f} - Tempo: {iteration_time:.2f}s"
                log_and_print(path_log, message, "normal")

        total_time  =   time.time() - start_time

        log_and_print(path_log, f"Treino concluído em {total_time:.2f} segundos", "success")
        log_and_print(path_log, f"Velocidade: {n_positives * iterations / max(total_time, 1e-9):.2f} amostras/segundo", "info")

        self.user_biases    =   user_biases
        self.item_biases    =   item_biases

    """
        Guarda o modelo treinado
    """
    def save_model(self, model_path: str = None):
        path_log    =   self.cfg.path_log
        if model_path is None:
            model_path  =   get_model_path(self.cfg, 'BPR')

        os.makedirs(os.path.dirname(model_path), exist_ok=True)

        np.savez(model_path,
                 user_factors=self.user_factors,
                 item_factors=self.item_factors,
                 user_biases=self.user_biases,
                 item_biases=self.item_biases)
        log_and_print(path_log, f"Modelo BPR guardado em {model_path}", "success")

    """
        Scores de TODOS os itens para um conjunto de utilizadores (n_users_batch x n_items)
    """
    def predict_scores(self, user_indices: np.ndarray) -> np.ndarray:
        if self.user_factors is None or self.item_factors is None:
            message =   "O modelo precisa de ser treinado antes de fazer previsões"
            log_and_print(self.cfg.path_log, message, "error")
            raise ValueError(message)

        user_indices    =   np.asarray(user_indices)
        scores  =   self.user_factors[user_indices] @ self.item_factors.T
        scores  =   scores + self.item_biases[np.newaxis, :]
        scores  =   scores + self.user_biases[user_indices][:, np.newaxis]
        return scores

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
            model_path  =   get_model_path(self.cfg, 'BPR')

        data    =   np.load(model_path)

        self.user_factors   =   data['user_factors']
        self.item_factors   =   data['item_factors']
        n_users, n_items    =   self.user_factors.shape[0], self.item_factors.shape[0]
        self.user_biases    =   data['user_biases'] if 'user_biases' in data else np.zeros(n_users)
        self.item_biases    =   data['item_biases'] if 'item_biases' in data else np.zeros(n_items)
        self.n_users, self.n_items  =   n_users, n_items

        log_and_print(self.cfg.path_log, f"Modelo BPR carregado de {model_path}", "success")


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

    #   Matriz esparsa binária (duplicados somados e depois binarizados)
    train_df            =   pd.read_csv(cfg.path_06_collaborative_train_csv_file)
    interaction_matrix  =   build_sparse_matrix(train_df, n_users, n_items, binary=True)

    #   Construir e treinar modelo
    model           =   BPRModel(cfg)
    model.n_users   =   n_users
    model.n_items   =   n_items

    log_and_print(path_log, "A iniciar treino do modelo...", "normal")
    model.train(interaction_matrix)
    model.save_model()
    log_and_print(path_log, "Treino do modelo concluído e guardado.", "success")


if __name__ == "__main__":
    main()
