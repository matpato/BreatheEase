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

import pandas as pd
import numpy as np
import os

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print
from utils.u6_collaborative.utils_6_12_common import (
    load_mappings, build_interaction_matrix, get_model_path
)


class ItemPopularity:
    """
        Calcula a popularidade dos itens a partir do TREINO e guarda-a em CSV.

        MostPop clássico = nº de utilizadores DISTINTOS que interagiram com o item no treino
        (coluna 'n_users', usada como 'popularity_score'). A contagem de linhas
        ('interaction_count') mantém-se por compatibilidade com o visualizador.
    """
    def __init__(self, config: MyConfiguration):
        self.cfg = config

    """
        Calcula a popularidade dos itens com base nos dados de treino
        Args:
            train_df: DataFrame com dados de treino (precisa de user_idx, item_idx, item, rating)
        Returns:
            DataFrame ordenado por popularidade (n_users) decrescente
    """
    def calculate_popularity(self, train_df: pd.DataFrame) -> pd.DataFrame:
        popularity  =   train_df.groupby(['item_idx', 'item']).agg(
            n_users             =   ('user_idx', 'nunique'),
            interaction_count   =   ('rating', 'count'),
            total_rating        =   ('rating', 'sum'),
            avg_rating          =   ('rating', 'mean'),
        ).reset_index()

        popularity['popularity_score']  =   popularity['n_users']
        popularity.sort_values(['popularity_score', 'total_rating'], ascending=False, inplace=True)
        popularity.reset_index(drop=True, inplace=True)

        return popularity

    """
        Guarda os scores de popularidade
    """
    def save_popularity(self, popularity_df: pd.DataFrame) -> None:
        os.makedirs(os.path.dirname(self.cfg.path_06_collaborative_popularity_csv_file), exist_ok=True)
        popularity_df.to_csv(self.cfg.path_06_collaborative_popularity_csv_file, index=False)

    """
        Vetor de popularidade indexado por item_idx (tamanho n_items)
    """
    def score_vector(self, n_items: int) -> np.ndarray:
        popularity_df   =   pd.read_csv(self.cfg.path_06_collaborative_popularity_csv_file)
        scores  =   np.zeros(n_items, dtype=np.float64)
        scores[popularity_df['item_idx'].to_numpy()]   =   popularity_df['n_users'].to_numpy()
        return scores

    """
        Recomenda os itens populares que o utilizador ainda não viu
        Args:
            seen_items: conjunto de item_idx já vistos (opcional)
    """
    def recommend_popular_items(self, user_id: str, top_k: int = 10, seen_items=None) -> pd.DataFrame:
        popularity_df   =   pd.read_csv(self.cfg.path_06_collaborative_popularity_csv_file)
        if seen_items is not None:
            popularity_df   =   popularity_df[~popularity_df['item_idx'].isin(set(seen_items))]
        return popularity_df.head(top_k)


class MostPopModel:
    """
        Baseline MostPop: o score de um item é o nº de utilizadores do treino que o usaram.
        É igual para todos os utilizadores; o único "personalizado" é a exclusão dos itens
        já vistos (feita no Evaluator e no Recommender). Empates são quebrados de forma
        determinística (item mais popular no mapeamento primeiro).
    """
    def __init__(self, config: MyConfiguration):
        self.cfg    =   config
        self.n_users    =   0
        self.n_items    =   0
        self.item_scores    =   None

    def train(self, train_matrix: np.ndarray):
        counts  =   (np.asarray(train_matrix) > 0).sum(axis=0).astype(np.float64)
        #   Desempate determinístico (valor < 1, nunca altera a ordem entre contagens diferentes)
        tie_break   =   np.linspace(0.5, 0.0, len(counts), endpoint=False)
        self.item_scores    =   counts + tie_break
        self.n_items        =   len(counts)

    def predict_scores(self, user_indices: np.ndarray) -> np.ndarray:
        if self.item_scores is None:
            raise ValueError("MostPop não foi treinado")
        return np.tile(self.item_scores, (len(user_indices), 1))

    def predict(self, user_idx: int, top_k: int = 10):
        top =   np.argsort(self.item_scores)[-top_k:][::-1]
        return top, self.item_scores[top]

    def save_model(self, model_path: str = None):
        model_path  =   model_path or get_model_path(self.cfg, 'MostPop')
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        np.savez(model_path, item_scores=self.item_scores)
        log_and_print(self.cfg.path_log, f"Modelo MostPop guardado em {model_path}", "success")

    def load_model(self, model_path: str = None):
        model_path  =   model_path or get_model_path(self.cfg, 'MostPop')
        data    =   np.load(model_path)
        self.item_scores    =   data['item_scores']
        self.n_items        =   len(self.item_scores)
        log_and_print(self.cfg.path_log, f"Modelo MostPop carregado de {model_path}", "success")


def main():
    cfg =   MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)

    cfg.set_path_log(cfg.path_log_collaborative_1_main)
    path_log    =   cfg.path_log

    user_to_idx, item_to_idx    =   load_mappings(cfg)
    n_users, n_items            =   len(user_to_idx), len(item_to_idx)

    train_df    =   pd.read_csv(cfg.path_06_collaborative_train_csv_file)

    #   Popularidade (CSV)
    popularity_calculator   =   ItemPopularity(cfg)
    popularity_df           =   popularity_calculator.calculate_popularity(train_df)
    popularity_calculator.save_popularity(popularity_df)
    log_and_print(path_log, "Popularidade dos itens calculada e guardada.", "success")

    #   Modelo MostPop (baseline)
    train_matrix    =   build_interaction_matrix(train_df, n_users, n_items)
    model           =   MostPopModel(cfg)
    model.n_users, model.n_items    =   n_users, n_items
    model.train(train_matrix)
    model.save_model()
    log_and_print(path_log, "Baseline MostPop treinado e guardado.", "success")


if __name__ == "__main__":
    main()
