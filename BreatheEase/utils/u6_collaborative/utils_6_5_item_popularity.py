import pandas as pd
import numpy as np
import configparser

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print



class ItemPopularity:
    """
        Inicializa o calculador de popularidade de itens
        Args:
            config_path: Caminho para o ficheiro de configuração
    """
    def __init__(self, config: MyConfiguration):
        self.cfg = config

    """
        Calcula a popularidade dos itens com base nos dados de treino
        Args:
            train_df: DataFrame com dados de treino
        Returns:
            DataFrame com popularidade dos itens
    """
    def calculate_popularity(self, train_df: pd.DataFrame) -> pd.DataFrame:
        popularity  =   train_df.groupby('item')['rating'].agg(['count', 'mean']).reset_index()
        popularity.rename(columns={'count': 'interaction_count', 'mean': 'avg_rating'}, inplace=True)
        popularity['popularity_score']  =   popularity['interaction_count'] * popularity['avg_rating']
        popularity.sort_values('popularity_score', ascending=False, inplace=True)
        
        return popularity

    """
        Guarda os scores de popularidade
        Args:
            popularity_df: DataFrame com popularidade dos itens
    """
    def save_popularity(self, popularity_df: pd.DataFrame) -> None:
        popularity_df.to_csv(self.cfg.path_06_collaborative_popularity_csv_file, index=False)
    
    """
        Recomenda itens populares para um utilizador
        Args:
            user_id: ID do utilizador
            top_k: Número de recomendações a gerar        
        Returns:
            DataFrame com itens populares
    """
    def recommend_popular_items(self, user_id: str, top_k: int = 10) -> pd.DataFrame:
        popularity_df   =   pd.read_csv(self.cfg.path_06_collaborative_popularity_csv_file)
        return popularity_df.head(top_k)



def main():
    #   Carregar configuração
    cfg =   MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)

    cfg.set_path_log(cfg.path_log_collaborative_1_main)
    path_log    =   cfg.path_log

    popularity_calculator = ItemPopularity(cfg)

    #   Carregar dados de treino
    train_df    =   pd.read_csv(cfg.path_06_collaborative_train_csv_file)
    
    #   Calcular popularidade
    popularity_df   =   popularity_calculator.calculate_popularity(train_df)

    #   Guardar popularidade
    popularity_calculator.save_popularity(popularity_df)

    log_and_print(path_log, "Popularidade dos itens calculada e guardada.", "success")


if __name__ == "__main__":
    main()