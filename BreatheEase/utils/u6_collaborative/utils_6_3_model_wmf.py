import numpy as np
import pandas as pd
import configparser
import pickle
from scipy import sparse
import os
import time
from typing import Dict


from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print

class WMFModel:
    """
        Inicializa o modelo WMF com implementação robusta
    """
    def __init__(self, config: MyConfiguration):
        self.cfg = config
        
        self.n_users    =   0
        self.n_items    =   0

        self.user_factors   =   None
        self.item_factors   =   None

    """
        Treina o modelo WMF com implementação robusta
    """
    def train(self, interaction_matrix: sparse.csr_matrix, factors: int = None, iterations: int = None, alpha: float = None, reg: float = None):
        path_log    =   self.cfg.path_log
        log_and_print(path_log, "A treinar modelo WMF...", "normal")
        start_time = time.time()
                
        #   Obter parâmetros da configuração
        if factors is None:
            factors     =   self.cfg.wmf_factors
        if iterations is None:
            iterations  =   self.cfg.wmf_iterations
        if alpha is None:
            alpha       =   self.cfg.wmf_alpha
        if reg is None:
            reg         =   self.cfg.wmf_reg
        
        additional_reg  =   self.cfg.wmf_additional_reg
        batch_size      =   self.cfg.wmf_batch_size
        
        message =   f"Parâmetros: factors={factors}, iterations={iterations}, alpha={alpha}, reg={reg}"
        log_and_print(path_log, message, "info")

        #   Inicializar fatores com distribuição adequada
        init_std            =   0.1 / np.sqrt(factors)
        self.user_factors   =   np.random.normal(0, init_std, (self.n_users, factors))
        self.item_factors   =   np.random.normal(0, init_std, (self.n_items, factors))
        
        #   Criar matriz de confiança
        C   =   self.create_confidence_matrix(interaction_matrix, alpha)
        
        #   Converter para matriz binária de preferência
        P       =   interaction_matrix.copy()
        P.data  =   (P.data > 0).astype(np.float32)
        
        #   Fator de regularização
        lambda_reg  =   reg + additional_reg
        
        #   Loop de treino ALS
        for it in range(iterations):
            iteration_start =   time.time()
            
            #   Atualizar fatores de utilizadores
            for u in range(self.n_users):
                #   Itens com os quais o utilizador interagiu
                item_indices    =   interaction_matrix[u].indices
                
                if len(item_indices) > 0:
                    #   Fatores dos itens relevantes
                    Y_i =   self.item_factors[item_indices]
                    
                    #   Pesos de confiança
                    C_u =   C[u].data
                    P_u =   P[u].data
                    
                    #   Calcular Y^T * C_u * Y + lambda * I
                    YTCY        =   Y_i.T @ np.diag(C_u) @ Y_i
                    reg_matrix  =   lambda_reg * np.eye(factors)
                    A           =   YTCY + reg_matrix
                    
                    #   Adicionar pequeno ruído para evitar singularidade
                    A   +=  1e-6 * np.eye(factors)
                    
                    #   Calcular Y^T * C_u * P_u
                    YTCP    =   Y_i.T @ (C_u * P_u)
                    
                    #   Resolver sistema
                    try:
                        self.user_factors[u] = np.linalg.solve(A, YTCP)
                    except np.linalg.LinAlgError:
                        #   Fallback para pseudo-inversa
                        self.user_factors[u] = np.linalg.lstsq(A, YTCP, rcond=1e-6)[0]
            
            #   Atualizar fatores de itens
            for i in range(self.n_items):
                #   Utilizadores que interagiram com este item
                user_indices    =   interaction_matrix[:, i].indices
                
                if len(user_indices) > 0:
                    #   Fatores dos utilizadores relevantes
                    X_u =   self.user_factors[user_indices]
                    
                    #   Pesos de confiança
                    C_i =   C[:, i].data
                    P_i =   P[:, i].data
                    
                    #   Calcular X^T * C_i * X + lambda * I
                    XTCX        =   X_u.T @ np.diag(C_i) @ X_u
                    reg_matrix  =   lambda_reg * np.eye(factors)
                    A           =   XTCX + reg_matrix
                    
                    #   Adicionar pequeno ruído para evitar singularidade
                    A   +=  1e-6 * np.eye(factors)
                    
                    #   Calcular X^T * C_i * P_i
                    XTCP    =   X_u.T @ (C_i * P_i)
                    
                    #   Resolver sistema
                    try:
                        self.item_factors[i]    =   np.linalg.solve(A, XTCP)
                    except np.linalg.LinAlgError:
                        self.item_factors[i]    =   np.linalg.lstsq(A, XTCP, rcond=1e-6)[0]
            
            #   Calcular perda para monitoring
            if it % 5 == 0 or it == iterations - 1:
                loss            =   0
                sample_size     =   min(500, self.n_users)
                sample_users    =   np.random.choice(self.n_users, sample_size, replace=False)
                
                for u in sample_users:
                    items   =   interaction_matrix[u].indices
                    if len(items) > 0:
                        pred    =   self.user_factors[u] @ self.item_factors[items].T
                        actual  =   P[u].data
                        conf    =   C[u].data
                        loss    +=  np.sum(conf * (actual - pred) ** 2)
                
                loss /= sample_size
                iteration_time  =   time.time() - iteration_start
                message =   f"Iteração {it+1}/{iterations} - Loss: {loss:.4f} - Tempo: {iteration_time:.2f}s"
                log_and_print(path_log, message, "info")
                
        
        #   Normalizar fatores para melhor estabilidade
        user_norms  =   np.linalg.norm(self.user_factors, axis=1, keepdims=True)
        user_norms[user_norms == 0] =   1
        self.user_factors   =   self.user_factors / user_norms
        
        item_norms  =   np.linalg.norm(self.item_factors, axis=1, keepdims=True)
        item_norms[item_norms == 0] =   1
        self.item_factors   =   self.item_factors / item_norms
        
        end_time    =   time.time()

        message =   f"Treino concluído em {end_time - start_time:.2f} segundos"
        log_and_print(path_log, message, "info")
        
        #   Verificar qualidade dos fatores
        self.check_factor_quality()

    """
        Cria matriz de confiança
    """
    def create_confidence_matrix(self, interaction_matrix: sparse.csr_matrix, alpha: float) -> sparse.csr_matrix:
        log_and_print(self.cfg.path_log, "A criar matriz de confiança...", "normal")
        
        #   Estratégia robusta e controlada
        C   =   interaction_matrix.copy()
        
        if C.data.size > 0:
            #   Normalizar ratings para [0, 1]
            max_rating  =   C.data.max()
            if max_rating > 0:
                normalized_ratings  =   C.data / max_rating
            else:
                normalized_ratings  =   C.data
            
            #   Aplicar transformação controlada: C = 1 + alpha * rating_normalizado
            C.data  =   1.0 + alpha * normalized_ratings
            
            #   Clip para evitar valores extremos
            max_val =   10.0  # Valor máximo permitido
            C.data  =   np.clip(C.data, 1.0, max_val)
        else:
            C.data  =   np.ones_like(C.data)
        
        message =   f"Matriz de confiança - Min: {C.data.min():.4f}, Max: {C.data.max():.4f}, Média: {C.data.mean():.4f}"
        log_and_print(self.cfg.path_log, message, "info")
        
        return C

    """
        Verifica a qualidade dos fatores aprendidos
    """
    def check_factor_quality(self):
        path_log    =   self.cfg.path_log
        if self.user_factors is None or self.item_factors is None:
            return
        
        log_and_print(path_log, "=== Análise de Qualidade dos Fatores ===", "normal")
        
        #   Estatísticas dos fatores
        user_mean   =   np.mean(self.user_factors)
        user_std    =   np.std(self.user_factors)
        user_min, user_max  =   np.min(self.user_factors), np.max(self.user_factors)
        
        item_mean   =   np.mean(self.item_factors)
        item_std    =   np.std(self.item_factors)
        item_min, item_max  =   np.min(self.item_factors), np.max(self.item_factors)
        
        message =   (
            f"Fatores de utilizadores - Média: {user_mean:.4f}, Std: {user_std:.4f}\n"
            f"Fatores de itens - Média: {item_mean:.4f}, Std: {item_std:.4f}"
        )
        log_and_print(path_log, message, "info")
        
        #   Verificar diversidade de scores
        sample_users    =   min(50, self.n_users)
        sample_items    =   min(100, self.n_items)
        
        user_sample =   np.random.choice(self.n_users, sample_users, replace=False)
        item_sample =   np.random.choice(self.n_items, sample_items, replace=False)
        
        sample_scores   =   self.user_factors[user_sample] @ self.item_factors[item_sample].T
        score_std       =   np.std(sample_scores)
        
        message =   f"Diversidade de scores: {score_std:.4f}"
        log_and_print(path_log, message, "normal")
        
        if score_std < 0.1:
            log_and_print(path_log, "Pouca diversidade nos scores", "warning")
        else:
            log_and_print(path_log, "Diversidade de scores adequada", "success")

    """
        Guarda o modelo treinado
    """
    def save_model(self, model_path: str = None):
        
        if model_path is None:
            # model_path = self.cfg.path_06_collaborative_model.replace('.npz', '_wmf.npz')
            model_path  =   self.cfg.path_06_collaborative_model_wmf

        model_dir   =   os.path.dirname(model_path)
        os.makedirs(model_dir, exist_ok=True)
        
        np.savez(model_path, 
                 user_factors=self.user_factors, 
                 item_factors=self.item_factors)
        log_and_print(self.cfg.path_log, f"Modelo WMF guardado em {model_path}","success")

    """
        Gera previsões para um utilizador
    """
    def predict(self, user_idx: int, top_k: int = 10):
        if self.user_factors is None or self.item_factors is None:
            message =   "O modelo precisa de ser treinado antes de fazer previsões"
            log_and_print(self.cfg.path_log, message, "error")
            raise ValueError(message)
        
        #   Calcular scores
        scores  =   self.user_factors[user_idx] @ self.item_factors.T
        
        #   Adicionar ruído mínimo para quebrar empates
        noise   =   np.random.normal(0, 1e-10, len(scores))
        scores  =   scores + noise
        
        #   Obter top K itens
        top_indices =   np.argsort(scores)[-top_k:][::-1]
        
        return top_indices, scores[top_indices]
    
    """
        Carrega um modelo treinado
    """
    def load_model(self, model_path: str = None): 
        if model_path is None:
            # model_path = self.cfg.path_06_collaborative_model.replace('.npz', '_wmf.npz')
            model_path  =   self.cfg.path_06_collaborative_model_wmf

        data    =   np.load(model_path)
        self.user_factors   =   data['user_factors']
        self.item_factors   =   data['item_factors']

        log_and_print(self.cfg.path_log, f"Modelo WMF carregado de {model_path}", "success")


def main():
    #   Carregar configuração
    cfg =   MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)

    cfg.set_path_log(cfg.path_log_collaborative_1_main)
    path_log    =   cfg.path_log

    #   Carregar mapeamentos
    with open(cfg.path_06_collaborative_user_mapping, 'rb') as f:
        user_to_idx = pickle.load(f)
    with open(cfg.path_06_collaborative_item_mapping, 'rb') as f:
        item_to_idx = pickle.load(f)

    n_users =   len(user_to_idx)
    n_items =   len(item_to_idx)
    message =   f"A carregar dados de treino com {n_users} utilizadores e {n_items} itens..."
    log_and_print(path_log, message, "normal")

    #   Carregar dados de treino
    train_df    =   pd.read_csv(cfg.path_06_collaborative_train_csv_file)

    # Criar matriz de interação
    interaction_matrix = sparse.csr_matrix(
        (train_df['rating'].values, (train_df['user_idx'], train_df['item_idx'])),
        shape=(n_users, n_items)
    )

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