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

class BPRModel:
    """
        Inicializa o modelo BPR com otimizações para grandes datasets
    """
    def __init__(self, config: MyConfiguration):
        self.cfg = config
        
        self.n_users    =   0
        self.n_items    =   0

        self.user_factors   =   None
        self.item_factors   =   None

    """
        Treina o modelo BPR com amostragem negativa e otimizações para grandes datasets
    """
    def train(self, interaction_matrix: sparse.csr_matrix, factors: int = None, iterations: int = None, learning_rate: float = None, reg: float = None):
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
        
        #   Inicializar fatores com escala adequada
        init_scale          =   0.1 / np.sqrt(factors)
        self.user_factors   =   np.random.normal(0, init_scale, (self.n_users, factors))
        self.item_factors   =   np.random.normal(0, init_scale, (self.n_items, factors))
        
        #   Obter interações positivas de forma eficiente
        positives   =   []
        for u in range(self.n_users):
            items   =   interaction_matrix[u].indices
            for i in items:
                positives.append((u, i))
        positives   =   np.array(positives)
        n_positives =   len(positives)
        
        log_and_print(path_log, f"Número de interações positivas: {n_positives}", "info")
        
        #   Pré-calcular alguns valores para otimização
        learning_rate_reg   =   learning_rate * reg
        
        #   Adicionar bias terms
        user_biases =   np.zeros(self.n_users)
        item_biases =   np.zeros(self.n_items)
        
        #   Loop de treino otimizado
        for it in range(iterations):
            iteration_start =   time.time()
            
            # Embaralhar positivos
            np.random.shuffle(positives)
            
            total_loss          =   0
            processed_samples   =   0
            
            #   Processar em mini-lotes para melhor performance
            for start_idx in range(0, n_positives, batch_size):
                end_idx =   min(start_idx + batch_size, n_positives)
                batch   =   positives[start_idx:end_idx]
                batch_size_actual   =   len(batch)
                
                #   Amostrar itens negativos para todo o lote de uma vez
                users       =   batch[:, 0]
                pos_items   =   batch[:, 1]
                neg_items   =   np.random.randint(0, self.n_items, size=batch_size_actual)
                
                #   Garantir que os itens negativos não são positivos
                for idx in range(batch_size_actual):
                    u   =   users[idx]
                    while interaction_matrix[u, neg_items[idx]] > 0:
                        neg_items[idx]  =   np.random.randint(0, self.n_items)
                
                #   Calcular predições em vetorizado
                user_emb    =   self.user_factors[users]
                pos_emb     =   self.item_factors[pos_items]
                neg_emb     =   self.item_factors[neg_items]
                
                #   Calcular scores com biases
                pos_scores  =   np.sum(user_emb * pos_emb, axis=1) + user_biases[users] + item_biases[pos_items]
                neg_scores  =   np.sum(user_emb * neg_emb, axis=1) + user_biases[users] + item_biases[neg_items]
                
                x_uij   =   pos_scores - neg_scores
                
                #   Calcular sigmoid em vetorizado com estabilidade numérica
                #   Usar formula numericamente estável para evitar overflow
                z   =   np.clip(x_uij, -10, 10)  # Clip para evitar overflow
                sigmoid =   1.0 / (1.0 + np.exp(-z))
                
                #   Calcular perda para monitoring (com prevenção de log(0))
                epsilon =   1e-8
                batch_loss  =   -np.sum(np.log(sigmoid + epsilon))
                total_loss  +=  batch_loss
                
                #   Calcular gradientes
                grad_coeff  =   sigmoid - 1  # d(log(sigmoid))/d(x_uij) = 1 - sigmoid
                grad_coeff  =   grad_coeff[:, np.newaxis]
                
                #   Gradientes para fatores
                grad_user   =   grad_coeff * (pos_emb - neg_emb) + learning_rate_reg * user_emb
                grad_pos    =   grad_coeff * user_emb + learning_rate_reg * pos_emb
                grad_neg    =   -grad_coeff * user_emb + learning_rate_reg * neg_emb
                
                #   Gradientes para biases
                grad_user_bias  =   grad_coeff.flatten()
                grad_pos_bias   =   grad_coeff.flatten()
                grad_neg_bias   =   -grad_coeff.flatten()
                
                #   Atualizar os fatores
                for idx, u in enumerate(users):
                    self.user_factors[u]    -=  learning_rate * grad_user[idx]
                    user_biases[u]  -=  learning_rate * grad_user_bias[idx] * 0.01  # Learning rate menor para biases
                
                for idx, i in enumerate(pos_items):
                    self.item_factors[i]    -=  learning_rate * grad_pos[idx]
                    item_biases[i]  -=  learning_rate * grad_pos_bias[idx] * 0.01
                
                for idx, j in enumerate(neg_items):
                    self.item_factors[j]    -=  learning_rate * grad_neg[idx]
                    item_biases[j]  -=  learning_rate * grad_neg_bias[idx] * 0.01
                
                processed_samples   +=  batch_size_actual
            
            iteration_time  =   time.time() - iteration_start
            avg_loss    =   total_loss / processed_samples if processed_samples > 0 else 0
            
            if it % 5 == 0 or it == iterations - 1:
                message =   f"Iteração {it+1}/{iterations} - Loss: {avg_loss:.4f} - Tempo: {iteration_time:.2f}s"
                log_and_print(path_log, message, "normal")
        
        end_time    =   time.time()
        total_time  =   end_time - start_time
        
        message =   f"Treino concluído em {total_time:.2f} segundos"
        log_and_print(path_log, message, "success")
        message =   f"Velocidade: {n_positives * iterations / total_time:.2f} amostras/segundo"
        log_and_print(path_log, message, "info")
        
        #   Guardar biases para uso nas previsões
        self.user_biases    =   user_biases
        self.item_biases    =   item_biases

    """
        Guarda o modelo treinado
    """
    def save_model(self, model_path: str = None):
        path_log    =   self.cfg.path_log
        if model_path is None:
            # model_path = self.cfg.path_06_collaborative_model.replace('.npz', '_bpr.npz')
            model_path  =   self.cfg.path_06_collaborative_model_bpr

        model_dir   =   os.path.dirname(model_path)
        os.makedirs(model_dir, exist_ok=True)
        
        np.savez(model_path, 
                 user_factors=self.user_factors, 
                 item_factors=self.item_factors,
                 user_biases=self.user_biases,
                 item_biases=self.item_biases)
        log_and_print(path_log, f"Modelo BPR guardado em {model_path}", "success")

    """
        Gera previsões para um utilizador
    """
    def predict(self, user_idx: int, top_k: int = 10):
        
        if self.user_factors is None or self.item_factors is None:
            message =   "O modelo precisa de ser treinado antes de fazer previsões"
            log_and_print(self.cfg.path_log, message, "error")
            raise ValueError(message)
        
        #   Calcular scores com biases
        scores  =   (self.user_factors[user_idx] @ self.item_factors.T + 
                     self.user_biases[user_idx] + self.item_biases)
        
        #   Obter top K itens
        top_indices =   np.argsort(scores)[-top_k:][::-1]
        
        return top_indices, scores[top_indices]
    
    """
        Carrega um modelo treinado
    """
    def load_model(self, model_path: str = None):
        if model_path is None:
            # model_path = self.config['PATHS']['model_output'].replace('.npz', '_bpr.npz')
            model_path  =   self.cfg.path_06_collaborative_model_bpr

        data    =   np.load(model_path)

        self.user_factors   =   data['user_factors']
        self.item_factors   =   data['item_factors']
        self.user_biases    =   data['user_biases'] if 'user_biases' in data else np.zeros(self.n_users)
        self.item_biases    =   data['item_biases'] if 'item_biases' in data else np.zeros(self.n_items)
        
        log_and_print(self.cfg.path_log, f"Modelo BPR carregado de {model_path}", "success")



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
    #   Criar matriz de interação esparsa
    train_df['interaction'] =   (train_df['rating'] > 0).astype(np.float32)

    #   Criar matriz esparsa
    interaction_matrix = sparse.csr_matrix(
        (train_df['interaction'], (train_df['user_idx'], train_df['item_idx'])),
        shape=(n_users, n_items)
    )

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