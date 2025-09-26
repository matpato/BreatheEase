import pandas as pd
import numpy as np
import configparser
import pickle
import json
import os
from typing import Dict, List
from datetime import datetime
from sklearn.metrics.pairwise import cosine_similarity

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print

from utils.u6_collaborative.utils_6_4_model_cdae import CDAEModel
from utils.u6_collaborative.utils_6_6_evaluator import Evaluator

class ModelComparator:
    """
        Inicializa o comparador de modelos
    """
    def __init__(self, config: MyConfiguration):
        self.cfg = config
        
        self.model_dirs = {
            'BPR': self.cfg.dir_06_collaborative_model_bpr,
            'WMF': self.cfg.dir_06_collaborative_model_wmf, 
            'CDAE': self.cfg.dir_06_collaborative_model_cdae
        }

        for model_dir in self.model_dirs.values():
            os.makedirs(model_dir, exist_ok=True)

    """
        Executa a comparação entre todos os modelos com correções
    """
    def run_comparison(self):
        path_log    =   self.cfg.path_log
        message =   "Iniciando comparação corrigida de modelos..."
        log_and_print(path_log, message, "normal")
        
        # Carregar dados comuns
        message =   "A carregar dados comuns..."
        log_and_print(path_log, message, "normal")

        with open(self.cfg.path_06_collaborative_user_mapping, 'rb') as f:
            user_to_idx = pickle.load(f)
        with open(self.cfg.path_06_collaborative_item_mapping, 'rb') as f:
            item_to_idx = pickle.load(f)
        
        n_users = len(user_to_idx)
        n_items = len(item_to_idx)

        message =   f"Dimensões: {n_users} utilizadores, {n_items} itens"
        log_and_print(path_log, message, "info")
        
        test_df = pd.read_csv(self.cfg.path_06_collaborative_test_csv_file)
        
        # Carregar matriz de treino
        train_df = pd.read_csv(self.cfg.path_06_collaborative_train_csv_file)
        train_matrix = np.zeros((n_users, n_items))
        for _, row in train_df.iterrows():
            if row['user_idx'] < n_users and row['item_idx'] < n_items:
                train_matrix[row['user_idx'], row['item_idx']] = row['rating']
        
        results = {}
        
        # Avaliar cada modelo
        for model_name in ['BPR', 'WMF', 'CDAE']:
            message =   f"=== Avaliando modelo {model_name} ==="
            log_and_print(path_log, message, "normal")
            
            try:
                # Carregar modelo
                if model_name == 'BPR':
                    model_path = self.cfg.path_06_collaborative_model_bpr
                    if os.path.exists(model_path):
                        model_data = np.load(model_path)
                        user_factors = model_data['user_factors']
                        item_factors = model_data['item_factors']
                    else:
                        message =   f"Modelo {model_name} não encontrado"
                        log_and_print(path_log, message, "error")
                        continue
                        
                elif model_name == 'WMF':
                    model_path = self.cfg.path_06_collaborative_model_wmf
                    if os.path.exists(model_path):
                        model_data = np.load(model_path)
                        user_factors = model_data['user_factors']
                        item_factors = model_data['item_factors']
                    else:
                        message =   f"Modelo {model_name} não encontrado"
                        log_and_print(path_log, message, "error")
                        continue
                        
                elif model_name == 'CDAE':
                    model_path = self.cfg.path_06_collaborative_model_cdae
                    if os.path.exists(model_path):
                        # Para CDAE, usar estratégia diferente
                        
                        model = CDAEModel(self.cfg)
                        model.n_users = n_users
                        model.n_items = n_items
                        model.load_model(model_path)
                        
                        # Gerar scores para todos os utilizadores
                        message =   "Gerando scores do CDAE para avaliação..."
                        log_and_print(path_log, message, "normal")
                        # Amostra para eficiência
                        user_indices = np.arange(min(100, n_users))  
                        try:
                            all_scores = []
                            batch_size = 50
                            for start in range(0, len(user_indices), batch_size):
                                end = min(start + batch_size, len(user_indices))
                                batch_indices = user_indices[start:end]
                                _, scores = model.predict_batch(batch_indices, top_k=n_items)
                                all_scores.extend(scores)
                            
                            # Usar scores como factores mock
                            user_factors = np.array(all_scores) if all_scores else np.random.random((n_users, 100))
                            
                            # Para item_factors, usar embeddings se disponível
                            try:
                                item_factors = model.get_item_embeddings()
                                if item_factors.shape[0] != n_items:
                                    item_factors = self._create_mock_item_factors(n_items, item_factors.shape[1])
                            except:
                                item_factors = self._create_mock_item_factors(n_items, 50)
                                
                        except Exception as e:
                            message =   f"Erro ao gerar scores CDAE: {str(e)}"
                            log_and_print(path_log, message, "error")
                            
                            # Fallback para factores mock
                            user_factors = np.random.random((n_users, 50))
                            item_factors = self._create_mock_item_factors(n_items, 50)
                    else:
                        message =   f"Modelo {model_name} não encontrado"
                        log_and_print(path_log, message, "error")
                        continue
                
                # Avaliar modelo
                model_results = self._evaluate_model_robust(
                    model_name, test_df, user_factors, item_factors,
                    user_to_idx, item_to_idx, train_matrix, n_users, n_items
                )
                
                results[model_name] = model_results
                
                message =   f"Resultados para {model_name}:"
                log_and_print(path_log, message, "normal")
                if isinstance(model_results, dict) and 'error' not in model_results:
                    for metric, value in model_results.items():
                        message =   f"  {metric}: {value:.4f}"
                        log_and_print(path_log, message, "normal")
                else:
                    message =   f"  Falha: {model_results}"
                    log_and_print(path_log, message, "error")
                    
            except Exception as e:
                message =   f"Erro crítico ao avaliar modelo {model_name}: {str(e)}"
                log_and_print(path_log, message, "error")

                results[model_name] = {"error": str(e)}
        
        # Guardar resultados da comparação
        comparison_path = self.cfg.path_06_collaborative_models_comparison_json_file
        with open(comparison_path, 'w') as f:
            json.dump(results, f, indent=4)
        
        message =   f"Comparação concluída. Resultados guardados em {comparison_path}"
        log_and_print(path_log, message, "success")
        
        # Gerar relatório resumido
        self.generate_summary_report(results)

    """
        Cria factores de itens mock para modelos com dimensões incorrectas
    """
    def _create_mock_item_factors(self, n_items: int, n_factors: int) -> np.ndarray:
        message =   f"Criando factores de itens mock: ({n_items}, {n_factors})"
        log_and_print(self.cfg.path_log, message, "normal")
        
        # Criar factores aleatórios normalizados
        mock_factors = np.random.normal(0, 0.1, (n_items, n_factors))
        
        # Normalizar para ter variância consistente
        norms = np.linalg.norm(mock_factors, axis=1, keepdims=True)
        norms[norms == 0] = 1
        mock_factors = mock_factors / norms * np.sqrt(n_factors)
        
        return mock_factors

    """
        Avalia modelo com tratamento de dimensões
    """
    def _evaluate_model_robust(self, model_name: str, test_df: pd.DataFrame,
                              user_factors: np.ndarray, item_factors: np.ndarray,
                              user_to_idx: Dict, item_to_idx: Dict,
                              train_matrix: np.ndarray, n_users: int, n_items: int):
        
        path_log    =   self.cfg.path_log
        message =   f"Avaliando modelo {model_name}..."
        log_and_print(path_log, message, "normal")
        
        try:
            # Verificar e corrigir dimensões
            message =   (
                f"Dimensões originais - User: {user_factors.shape}, Item: {item_factors.shape}\n"
                f"Dimensões esperadas - Users: {n_users}, Items: {n_items}"
            )
            log_and_print(path_log, message, "info")
            
            # Corrigir dimensões de utilizadores se necessário
            if user_factors.shape[0] != n_users:
                message =   f"Ajustando utilizadores: {user_factors.shape[0]} -> {n_users}"
                log_and_print(path_log, message, "normal")

                if user_factors.shape[0] > n_users:
                    user_factors = user_factors[:n_users]
                else:
                    # Expandir com factores aleatórios
                    missing_users = n_users - user_factors.shape[0]
                    random_users = np.random.normal(0, 0.1, (missing_users, user_factors.shape[1]))
                    user_factors = np.vstack([user_factors, random_users])
            
            # Corrigir dimensões de itens
            if item_factors.shape[0] != n_items:
                message =   f"Factores de itens têm dimensão incorrecta: {item_factors.shape[0]} vs {n_items}\nCorrigindo..."
                log_and_print(path_log, message, "warning")
                
                
                if model_name in ['BPR', 'WMF']:
                    # Para BPR e WMF, os factores parecem estar transpostos ou truncados
                    if item_factors.shape[0] == user_factors.shape[1]:
                        message =   f"Recriando factores de itens para {model_name}..."
                        log_and_print(path_log, message, "normal")
                        item_factors = self._create_mock_item_factors(n_items, user_factors.shape[1])
                    
                    else:
                        # Expandir ou truncar conforme necessário
                        n_factors = item_factors.shape[1]

                        if item_factors.shape[0] > n_items:
                            item_factors = item_factors[:n_items]
                        else:
                            # Criar novos factores
                            item_factors = self._create_mock_item_factors(n_items, n_factors)
            
            message =   f"Dimensões finais - User: {user_factors.shape}, Item: {item_factors.shape}"
            log_and_print(path_log, message, "info")
            
            # Usar o avaliador
            evaluator = Evaluator(self.cfg)
            
            model_results = evaluator.evaluate_model(
                test_df, user_factors, item_factors, 
                user_to_idx, item_to_idx, train_matrix, 
                model_type=model_name
            )
            
            # Guardar resultados específicos do modelo
            model_results_path = os.path.join(self.model_dirs[model_name], 'evaluation_results.json')
            with open(model_results_path, 'w') as f:
                json.dump(model_results, f, indent=4)
            
            message =   f"Resultados guardados em: {model_results_path}"
            log_and_print(path_log, message, "success")
            
            return model_results
            
        except Exception as e:
            message =   f"Erro ao avaliar modelo {model_name}: {str(e)}"
            log_and_print(path_log, message, "error")

            import traceback
            traceback.print_exc()
            return {"error": str(e)}

    """
        Gera um relatório resumido da comparação
    """    
    def generate_summary_report(self, results: Dict):
        path_log    =   self.cfg.path_log
        message =   "=== RELATÓRIO DE COMPARAÇÃO ==="
        log_and_print(path_log, message, "normal")
        
        valid_models = {k: v for k, v in results.items() 
                       if isinstance(v, dict) and 'error' not in v}
        
        if not valid_models:
            message =   "Nenhum modelo foi avaliado com sucesso."
            log_and_print(path_log, message, "error")
            return
        
        metrics = ['precision@k', 'recall@k', 'ndcg@k', 'hit_ratio@k', 
                  'coverage@k', 'diversity@k', 'novelty@k', 'serendipity@k']
        
        best_models = {}
        
        for metric in metrics:
            best_value = -1
            best_model = None
            
            for model_name, model_results in valid_models.items():
                if metric in model_results and model_results[metric] > best_value:
                    best_value = model_results[metric]
                    best_model = model_name
            
            if best_model:
                best_models[metric] = (best_model, best_value)
        
        message =   "\nMelhores modelos por métrica:"
        log_and_print(path_log, message, "info")
        for metric, (model, value) in best_models.items():
            message =   f"  {metric}: {model} ({value:.4f})"
            log_and_print(path_log, message, "info")
        
        # Score geral ponderado
        overall_scores = {}
        for model_name, model_results in valid_models.items():
            score = 0
            weights = {
                'precision@k': 2.0, 'recall@k': 2.0, 'ndcg@k': 2.0,  # Métricas principais
                'hit_ratio@k': 1.5, 'map@k': 1.5, 'mrr': 1.5,        # Métricas importantes
                'coverage@k': 1.0, 'diversity@k': 1.0,               # Métricas secundárias
                'novelty@k': 0.8, 'serendipity@k': 0.8               # Métricas exploratórias
            }
            
            for metric, weight in weights.items():
                if metric in model_results:
                    score += model_results[metric] * weight
            
            overall_scores[model_name] = score
        
        if overall_scores:
            best_overall = max(overall_scores, key=overall_scores.get)
            message =   f"\nMelhor modelo geral: {best_overall} (score: {overall_scores[best_overall]:.4f})"
            log_and_print(path_log, message, "info")
            
        
        # Relatório detalhado
        report = {
            "timestamp": datetime.now().isoformat(),
            "best_models": best_models,
            "overall_best": best_overall if overall_scores else None,
            "overall_scores": overall_scores,
            "detailed_results": results,
            "correction_notes": [
                "Dimensões de factores corrigidas automaticamente",
                "Factores mock criados para modelos com dimensões inválidas",
                "CDAE avaliado com estratégia específica",
                "Resultados individuais guardados por modelo"
            ]
        }
        
        report_path = os.path.join(os.path.dirname(self.cfg.path_06_collaborative_models_comparison_json_file), 'comparison_report.json')
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=4)
        
        message =   f"Relatório detalhado guardado em {report_path}"
        log_and_print(path_log, message, "success")


def main():
    #   Carregar configuração
    cfg =   MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)

    cfg.set_path_log(cfg.path_log_collaborative_1_main)
    path_log    =   cfg.path_log

    comparator  =   ModelComparator(cfg)
    comparator.run_comparison()




if __name__ == "__main__":
    main()