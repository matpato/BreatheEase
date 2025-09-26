import numpy as np
import pandas as pd
import configparser
import pickle
from scipy import sparse
import os
import time
from typing import Dict
import tensorflow as tf
from tensorflow.keras.layers import (Input, Dense, Dropout, Embedding, Flatten, 
                                   Concatenate, BatchNormalization, Layer)
from tensorflow.keras.models import Model
# from tensorflow.keras.regularizers import l2
from tensorflow.keras.regularizers import l1_l2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import gc

#   Configurar TensorFlow para melhor performance
tf.config.experimental.enable_tensor_float_32_execution(False)

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print


class CDAEModel:
    """
        Inicializa o modelo CDAE
    """
    def __init__(self, config: MyConfiguration):
        self.cfg = config
        
        self.n_users    =   0
        self.n_items    =   0

        self.model          =   None
        self.encoder_model  =   None
        
        #   Definir estratégia de distribuição se disponível
        self.strategy = tf.distribute.get_strategy()
        log_and_print(self.cfg.path_log, f"Usando estratégia: {self.strategy}", "normal")

    """
        Treina o modelo CDAE com callbacks e validação
    """
    def train(self, interaction_matrix: sparse.csr_matrix):
        path_log    =   self.cfg.path_log
        log_and_print(path_log, "A treinar modelo CDAE...", "normal")
        start_time  =   time.time()
        
        #   Construir modelo
        self.model  =   self.build_model()
        message =   f"Modelo construído com {self.model.count_params()} parâmetros"
        log_and_print(path_log, message, "success")
        self.model.summary()
        
        #   Parâmetros de treino
        batch_size  =   self.cfg.cdae_batch_size
        epochs      =   self.cfg.cdae_epochs
        patience    =   self.cfg.cdae_patience
        
        #   Calcular steps per epoch
        steps_per_epoch =   max(1, interaction_matrix.shape[0] // batch_size)
        
        message =   (
            f"Configuração de treino:"
            f"  Batch size: {batch_size}"
            f"  Épocas: {epochs}"
            f"  Steps per epoch: {steps_per_epoch}"
            f"  Patience: {patience}"
        )
        
        #   Callbacks
        # model_path  =   self.cfg.path_06_collaborative_model.replace('.npz', '_cdae_best.h5')
        model_path  =   self.cfg.path_06_collaborative_model_cdae_best
        
        callbacks   =   [
            EarlyStopping(
                monitor='loss',
                patience=patience,
                restore_best_weights=True,
                min_delta=0.0001,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='loss',
                factor=0.5,
                patience=patience//2,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                model_path,
                monitor='loss',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            )
        ]
        
        #   Gerador de dados
        train_generator =   self.create_data_generator(
            interaction_matrix, 
            batch_size=batch_size, 
            shuffle=True
        )
        
        #   Treinar modelo
        try:
            history =   self.model.fit(
                train_generator,
                steps_per_epoch=steps_per_epoch,
                epochs=epochs,
                callbacks=callbacks,
                verbose=1,
                max_queue_size=10,
                workers=1,
                use_multiprocessing=False
            )
            
            log_and_print(path_log, "Treino concluído!", "success")
            message =   f"Loss final: {history.history['loss'][-1]:.6f}"
            log_and_print(path_log, message, "info")
            
            #   Carregar melhores pesos se disponível
            if os.path.exists(model_path):
                self.model.load_weights(model_path)
                log_and_print(path_log, "Carregados os melhores pesos do treino", "success")
                
        except Exception as e:
            message =   f"Erro durante o treino: {str(e)}"
            log_and_print(path_log, message, "error")
            raise
        
        end_time    =   time.time()
        message =   f"Tempo total de treino: {end_time - start_time:.2f} segundos"
        log_and_print(path_log, message, "info")
        
        #   Limpar memória
        tf.keras.backend.clear_session()
        gc.collect()

    """
        Constrói o modelo CDAE com arquitetura melhorada
    """
    def build_model(self):
        path_log    =   self.cfg.path_log
        
        hidden_factors      =   self.cfg.cdae_hidden_factors
        corruption_level    =   self.cfg.cdae_corruption_level
        dropout_rate        =   self.cfg.cdae_dropout_rate
        reg_rate            =   self.cfg.cdae_reg_rate
        
        message =   (
            f"Construindo modelo CDAE:\n"
            f"  Hidden factors: {hidden_factors}\n"
            f"  Corruption level: {corruption_level}\n"
            f"  Dropout rate: {dropout_rate}\n"
            f"  Regularization: {reg_rate}\n"
        )
        log_and_print(path_log, message, "normal")
        
        with self.strategy.scope():
            #   Entradas
            user_input  =   Input(shape=(1,), name='user_input', dtype='int32')
            item_input  =   Input(shape=(self.n_items,), name='item_input', dtype='float32')
            
            #   Embedding do utilizador com regularização
            user_embedding_dim  =   min(64, hidden_factors // 2)
            user_embedding      =   Embedding(
                self.n_users, 
                user_embedding_dim,
                embeddings_initializer='glorot_uniform',
                embeddings_regularizer=l1_l2(l1=0.0, l2=reg_rate),
                name='user_embedding'
            )(user_input)

            user_embedding  =   Flatten(name='user_flatten')(user_embedding)
            
            #   Camada de corrupção personalizada
            corrupted_input =   CorruptionLayer(
                corruption_level=corruption_level,
                name='corruption_layer'
            )(item_input)
            
            #    === Encoder com múltiplas camadas ===
            #   Primeira camada do encoder
            encoded =   Dense(
                hidden_factors,
                activation='relu',
                kernel_initializer='he_normal',
                kernel_regularizer=l1_l2(l1=0.0, l2=reg_rate),
                name='encoder_layer_1'
            )(corrupted_input)
            encoded =   BatchNormalization(name='encoder_bn_1')(encoded)
            encoded =   Dropout(dropout_rate, name='encoder_dropout_1')(encoded)
            
            #   Segunda camada do encoder (bottleneck)
            bottleneck_dim  =   hidden_factors // 2
            encoded =   Dense(
                bottleneck_dim,
                activation='relu',
                kernel_initializer='he_normal',
                kernel_regularizer=l1_l2(l1=0.0, l2=reg_rate),
                name='encoder_layer_2'
            )(encoded)
            encoded =   BatchNormalization(name='encoder_bn_2')(encoded)
            encoded =   Dropout(dropout_rate, name='encoder_dropout_2')(encoded)
            
            #   Concatenar com embedding do utilizador
            if user_embedding_dim == bottleneck_dim:
                combined    =   Concatenate(name='user_item_concat')([user_embedding, encoded])
            else:
                #   Ajustar dimensões se necessário
                user_proj   =   Dense(
                    bottleneck_dim,
                    activation='relu',
                    kernel_regularizer=l1_l2(l1=0.0, l2=reg_rate),
                    name='user_projection'
                )(user_embedding)
                combined    =   Concatenate(name='user_item_concat')([user_proj, encoded])
            
            #   === Decoder com múltiplas camadas ===
            #   Primeira camada do decoder
            decoded =   Dense(
                hidden_factors,
                activation='relu',
                kernel_initializer='he_normal',
                kernel_regularizer=l1_l2(l1=0.0, l2=reg_rate),
                name='decoder_layer_1'
            )(combined)
            decoded =   BatchNormalization(name='decoder_bn_1')(decoded)
            decoded =   Dropout(dropout_rate, name='decoder_dropout_1')(decoded)
            
            # Segunda camada do decoder
            decoded =   Dense(
                hidden_factors * 2,
                activation='relu',
                kernel_initializer='he_normal',
                kernel_regularizer=l1_l2(l1=0.0, l2=reg_rate),
                name='decoder_layer_2'
            )(decoded)
            decoded =   BatchNormalization(name='decoder_bn_2')(decoded)
            decoded =   Dropout(dropout_rate, name='decoder_dropout_2')(decoded)
            
            # Camada de saída
            output = Dense(
                self.n_items, 
                activation='sigmoid',
                kernel_initializer='glorot_uniform',
                kernel_regularizer=l1_l2(l1=0.0, l2=reg_rate),
                name='output_layer'
            )(decoded)
            
            #  === Modelo principal  ===
            model   =   Model(inputs=[user_input, item_input], outputs=output, name='CDAE_Model')
            
            #   Modelo encoder para extrair representações
            self.encoder_model  =   Model(
                inputs=[user_input, item_input], 
                outputs=encoded,
                name='CDAE_Encoder'
            )
            
            #   Compilar modelo
            learning_rate   =   self.cfg.cdae_learning_rate
            
            optimizer   =   tf.keras.optimizers.Adam(
                learning_rate=learning_rate,
                beta_1=0.9,
                beta_2=0.999,
                epsilon=1e-7
            )
            
            model.compile(
                optimizer=optimizer,
                loss='binary_crossentropy',
                metrics=['mae', 'mse'],
                run_eagerly=False
            )
        
        return model

    """
        Gerador de dados otimizado para CDAE
    """
    def create_data_generator(self, interaction_matrix: sparse.csr_matrix, batch_size: int = 32, shuffle: bool = True):
        n_users             =   interaction_matrix.shape[0]
        corruption_level    =   self.cfg.cdae_corruption_level
        
        #   Converter para array denso para melhor performance
        if sparse.issparse(interaction_matrix):
            interaction_dense   =   interaction_matrix.toarray().astype('float32')
        else:
            interaction_dense   =   interaction_matrix.astype('float32')
        
        #   Normalizar interações para [0,1]
        interaction_dense   =   (interaction_dense > 0).astype('float32')
        
        user_indices    =   np.arange(n_users)
        
        while True:
            if shuffle:
                np.random.shuffle(user_indices)
            
            for start_idx in range(0, n_users, batch_size):
                end_idx     =   min(start_idx + batch_size, n_users)
                batch_users =   user_indices[start_idx:end_idx]
                
                #   Obter interações do batch
                batch_interactions  =   interaction_dense[batch_users]
                
                #   Durante treino, não aplicamos corrupção aqui pois é feita na camada personalizada
                yield [batch_users, batch_interactions], batch_interactions
    
    """
        Guarda o modelo treinado
    """
    def save_model(self, model_path: str = None):
        path_log    =   self.cfg.path_log
        if model_path is None:
            # model_path = self.cfg.path_06_collaborative_model.replace('.npz', '_cdae.h5')
            model_path  =   self.cfg.path_06_collaborative_model_cdae

        model_dir   =   os.path.dirname(model_path)
        os.makedirs(model_dir, exist_ok=True)
        
        try:
            #   Guardar o modelo completo
            self.model.save(model_path, save_format='h5')
            
            #   Também guardar embeddings de itens se disponível
            try:
                item_embeddings =   self.get_item_embeddings()
                embeddings_path =   model_path.replace('.h5', '_embeddings.npz')
                np.savez(embeddings_path, 
                        item_embeddings=item_embeddings,
                        n_users=self.n_users,
                        n_items=self.n_items)
                
                message =   f"Embeddings guardados em {embeddings_path}"
                log_and_print(path_log, message, "info")
            except Exception as e:
                message =   f"Não foi possível guardar embeddings: {str(e)}"
                log_and_print(path_log, message, "error")
            
            message =   f"Modelo CDAE guardado em {model_path}"
            log_and_print(path_log, message, "info")
            
        except Exception as e:
            message =   f"Erro ao guardar modelo: {str(e)}"
            log_and_print(path_log, message, "info")

            # Tentar guardar apenas os pesos
            try:
                weights_path    =   model_path.replace('.h5', '_weights.h5')
                self.model.save_weights(weights_path)
                
                message =   f"Pesos do modelo guardados em {weights_path}"
                log_and_print(path_log, message, "info")
            except Exception as e2:
                message =   f"Erro ao guardar pesos: {str(e2)}"
                log_and_print(path_log, message, "error")
    
    """
        Extrai embeddings de itens do modelo treinado
    """
    def get_item_embeddings(self):
        path_log    =   self.cfg.path_log

        if self.model is None:
            log_and_print(path_log, "Modelo não treinado", "error")
            raise ValueError("Modelo não treinado")
        
        try:
            #   Tentar obter da camada de saída
            output_layer    =   self.model.get_layer('output_layer')
            weights         =   output_layer.get_weights()
            
            if len(weights) > 0:
                #   Usar os pesos da camada de saída como embeddings
                return weights[0].T #  Transpor para ter forma (n_items, embedding_dim)
            else:
                #   Fallback: usar representações do encoder
                message =   "Usando representações do encoder como embeddings de itens"
                log_and_print(path_log, "Modelo não treinado", "normal")
                sample_size     =   min(100, self.n_items)
                sample_items    =   np.eye(self.n_items)[:sample_size]
                sample_users    =   np.zeros(sample_size, dtype='int32')
                
                embeddings  =   self.encoder_model.predict([sample_users, sample_items], verbose=0)
                
                #   Expandir para todos os itens se necessário
                if sample_size < self.n_items:
                    full_embeddings =   np.random.normal(0, 0.1, (self.n_items, embeddings.shape[1]))
                    full_embeddings[:sample_size]   =   embeddings
                    return full_embeddings
                else:
                    return embeddings
                    
        except Exception as e:
            log_and_print(path_log, f"Erro ao extrair embeddings: {str(e)}", "error")

            #   Fallback: embeddings aleatórios
            embedding_dim   =   self.cfg.cdae_hidden_factors // 2
            return np.random.normal(0, 0.1, (self.n_items, embedding_dim))
    
    """
        Carrega um modelo treinado
    """
    def load_model(self, model_path: str = None):
        path_log    =   self.cfg.path_log

        if model_path is None:
            # model_path = self.cfg.path_06_collaborative_model.replace('.npz', '_cdae.h5')
            model_path  =   self.cfg.path_06_collaborative_model_cdae
        
        try:
            #   Registar camadas personalizadas
            custom_objects  =   {'CorruptionLayer': CorruptionLayer}
            
            self.model  =   tf.keras.models.load_model(
                model_path, 
                custom_objects=custom_objects,
                compile=False
            )
            
            #   Recompilar o modelo
            learning_rate   =   self.cfg.cdae_learning_rate
            optimizer       =   tf.keras.optimizers.Adam(learning_rate=learning_rate)
            
            self.model.compile(
                optimizer=optimizer,
                loss='binary_crossentropy',
                metrics=['mae', 'mse']
            )
            
            #   Tentar carregar o encoder se disponível
            try:
                encoder_layers  =   [l for l in self.model.layers if 'encoder_layer_2' in l.name]
                if encoder_layers:
                    encoded_output      =   encoder_layers[0].output
                    self.encoder_model  =   Model(
                        inputs=self.model.input,
                        outputs=encoded_output
                    )
            except:
                log_and_print(path_log, "Não foi possível reconstruir o encoder", "error")

            message =   f"Modelo CDAE carregado de {model_path}"
            log_and_print(path_log, message, "success")
            
        except Exception as e:
            message =   f"Erro ao carregar modelo: {str(e)}"
            log_and_print(path_log, message, "error")
            raise
    
    """
        Gera previsões para um utilizador
    """
    def predict(self, user_idx: int, top_k: int = 10):
        indices, scores =   self.predict_batch(np.array([user_idx]), top_k)
        return indices[0], scores[0]
    
    """
        Previsão em batch otimizada para CDAE
    """
    def predict_batch(self, user_indices: np.ndarray, top_k: int = 10):
        if self.model is None:
            log_and_print(self.cfg.path_log, "Modelo não treinado", "error")
            raise ValueError("Modelo não treinado")
        
        batch_size  =   min(512, self.cfg.prediction_batch_size)
        n_users     =   len(user_indices)
        
        all_scores  =   []
        
        #   Processar em batches para gestão de memória
        for start in range(0, n_users, batch_size):
            end =   min(start + batch_size, n_users)
            batch_user_indices  =   user_indices[start:end]
            
            #   Criar input vazio para os itens
            user_array  =   batch_user_indices.astype('int32')
            item_array  =   np.zeros((len(batch_user_indices), self.n_items), dtype='float32')
            
            #   Fazer previsão
            try:
                batch_scores    =   self.model.predict(
                    [user_array, item_array], 
                    verbose=0, 
                    batch_size=min(batch_size, len(batch_user_indices))
                )
                all_scores.extend(batch_scores)
            except Exception as e:
                message =   f"Erro na previsão do batch {start}-{end}: {str(e)}"
                log_and_print(self.cfg.path_log, message, "error")
                
                #   Em caso de erro, retornar scores aleatórios
                fallback_scores =   np.random.random((len(batch_user_indices), self.n_items))
                all_scores.extend(fallback_scores)
        
        all_scores  =   np.array(all_scores)
        
        #   Obter top K para cada utilizador
        all_top_indices =   []
        all_top_scores  =   []
        
        for i, scores in enumerate(all_scores):
            #   Adicionar pequeno ruído para quebrar empates
            scores  =   scores + np.random.normal(0, 1e-10, len(scores))
            
            top_indices =   np.argsort(scores)[-top_k:][::-1]
            all_top_indices.append(top_indices)
            all_top_scores.append(scores[top_indices])
        
        return all_top_indices, all_top_scores


"""
    Camada personalizada de corrupção para CDAE
"""
class CorruptionLayer(Layer):
    def __init__(self, corruption_level=0.3, **kwargs):
        super().__init__(**kwargs)
        self.corruption_level   =   corruption_level
        
    def call(self, inputs, training=None):
        if training:
            #   Durante treino, aplica dropout
            return tf.nn.dropout(inputs, rate=self.corruption_level)
        else:
            #   Durante inferência, não aplica dropout
            return inputs
    
    def get_config(self):
        config  =   super().get_config()
        config.update({'corruption_level': self.corruption_level})
        return config
    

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
    
    #   Criar matriz de interação binária
    interaction_matrix  =   sparse.csr_matrix(
        ((train_df['rating'] > 0).astype(np.float32), 
         (train_df['user_idx'], train_df['item_idx'])),
        shape=(n_users, n_items)
    )
    
    del train_df
    gc.collect()
    
    model           =   CDAEModel(cfg)
    model.n_users   =   n_users
    model.n_items   =   n_items

    log_and_print(path_log, "A iniciar treino do modelo...", "normal")
    model.train(interaction_matrix)
    model.save_model()
    log_and_print(path_log, "Treino do modelo concluído e guardado.", "success")

if __name__ == "__main__":
    main()