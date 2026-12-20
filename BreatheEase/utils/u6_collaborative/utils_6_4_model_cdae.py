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
import gc
import tensorflow as tf
from tensorflow.keras.layers import (Input, Dense, Dropout, Embedding, Flatten,
                                     Concatenate, BatchNormalization, Layer)
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l1_l2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, Callback

#   Configurar TensorFlow para melhor performance
tf.config.experimental.enable_tensor_float_32_execution(False)

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u0_system.utils_0_1_prints import log_and_print
from utils.u6_collaborative.utils_6_12_common import (
    get_seed, set_global_seed, load_mappings, build_interaction_matrix,
    read_split, get_validation_path
)


"""
    Camada personalizada de corrupção para CDAE
"""
class CorruptionLayer(Layer):
    def __init__(self, corruption_level=0.3, **kwargs):
        super().__init__(**kwargs)
        self.corruption_level   =   corruption_level

    def call(self, inputs, training=None):
        if training:
            #   Máscara binária: zera entradas com probabilidade corruption_level
            #   SEM rescaling - o vetor de interações mantém os valores 0/1 originais
            mask = tf.cast(
                tf.random.uniform(tf.shape(inputs)) >= self.corruption_level,
                dtype=inputs.dtype
            )
            return inputs * mask
        else:
            return inputs

    def get_config(self):
        config  =   super().get_config()
        config.update({'corruption_level': self.corruption_level})
        return config


"""
    Calcula recall@k na VALIDAÇÃO no fim de cada época e coloca o valor em logs['val_recall'].
    Os callbacks seguintes (EarlyStopping, ReduceLROnPlateau, ModelCheckpoint) monitorizam
    esse valor em vez da loss de treino (que premiava o sobreajuste).
"""
class ValidationRecallCallback(Callback):
    def __init__(self, train_binary: np.ndarray, val_binary: np.ndarray, k: int = 10, batch_size: int = 512):
        super().__init__()
        self.train_binary   =   train_binary
        self.val_binary     =   val_binary
        self.k              =   k
        self.batch_size     =   batch_size
        self.eval_users     =   np.where(val_binary.sum(axis=1) > 0)[0]

    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            return
        recalls =   []
        for start in range(0, len(self.eval_users), self.batch_size):
            users   =   self.eval_users[start:start + self.batch_size]
            inputs  =   self.train_binary[users]
            scores  =   self.model.predict([users.astype('int32'), inputs], verbose=0, batch_size=self.batch_size)
            scores  =   np.where(inputs > 0, -np.inf, scores)
            k       =   min(self.k, scores.shape[1])
            top     =   np.argpartition(-scores, k - 1, axis=1)[:, :k]
            hits    =   np.take_along_axis(self.val_binary[users], top, axis=1).sum(axis=1)
            recalls.append(hits / np.maximum(self.val_binary[users].sum(axis=1), 1))
        logs['val_recall']  =   float(np.mean(np.concatenate(recalls))) if recalls else 0.0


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
        self.train_matrix   =   None
        self.train_binary   =   None
        #   Definir estratégia de distribuição se disponível
        self.strategy = tf.distribute.get_strategy()
        log_and_print(self.cfg.path_log, f"Usando estratégia: {self.strategy}", "normal")

    def set_train_matrix(self, train_matrix: np.ndarray):
        """Define a matriz de treino para uso na inferência (é binarizada internamente)."""
        self.train_matrix   =   train_matrix
        self.train_binary   =   (np.asarray(train_matrix) > 0).astype('float32')

    """
        Treina o modelo CDAE com callbacks e validação
    """
    def train(self, interaction_matrix: sparse.csr_matrix, validation_matrix: np.ndarray = None):
        path_log    =   self.cfg.path_log
        log_and_print(path_log, "A treinar modelo CDAE...", "normal")
        start_time  =   time.time()

        #   Sementes
        seed    =   get_seed(self.cfg)
        set_global_seed(seed)
        if seed is not None:
            log_and_print(path_log, f"Semente aleatória fixa (reprodutível): {seed}", "info")
        else:
            log_and_print(path_log, "Semente aleatória: modo aleatório (random_state < 0)", "info")

        #   Construir modelo
        self.model  =   self.build_model()
        message =   f"Modelo construído com {self.model.count_params()} parâmetros"
        log_and_print(path_log, message, "success")
        self.model.summary()

        #   Parâmetros de treino
        batch_size  =   self.cfg.cdae_batch_size
        epochs      =   self.cfg.cdae_epochs
        patience    =   self.cfg.cdae_patience

        steps_per_epoch =   max(1, int(np.ceil(interaction_matrix.shape[0] / batch_size)))

        #   Matrizes binárias (treino e validação)
        if sparse.issparse(interaction_matrix):
            train_binary    =   (interaction_matrix.toarray() > 0).astype('float32')
        else:
            train_binary    =   (np.asarray(interaction_matrix) > 0).astype('float32')

        has_validation  =   validation_matrix is not None and (np.asarray(validation_matrix) > 0).any()
        if has_validation:
            val_binary  =   (np.asarray(validation_matrix) > 0).astype('float32')
            #   Só conta como acerto o que o utilizador ainda não viu no treino
            val_binary[train_binary > 0]    =   0.0
            has_validation  =   val_binary.sum() > 0

        monitor, mode   =   ('val_recall', 'max') if has_validation else ('loss', 'min')

        message =   (
            f"Configuração de treino: batch={batch_size} | épocas={epochs} | steps/época={steps_per_epoch} "
            f"| patience={patience} | monitor={monitor} ({mode})"
        )
        log_and_print(path_log, message, "info")
        if not has_validation:
            log_and_print(path_log, "validation.csv não encontrado/vazio: early stopping pela loss de treino", "warning")

        model_path  =   self.cfg.path_06_collaborative_model_cdae_best
        os.makedirs(os.path.dirname(model_path), exist_ok=True)

        callbacks   =   []
        if has_validation:
            #   Tem de vir ANTES dos callbacks que monitorizam 'val_recall'
            callbacks.append(ValidationRecallCallback(
                train_binary, val_binary, k=self.cfg.evaluation_top_k, batch_size=min(512, self.cfg.prediction_batch_size)
            ))

        callbacks.extend([
            EarlyStopping(
                monitor=monitor, mode=mode,
                patience=patience, restore_best_weights=True,
                min_delta=0.0001, verbose=1
            ),
            ReduceLROnPlateau(
                monitor=monitor, mode=mode,
                factor=0.5, patience=max(1, patience // 2),
                min_lr=1e-7, verbose=1
            ),
            ModelCheckpoint(
                model_path, monitor=monitor, mode=mode,
                save_best_only=True, save_weights_only=False, verbose=1
            )
        ])

        train_generator =   self.create_data_generator(train_binary, batch_size=batch_size, shuffle=True)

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
            log_and_print(path_log, f"Loss final: {history.history['loss'][-1]:.6f}", "info")
            if has_validation:
                best    =   max(history.history['val_recall'])
                log_and_print(path_log, f"Melhor recall@{self.cfg.evaluation_top_k} na validação: {best:.4f}", "info")

            #   restore_best_weights já repõe os melhores pesos; o checkpoint serve de redundância
            if os.path.exists(model_path):
                try:
                    self.model.load_weights(model_path)
                    log_and_print(path_log, "Carregados os melhores pesos do treino", "success")
                except Exception as e:
                    log_and_print(path_log, f"Pesos do checkpoint não carregados ({e}); mantêm-se os atuais", "warning")

        except Exception as e:
            log_and_print(path_log, f"Erro durante o treino: {str(e)}", "error")
            raise

        log_and_print(path_log, f"Tempo total de treino: {time.time() - start_time:.2f} segundos", "info")
        gc.collect()

    """
        Constrói o modelo CDAE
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
            user_input  =   Input(shape=(1,), name='user_input', dtype='int32')
            item_input  =   Input(shape=(self.n_items,), name='item_input', dtype='float32')

            user_embedding_dim  =   min(64, hidden_factors // 2)
            user_embedding      =   Embedding(
                self.n_users,
                user_embedding_dim,
                embeddings_initializer='glorot_uniform',
                embeddings_regularizer=l1_l2(l1=0.0, l2=reg_rate),
                name='user_embedding'
            )(user_input)
            user_embedding  =   Flatten(name='user_flatten')(user_embedding)

            corrupted_input =   CorruptionLayer(corruption_level=corruption_level, name='corruption_layer')(item_input)

            #   === Encoder ===
            encoded =   Dense(
                hidden_factors, activation='relu', kernel_initializer='he_normal',
                kernel_regularizer=l1_l2(l1=0.0, l2=reg_rate), name='encoder_layer_1'
            )(corrupted_input)
            encoded = BatchNormalization(name='encoder_bn_1', momentum=0.9, epsilon=1e-5)(encoded)
            encoded =   Dropout(dropout_rate, name='encoder_dropout_1')(encoded)

            bottleneck_dim  =   hidden_factors // 2
            encoded =   Dense(
                bottleneck_dim, activation='relu', kernel_initializer='he_normal',
                kernel_regularizer=l1_l2(l1=0.0, l2=reg_rate), name='encoder_layer_2'
            )(encoded)
            encoded = BatchNormalization(name='encoder_bn_2', momentum=0.9, epsilon=1e-5)(encoded)
            encoded =   Dropout(dropout_rate, name='encoder_dropout_2')(encoded)

            if user_embedding_dim == bottleneck_dim:
                combined    =   Concatenate(name='user_item_concat')([user_embedding, encoded])
            else:
                user_proj   =   Dense(
                    bottleneck_dim, activation='relu',
                    kernel_regularizer=l1_l2(l1=0.0, l2=reg_rate), name='user_projection'
                )(user_embedding)
                combined    =   Concatenate(name='user_item_concat')([user_proj, encoded])

            #   === Decoder ===
            decoded =   Dense(
                hidden_factors, activation='relu', kernel_initializer='he_normal',
                kernel_regularizer=l1_l2(l1=0.0, l2=reg_rate), name='decoder_layer_1'
            )(combined)
            decoded = BatchNormalization(name='decoder_bn_1', momentum=0.9, epsilon=1e-5)(decoded)
            decoded =   Dropout(dropout_rate, name='decoder_dropout_1')(decoded)

            decoded =   Dense(
                hidden_factors * 2, activation='relu', kernel_initializer='he_normal',
                kernel_regularizer=l1_l2(l1=0.0, l2=reg_rate), name='decoder_layer_2'
            )(decoded)
            decoded = BatchNormalization(name='decoder_bn_2', momentum=0.9, epsilon=1e-5)(decoded)
            decoded =   Dropout(dropout_rate, name='decoder_dropout_2')(decoded)

            output = Dense(
                self.n_items, activation='sigmoid', kernel_initializer='glorot_uniform',
                kernel_regularizer=l1_l2(l1=0.0, l2=reg_rate), name='output_layer'
            )(decoded)

            model   =   Model(inputs=[user_input, item_input], outputs=output, name='CDAE_Model')

            self.encoder_model  =   Model(inputs=[user_input, item_input], outputs=encoded, name='CDAE_Encoder')

            optimizer   =   tf.keras.optimizers.Adam(
                learning_rate=self.cfg.cdae_learning_rate, beta_1=0.9, beta_2=0.999, epsilon=1e-7
            )

            model.compile(
                optimizer=optimizer,
                loss='binary_crossentropy',
                metrics=['mae', 'mse'],
                run_eagerly=False
            )

        return model

    """
        Gerador de dados para CDAE (a matriz já vem binária)
    """
    def create_data_generator(self, interaction_matrix, batch_size: int = 32, shuffle: bool = True):
        if sparse.issparse(interaction_matrix):
            interaction_dense   =   interaction_matrix.toarray()
        else:
            interaction_dense   =   np.asarray(interaction_matrix)
        interaction_dense   =   (interaction_dense > 0).astype('float32')

        n_users         =   interaction_dense.shape[0]
        user_indices    =   np.arange(n_users)

        while True:
            if shuffle:
                np.random.shuffle(user_indices)

            for start_idx in range(0, n_users, batch_size):
                batch_users         =   user_indices[start_idx:min(start_idx + batch_size, n_users)]
                batch_interactions  =   interaction_dense[batch_users]
                #   A corrupção é aplicada pela CorruptionLayer
                yield [batch_users.astype('int32'), batch_interactions], batch_interactions

    """
        Guarda o modelo treinado
    """
    def save_model(self, model_path: str = None):
        path_log    =   self.cfg.path_log
        if model_path is None:
            model_path  =   self.cfg.path_06_collaborative_model_cdae

        os.makedirs(os.path.dirname(model_path), exist_ok=True)

        try:
            #   A extensão .h5 define o formato
            self.model.save(model_path)

            try:
                item_embeddings =   self.get_item_embeddings()
                embeddings_path =   model_path.replace('.h5', '_embeddings.npz')
                np.savez(embeddings_path, item_embeddings=item_embeddings,
                         n_users=self.n_users, n_items=self.n_items)
                log_and_print(path_log, f"Embeddings guardados em {embeddings_path}", "info")
            except Exception as e:
                log_and_print(path_log, f"Não foi possível guardar embeddings: {str(e)}", "error")

            log_and_print(path_log, f"Modelo CDAE guardado em {model_path}", "info")

        except Exception as e:
            log_and_print(path_log, f"Erro ao guardar modelo: {str(e)}", "error")
            try:
                weights_path    =   model_path.replace('.h5', '_weights.h5')
                self.model.save_weights(weights_path)
                log_and_print(path_log, f"Pesos do modelo guardados em {weights_path}", "info")
            except Exception as e2:
                log_and_print(path_log, f"Erro ao guardar pesos: {str(e2)}", "error")

    """
        Extrai embeddings de itens (pesos da camada de saída transpostos)
    """
    def get_item_embeddings(self):
        if self.model is None:
            log_and_print(self.cfg.path_log, "Modelo não treinado", "error")
            raise ValueError("Modelo não treinado")

        weights =   self.model.get_layer('output_layer').get_weights()
        return weights[0].T     #  (n_items, hidden*2)

    """
        Carrega um modelo treinado
    """
    def load_model(self, model_path: str = None):
        path_log    =   self.cfg.path_log

        if model_path is None:
            best_path = self.cfg.path_06_collaborative_model_cdae_best
            if os.path.exists(best_path):
                model_path = best_path
                log_and_print(path_log, "A carregar o melhor modelo do treino", "info")
            else:
                model_path = self.cfg.path_06_collaborative_model_cdae
                log_and_print(path_log, "Melhor modelo não encontrado. A carregar modelo final.", "warning")

        try:
            self.model  =   tf.keras.models.load_model(
                model_path, custom_objects={'CorruptionLayer': CorruptionLayer}, compile=False
            )

            self.model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=self.cfg.cdae_learning_rate),
                loss='binary_crossentropy', metrics=['mae', 'mse']
            )

            try:
                encoder_layers  =   [l for l in self.model.layers if 'encoder_layer_2' in l.name]
                if encoder_layers:
                    self.encoder_model  =   Model(inputs=self.model.input, outputs=encoder_layers[0].output)
            except Exception:
                log_and_print(path_log, "Não foi possível reconstruir o encoder", "error")

            #   Dimensões vêm do próprio modelo
            self.n_items    =   int(self.model.get_layer('output_layer').units)
            self.n_users    =   int(self.model.get_layer('user_embedding').input_dim)

            log_and_print(path_log, f"Modelo CDAE carregado de {model_path}", "success")

        except Exception as e:
            log_and_print(path_log, f"Erro ao carregar modelo: {str(e)}", "error")
            raise

    """
        Scores de TODOS os itens para um conjunto de utilizadores (n_users_batch x n_items).
        A entrada é a matriz de treino BINARIZADA (igual ao que o modelo viu no treino).
    """
    def predict_scores(self, user_indices: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise ValueError("Modelo não treinado")
        if self.train_binary is None:
            raise ValueError("Matriz de treino não definida. Chame set_train_matrix primeiro.")

        user_indices    =   np.asarray(user_indices)
        batch_size      =   int(self.cfg.prediction_batch_size)
        all_scores      =   []

        for start in range(0, len(user_indices), batch_size):
            batch_users =   user_indices[start:start + batch_size]
            item_vectors    =   self.train_binary[batch_users]
            scores  =   self.model.predict(
                [batch_users.astype('int32'), item_vectors], verbose=0, batch_size=len(batch_users)
            )
            all_scores.append(scores)

        return np.vstack(all_scores) if all_scores else np.zeros((0, self.n_items))

    """
        Compatibilidade: top-k por utilizador como (lista de índices, lista de scores)
    """
    def predict_batch(self, user_indices: np.ndarray, top_k: int = 10):
        scores  =   self.predict_scores(user_indices)
        all_top_indices, all_top_scores =   [], []
        for row in scores:
            top =   np.argsort(row)[-top_k:][::-1]
            all_top_indices.append(top)
            all_top_scores.append(row[top])
        return all_top_indices, all_top_scores

    def predict(self, user_idx: int, top_k: int = 10):
        indices, scores =   self.predict_batch(np.array([user_idx]), top_k)
        return indices[0], scores[0]


def main():
    cfg =   MyConfiguration.get_instance(ProjectPhase.COLLABORATIVE)
    cfg.set_path_log(cfg.path_log_collaborative_1_main)
    path_log    =   cfg.path_log

    user_to_idx, item_to_idx    =   load_mappings(cfg)

    n_users =   len(user_to_idx)
    n_items =   len(item_to_idx)
    message =   f"A carregar dados de treino com {n_users} utilizadores e {n_items} itens..."
    log_and_print(path_log, message, "normal")

    train_df    =   pd.read_csv(cfg.path_06_collaborative_train_csv_file)
    val_df      =   read_split(get_validation_path(cfg))

    #   Matrizes binárias (a binarização é feita de novo no treino, por segurança)
    train_matrix        =   build_interaction_matrix(train_df, n_users, n_items, binary=True)
    validation_matrix   =   build_interaction_matrix(val_df, n_users, n_items, binary=True) if len(val_df) > 0 else None

    del train_df, val_df
    gc.collect()

    model           =   CDAEModel(cfg)
    model.n_users   =   n_users
    model.n_items   =   n_items

    log_and_print(path_log, "A iniciar treino do modelo...", "normal")
    model.train(sparse.csr_matrix(train_matrix), validation_matrix=validation_matrix)
    model.save_model()
    log_and_print(path_log, "Treino do modelo concluído e guardado.", "success")

if __name__ == "__main__":
    main()
