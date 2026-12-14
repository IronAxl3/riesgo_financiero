"""
nn.py
Modelo 4 — Redes Neuronales Artificiales (Keras/TensorFlow):
1. `MLP_Tabular`: Red feedforward regularizada (`Dense + BatchNormalization + Dropout`)
   sobre las features tabulares ingenierizadas.
2. `LSTM_Secuencial`: Red recurrente sobre el tensor 3D `X_seq_raw.npy` `(N, 6, F_seq)`
   con fusión de contexto estático (tipología vigente y, en Régimen B, historial rezagado).

Garantías anti-leakage y desbalanceo:
- Pesos por muestra (`sample_weight`) inversamente proporcionales a la frecuencia de clase.
- `EarlyStopping` y `ReduceLROnPlateau` monitorean EXCLUSIVAMENTE la validación interna
  temporal (últimos 2 semestres del fold de entrenamiento). JAMÁS se pasa `X_test`.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from src.config import MODELS_DIR
from src.features.build_panel import COLS_ONEHOT_TIPO, FEATURES_HISTORIAL_RATING
from src.models.base import (
    OOF_DIR,
    ResultadoModelo,
    calcular_sample_weights_balanceados,
    construir_df_oof,
    guardar_oof,
)
from src.validation.temporal_splits import (
    TemporalFold,
    fit_transform_fold,
    fit_transform_fold_3d,
    separar_validacion_interna_temporal,
)

logger = logging.getLogger(__name__)


def _ajustar_pca_fold(
    X_tr: np.ndarray,
    X_va: np.ndarray | None = None,
    X_te: np.ndarray | None = None,
    varianza: float = 0.95,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, PCA | None]:
    """Ajusta `PCA(n_components=0.95)` exclusivamente sobre `X_tr` del fold y transforma val/test."""
    if X_tr.shape[1] <= 1 or X_tr.shape[0] <= 1:
        return X_tr, X_va, X_te, None

    pca = PCA(n_components=varianza, svd_solver="full", random_state=random_state)
    X_tr_p = pca.fit_transform(X_tr).astype(np.float32)
    X_va_p = pca.transform(X_va).astype(np.float32) if X_va is not None else None
    X_te_p = pca.transform(X_te).astype(np.float32) if X_te is not None else None
    return X_tr_p, X_va_p, X_te_p, pca


def construir_mlp_tabular(
    n_features: int,
    n_clases: int,
    lr: float = 1.5e-3,
    total_steps: int = 2000,
    l2_reg: float = 1e-2,
    weight_decay: float = 1e-2,
):
    """MLP tabular compacto con LayerNormalization, L2, Dropout y AdamW + CosineDecay."""
    from tensorflow import keras

    reg = keras.regularizers.l2(l2_reg)
    entradas = keras.Input(shape=(n_features,), name="features_tabulares")
    x = keras.layers.Dense(64, kernel_regularizer=reg, name="mlp_dense_1")(entradas)
    x = keras.layers.LayerNormalization(name="mlp_ln_1")(x)
    x = keras.layers.Activation("relu", name="mlp_act_1")(x)
    x = keras.layers.Dropout(0.35, name="mlp_drop_1")(x)

    x = keras.layers.Dense(32, activation="relu", kernel_regularizer=reg, name="mlp_dense_2")(x)
    x = keras.layers.Dropout(0.25, name="mlp_drop_2")(x)

    salida = keras.layers.Dense(n_clases, activation="softmax", kernel_regularizer=reg, name="clase")(x)
    modelo = keras.Model(inputs=entradas, outputs=salida, name="NN_MLP_Tabular")
    lr_schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=lr,
        decay_steps=max(1, int(total_steps)),
        alpha=0.05,
    )
    modelo.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=weight_decay),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return modelo


def construir_lstm_hibrida(
    n_timesteps: int,
    n_seq_features: int,
    n_static_features: int,
    n_clases: int,
    lr: float = 1e-3,
):
    """LSTM secuencial sobre 6 meses `(6, F_seq)` fusionada con contexto estático/tipología."""
    from tensorflow import keras

    in_seq = keras.Input(shape=(n_timesteps, n_seq_features), name="secuencia_6m")
    x_seq = keras.layers.LSTM(32, dropout=0.20, name="lstm_1")(in_seq)
    x_seq = keras.layers.BatchNormalization(name="lstm_bn")(x_seq)

    in_static = keras.Input(shape=(n_static_features,), name="contexto_estatico")
    x_st = keras.layers.Dense(16, activation="relu", name="static_dense")(in_static)

    fusion = keras.layers.Concatenate(name="fusion")([x_seq, x_st])
    x = keras.layers.Dense(32, activation="relu", name="head_dense")(fusion)
    x = keras.layers.Dropout(0.25, name="head_drop")(x)
    salida = keras.layers.Dense(n_clases, activation="softmax", name="clase")(x)

    modelo = keras.Model(inputs=[in_seq, in_static], outputs=salida, name="NN_LSTM_Secuencial")
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return modelo


def _callbacks_internos(patience_es: int = 12, patience_lr: int = 5) -> list[Any]:
    from tensorflow import keras

    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=patience_es,
            restore_best_weights=True,
            verbose=0,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=patience_lr,
            min_lr=1e-5,
            verbose=0,
        ),
    ]


def _normalizar_probs_keras(probs: np.ndarray, n_clases: int) -> np.ndarray:
    arr = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    sumas = arr.sum(axis=1, keepdims=True)
    ceros = sumas[:, 0] <= 0.0
    if np.any(ceros):
        arr[ceros, :] = 1.0 / float(n_clases)
        sumas = arr.sum(axis=1, keepdims=True)
    return arr / sumas


def entrenar_modelos_nn(
    df_panel: pd.DataFrame,
    feature_cols: list[str],
    X_seq_all: np.ndarray,
    folds: list[TemporalFold],
    n_clases: int,
    esquema: str,
    regimen: str,
    epochs: int = 80,
    batch_size: int = 32,
    n_val_semestres: int = 2,
    random_state: int = 42,
    guardar_artefactos: bool = True,
    models_dir: Path = MODELS_DIR,
    oof_dir: Path = OOF_DIR,
) -> dict[str, ResultadoModelo]:
    """
    Entrena y evalúa OOF `MLP_Tabular` y `LSTM_Secuencial` usando validación interna
    temporal (últimos 2 semestres del train fold) para EarlyStopping y ReduceLROnPlateau.
    """
    import tensorflow as tf

    X_tab_all = df_panel[feature_cols].to_numpy(dtype=np.float64)
    y_all = df_panel["target_model"].to_numpy(dtype=int)
    y_prev_all = df_panel["y_prev_model"].to_numpy(dtype=float) if "y_prev_model" in df_panel.columns else None

    static_cols = [c for c in COLS_ONEHOT_TIPO if c in df_panel.columns]
    if regimen == "completo":
        static_cols += [c for c in FEATURES_HISTORIAL_RATING if c in df_panel.columns]
    X_static_all = df_panel[static_cols].to_numpy(dtype=np.float64)

    n_timesteps = int(X_seq_all.shape[1])
    n_seq_feat = int(X_seq_all.shape[2])

    oofs_mlp: list[pd.DataFrame] = []
    oofs_lstm: list[pd.DataFrame] = []
    meta_mlp: list[dict[str, Any]] = []
    meta_lstm: list[dict[str, Any]] = []

    for fold in folds:
        tr_idx = np.concatenate([fold.train_idx, fold.val_idx]) if len(fold.val_idx) > 0 else fold.train_idx
        te_idx = fold.test_idx

        periodos_tr = df_panel.iloc[tr_idx]["periodo_target"].to_numpy()
        in_tr_pos, in_va_pos, _, _ = separar_validacion_interna_temporal(periodos_tr, n_val_semestres=n_val_semestres)
        in_tr_idx = tr_idx[in_tr_pos]
        in_va_idx = tr_idx[in_va_pos]

        y_in_tr, y_in_va, y_te = y_all[in_tr_idx], y_all[in_va_idx], y_all[te_idx]
        sw_in_tr = calcular_sample_weights_balanceados(y_in_tr)
        sw_in_va = calcular_sample_weights_balanceados(y_in_va)

        # ── 1. MLP Tabular (PCA + LayerNorm + CosineDecay, validación y refit 100% dentro del train fold)
        prep_in = fit_transform_fold(X_tab_all[in_tr_idx], X_tab_all[in_va_idx])
        X_in_tr_p, X_in_va_p, _, _ = _ajustar_pca_fold(
            prep_in["X_train"], prep_in["X_val"], random_state=random_state
        )
        steps_in = max(1, (len(in_tr_idx) // batch_size + 1) * max(epochs, 1))
        tf.keras.utils.set_random_seed(random_state + fold.fold_id)
        mlp_val = construir_mlp_tabular(X_in_tr_p.shape[1], n_clases, total_steps=steps_in)
        cb_es_mlp = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                mode="min",
                patience=15,
                restore_best_weights=True,
                verbose=0,
            )
        ]
        hist_mlp = mlp_val.fit(
            X_in_tr_p,
            y_in_tr,
            sample_weight=sw_in_tr,
            validation_data=(X_in_va_p, y_in_va, sw_in_va),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=cb_es_mlp,
            verbose=0,
        )
        best_ep = max(min(10, epochs), min(epochs, int(np.argmin(hist_mlp.history["val_loss"])) + 1))

        # Reentrenar MLP en todo el pasado del fold (< test_periodo) usando `best_ep` de Fase A
        prep_fold = fit_transform_fold(X_tab_all[tr_idx], X_test=X_tab_all[te_idx])
        X_tr_p, _, X_te_p, _ = _ajustar_pca_fold(
            prep_fold["X_train"], X_te=prep_fold["X_test"], random_state=random_state
        )
        sw_tr_full = calcular_sample_weights_balanceados(y_all[tr_idx])
        steps_f = max(1, (len(tr_idx) // batch_size + 1) * best_ep)
        tf.keras.utils.set_random_seed(random_state + fold.fold_id)
        mlp_fold = construir_mlp_tabular(X_tr_p.shape[1], n_clases, total_steps=steps_f)
        mlp_fold.fit(
            X_tr_p,
            y_all[tr_idx],
            sample_weight=sw_tr_full,
            epochs=best_ep,
            batch_size=batch_size,
            verbose=0,
        )
        probs_mlp = _normalizar_probs_keras(mlp_fold(X_te_p, training=False).numpy(), n_clases)
        meta_mlp.append({"fold": fold.fold_id, "best_ep": best_ep, "n_pca": int(X_tr_p.shape[1])})

        # ── 2. LSTM Secuencial + Contexto Estático
        prep_seq = fit_transform_fold_3d(X_seq_all[in_tr_idx], X_seq_all[in_va_idx], X_seq_all[te_idx])
        prep_st = fit_transform_fold(X_static_all[in_tr_idx], X_static_all[in_va_idx], X_static_all[te_idx])

        tf.keras.utils.set_random_seed(random_state + 100 + fold.fold_id)
        lstm = construir_lstm_hibrida(n_timesteps, n_seq_feat, len(static_cols), n_clases)
        hist_lstm = lstm.fit(
            [prep_seq["X_train"], prep_st["X_train"]],
            y_in_tr,
            sample_weight=sw_in_tr,
            validation_data=([prep_seq["X_val"], prep_st["X_val"]], y_in_va, sw_in_va),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=_callbacks_internos(),
            verbose=0,
        )
        probs_lstm = _normalizar_probs_keras(
            lstm([prep_seq["X_test"], prep_st["X_test"]], training=False).numpy(),
            n_clases,
        )
        meta_lstm.append({"fold": fold.fold_id, "epocas": len(hist_lstm.history["loss"])})

        y_prev_te = y_prev_all[te_idx] if y_prev_all is not None else None
        df_meta_te = df_panel.iloc[te_idx]
        oofs_mlp.append(construir_df_oof(fold.fold_id, df_meta_te, y_te, probs_mlp, n_clases, y_prev_te))
        oofs_lstm.append(construir_df_oof(fold.fold_id, df_meta_te, y_te, probs_lstm, n_clases, y_prev_te))
        tf.keras.backend.clear_session()

    df_oof_mlp = pd.concat(oofs_mlp, ignore_index=True)
    df_oof_lstm = pd.concat(oofs_lstm, ignore_index=True)

    # Entrenamiento final para producción (validación interna temporal en últimos 2 semestres)
    art_mlp: Path | None = None
    art_lstm: Path | None = None
    if guardar_artefactos:
        guardar_oof(df_oof_mlp, "MLP_Tabular", esquema, regimen, oof_dir=oof_dir)
        guardar_oof(df_oof_lstm, "LSTM_Secuencial", esquema, regimen, oof_dir=oof_dir)

        if esquema == "expanding":
            models_dir.mkdir(parents=True, exist_ok=True)
            in_tr_f, in_va_f, _, _ = separar_validacion_interna_temporal(
                df_panel["periodo_target"].to_numpy(), n_val_semestres=n_val_semestres
            )
            sw_tr_f = calcular_sample_weights_balanceados(y_all[in_tr_f])
            sw_va_f = calcular_sample_weights_balanceados(y_all[in_va_f])

            prep_tab_in = fit_transform_fold(X_tab_all[in_tr_f], X_tab_all[in_va_f])
            X_tr_fin_p, X_va_fin_p, _, _ = _ajustar_pca_fold(
                prep_tab_in["X_train"], prep_tab_in["X_val"], random_state=random_state
            )
            steps_in_f = max(1, (len(in_tr_f) // batch_size + 1) * max(epochs, 1))
            tf.keras.utils.set_random_seed(random_state)
            mlp_val_f = construir_mlp_tabular(X_tr_fin_p.shape[1], n_clases, total_steps=steps_in_f)
            hist_f = mlp_val_f.fit(
                X_tr_fin_p,
                y_all[in_tr_f],
                sample_weight=sw_tr_f,
                validation_data=(X_va_fin_p, y_all[in_va_f], sw_va_f),
                epochs=epochs,
                batch_size=batch_size,
                callbacks=[
                    tf.keras.callbacks.EarlyStopping(
                        monitor="val_loss", mode="min", patience=15, restore_best_weights=True, verbose=0
                    )
                ],
                verbose=0,
            )
            best_ep_final = max(min(10, epochs), min(epochs, int(np.argmin(hist_f.history["val_loss"])) + 1))

            prep_tab_full = fit_transform_fold(X_tab_all)
            X_full_p, _, _, pca_final = _ajustar_pca_fold(prep_tab_full["X_train"], random_state=random_state)
            sw_full = calcular_sample_weights_balanceados(y_all)
            steps_full = max(1, (len(y_all) // batch_size + 1) * best_ep_final)
            tf.keras.utils.set_random_seed(random_state)
            mlp_final = construir_mlp_tabular(X_full_p.shape[1], n_clases, total_steps=steps_full)
            mlp_final.fit(
                X_full_p,
                y_all,
                sample_weight=sw_full,
                epochs=best_ep_final,
                batch_size=batch_size,
                verbose=0,
            )
            art_mlp = models_dir / f"modelo_nn_mlp_{regimen}.keras"
            mlp_final.save(art_mlp)
            joblib.dump(
                {
                    "imputer": prep_tab_full["imputer"],
                    "scaler": prep_tab_full["scaler"],
                    "pca": pca_final,
                    "feature_cols": feature_cols,
                    "n_clases": n_clases,
                },
                models_dir / f"prep_nn_mlp_{regimen}.joblib",
            )

            prep_seq_f = fit_transform_fold_3d(X_seq_all[in_tr_f], X_seq_all[in_va_f])
            prep_st_f = fit_transform_fold(X_static_all[in_tr_f], X_static_all[in_va_f])
            tf.keras.utils.set_random_seed(random_state + 100)
            lstm_final = construir_lstm_hibrida(n_timesteps, n_seq_feat, len(static_cols), n_clases)
            lstm_final.fit(
                [prep_seq_f["X_train"], prep_st_f["X_train"]], y_all[in_tr_f],
                sample_weight=sw_tr_f,
                validation_data=([prep_seq_f["X_val"], prep_st_f["X_val"]], y_all[in_va_f], sw_va_f),
                epochs=epochs, batch_size=batch_size, callbacks=_callbacks_internos(), verbose=0,
            )
            art_lstm = models_dir / f"modelo_nn_lstm_{regimen}.keras"
            lstm_final.save(art_lstm)
            joblib.dump(
                {
                    "seq_imputer": prep_seq_f["imputer"],
                    "seq_scaler": prep_seq_f["scaler"],
                    "static_imputer": prep_st_f["imputer"],
                    "static_scaler": prep_st_f["scaler"],
                    "static_cols": static_cols,
                    "n_clases": n_clases,
                },
                models_dir / f"prep_nn_lstm_{regimen}.joblib",
            )
            tf.keras.backend.clear_session()

    imp_vacia = pd.DataFrame(columns=["modelo", "esquema", "regimen", "metodo", "feature", "importancia"])
    return {
        "MLP_Tabular": ResultadoModelo(
            nombre_modelo="MLP_Tabular",
            familia="Red Neuronal",
            esquema=esquema,
            regimen=regimen,
            df_oof=df_oof_mlp,
            feature_importance=imp_vacia,
            artefacto_path=art_mlp,
            mejores_hiperparametros=meta_mlp,
        ),
        "LSTM_Secuencial": ResultadoModelo(
            nombre_modelo="LSTM_Secuencial",
            familia="Red Neuronal",
            esquema=esquema,
            regimen=regimen,
            df_oof=df_oof_lstm,
            feature_importance=imp_vacia,
            artefacto_path=art_lstm,
            mejores_hiperparametros=meta_lstm,
        ),
    }
