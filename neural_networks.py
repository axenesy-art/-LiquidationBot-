# neural_networks.py
import tensorflow as tf
import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional
from sklearn.preprocessing import StandardScaler
import joblib
import os
from typing import Dict, List, Tuple, Optional  # 🎯 BU SATIRI EKLE/ELLE

logger = logging.getLogger(__name__)

class NeuralNetworkModels:
    """
    Advanced Neural Network Models for Crypto Trading
    Multiple architectures for ensemble learning
    """
    
    def __init__(self, model_dir: str = "ml_models/neural_nets"):
        self.model_dir = model_dir
        self.models = {}
        self.scalers = {}
        self.history = {}
        self.is_trained = False
        
        # Model configurations
        self.config = {
            'mlp': {
                'layers': [128, 64, 32, 1],
                'activation': 'relu',
                'output_activation': 'sigmoid',
                'loss': 'binary_crossentropy',
                'optimizer': 'adam',
                'metrics': ['accuracy']
            },
            'cnn': {
                'filters': [64, 32, 16],
                'kernel_size': 3,
                'dense_layers': [64, 32],
                'loss': 'binary_crossentropy',
                'optimizer': 'adam'
            },
            'rnn': {
                'units': [50, 25],
                'dense_layers': [32, 16],
                'loss': 'binary_crossentropy', 
                'optimizer': 'adam',
                'metrics': ['accuracy']
            },
            'transformer': {
                'head_size': 256,
                'num_heads': 4,
                'ff_dim': 4,
                'num_transformer_blocks': 2,
                'mlp_units': [128, 64],
                'dropout': 0.1
            },
            'ensemble': {
                'models': ['mlp', 'cnn', 'rnn'],
                'voting': 'soft'
            }
        }
        
        self._ensure_directories()
        self._initialize_models()
    
    def _ensure_directories(self):
        """Model dizinlerini oluştur"""
        os.makedirs(f"{self.model_dir}/mlp", exist_ok=True)
        os.makedirs(f"{self.model_dir}/cnn", exist_ok=True)
        os.makedirs(f"{self.model_dir}/rnn", exist_ok=True)
        os.makedirs(f"{self.model_dir}/transformer", exist_ok=True)
        os.makedirs(f"{self.model_dir}/ensemble", exist_ok=True)
        os.makedirs(f"{self.model_dir}/scalers", exist_ok=True)
    
    def _initialize_models(self):
        """Tüm neural network modellerini initialize et"""
        logger.info("🧠 Neural Network Models initializing...")
        
        try:
            # MLP Model
            self.models['mlp'] = self._create_mlp_model()
            
            # CNN Model  
            self.models['cnn'] = self._create_cnn_model()
            
            # RNN Model
            self.models['rnn'] = self._create_rnn_model()
            
            # Transformer Model
            self.models['transformer'] = self._create_transformer_model()
            
            # Ensemble scaler
            self.scalers['ensemble'] = StandardScaler()
            
            logger.info("✅ All neural network models initialized")
            
        except Exception as e:
            logger.error(f"❌ Neural network initialization error: {e}")
    
    def _create_mlp_model(self) -> tf.keras.Model:
        """Multi-Layer Perceptron modeli oluştur"""
        model = tf.keras.Sequential([
            tf.keras.layers.Dense(128, activation='relu', input_shape=(50,)),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(64, activation='relu'),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(32, activation='relu'),
            tf.keras.layers.Dropout(0.1),
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        return model
    
    def _create_cnn_model(self) -> tf.keras.Model:
        """1D CNN modeli oluştur (time series için)"""
        model = tf.keras.Sequential([
            tf.keras.layers.Reshape((50, 1), input_shape=(50,)),
            tf.keras.layers.Conv1D(64, kernel_size=3, activation='relu'),
            tf.keras.layers.MaxPooling1D(pool_size=2),
            tf.keras.layers.Conv1D(32, kernel_size=3, activation='relu'),
            tf.keras.layers.MaxPooling1D(pool_size=2),
            tf.keras.layers.Conv1D(16, kernel_size=3, activation='relu'),
            tf.keras.layers.GlobalAveragePooling1D(),
            tf.keras.layers.Dense(64, activation='relu'),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(32, activation='relu'),
            tf.keras.layers.Dropout(0.1),
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def _create_rnn_model(self) -> tf.keras.Model:
        """RNN/LSTM modeli oluştur"""
        model = tf.keras.Sequential([
            tf.keras.layers.Reshape((10, 5), input_shape=(50,)),  # 10 time steps, 5 features each
            tf.keras.layers.LSTM(50, return_sequences=True),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.LSTM(25, return_sequences=False),
            tf.keras.layers.Dropout(0.1),
            tf.keras.layers.Dense(32, activation='relu'),
            tf.keras.layers.Dense(16, activation='relu'),
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def _create_transformer_model(self) -> tf.keras.Model:
        """Transformer modeli oluştur"""
        # Input layer
        inputs = tf.keras.layers.Input(shape=(50,))
        
        # Reshape for transformer (sequence_length, features)
        x = tf.keras.layers.Reshape((10, 5))(inputs)
        
        # Transformer blocks
        for _ in range(2):
            # Multi-head attention
            attention_output = tf.keras.layers.MultiHeadAttention(
                num_heads=4, key_dim=64
            )(x, x)
            
            # Skip connection
            x = tf.keras.layers.Add()([x, attention_output])
            x = tf.keras.layers.LayerNormalization()(x)
            
            # Feed forward
            ffn_output = tf.keras.layers.Dense(128, activation='relu')(x)
            ffn_output = tf.keras.layers.Dense(5)(ffn_output)
            
            # Skip connection
            x = tf.keras.layers.Add()([x, ffn_output])
            x = tf.keras.layers.LayerNormalization()(x)
        
        # Global average pooling and output
        x = tf.keras.layers.GlobalAveragePooling1D()(x)
        x = tf.keras.layers.Dense(64, activation='relu')(x)
        x = tf.keras.layers.Dropout(0.1)(x)
        x = tf.keras.layers.Dense(32, activation='relu')(x)
        outputs = tf.keras.layers.Dense(1, activation='sigmoid')(x)
        
        model = tf.keras.Model(inputs=inputs, outputs=outputs)
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_models(self, X_train: np.ndarray, y_train: np.ndarray, 
                    X_val: np.ndarray = None, y_val: np.ndarray = None,
                    epochs: int = 100, batch_size: int = 32):
        """Tüm neural network modellerini eğit"""
        try:
            logger.info("🧠 Training neural network models...")
            
            # Data preprocessing
            X_train_scaled = self.scalers['ensemble'].fit_transform(X_train)
            X_val_scaled = self.scalers['ensemble'].transform(X_val) if X_val is not None else None
            
            # Early stopping callback
            early_stopping = tf.keras.callbacks.EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=10,
                restore_best_weights=True
            )
            
            # Train each model
            for model_name, model in self.models.items():
                logger.info(f"🏋️ Training {model_name.upper()}...")
                
                callbacks = [early_stopping]
                
                # Model-specific training
                history = model.fit(
                    X_train_scaled, y_train,
                    validation_data=(X_val_scaled, y_val) if X_val is not None else None,
                    epochs=epochs,
                    batch_size=batch_size,
                    callbacks=callbacks,
                    verbose=0
                )
                
                self.history[model_name] = history.history
                logger.info(f"✅ {model_name.upper()} trained - Final accuracy: {history.history['accuracy'][-1]:.4f}")
            
            self.is_trained = True
            self.save_models()
            logger.info("🎉 All neural network models trained successfully!")
            
        except Exception as e:
            logger.error(f"❌ Neural network training error: {e}")
    
    def predict_ensemble(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Ensemble prediction with all models"""
        try:
            if not self.is_trained:
                raise ValueError("Models are not trained yet")
            
            X_scaled = self.scalers['ensemble'].transform(X)
            
            predictions = {}
            confidences = {}
            
            # Get predictions from all models
            for model_name, model in self.models.items():
                pred = model.predict(X_scaled, verbose=0)
                predictions[model_name] = pred
                confidences[model_name] = np.maximum(pred, 1 - pred)  # Confidence calculation
            
            # Ensemble voting (weighted average)
            ensemble_pred = np.mean(list(predictions.values()), axis=0)
            ensemble_confidence = np.mean(list(confidences.values()), axis=0)
            
            return ensemble_pred, ensemble_confidence
            
        except Exception as e:
            logger.error(f"❌ Ensemble prediction error: {e}")
            return np.zeros((X.shape[0], 1)), np.zeros((X.shape[0], 1))
    
    def predict_single_model(self, model_name: str, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Tek bir model ile prediction yap"""
        try:
            if model_name not in self.models:
                raise ValueError(f"Model {model_name} not found")
            
            if not self.is_trained:
                raise ValueError("Models are not trained yet")
            
            X_scaled = self.scalers['ensemble'].transform(X)
            model = self.models[model_name]
            
            prediction = model.predict(X_scaled, verbose=0)
            confidence = np.maximum(prediction, 1 - prediction)
            
            return prediction, confidence
            
        except Exception as e:
            logger.error(f"❌ Single model prediction error: {e}")
            return np.zeros((X.shape[0], 1)), np.zeros((X.shape[0], 1))
    
    def get_model_performance(self) -> Dict:
        """Model performans metriklerini getir"""
        try:
            performance = {}
            
            for model_name, history in self.history.items():
                performance[model_name] = {
                    'final_accuracy': history['accuracy'][-1] if 'accuracy' in history else 0,
                    'final_loss': history['loss'][-1],
                    'training_epochs': len(history['loss']),
                    'has_validation': 'val_accuracy' in history
                }
                
                if 'val_accuracy' in history:
                    performance[model_name]['val_accuracy'] = history['val_accuracy'][-1]
                    performance[model_name]['val_loss'] = history['val_loss'][-1]
            
            return performance
            
        except Exception as e:
            logger.error(f"❌ Performance metrics error: {e}")
            return {}
    
    def save_models(self):
        """Tüm modelleri kaydet"""
        try:
            for model_name, model in self.models.items():
                model_path = f"{self.model_dir}/{model_name}/model.h5"
                model.save(model_path)
                logger.info(f"💾 {model_name.upper()} model saved: {model_path}")
            
            # Scaler'ı kaydet
            scaler_path = f"{self.model_dir}/scalers/ensemble_scaler.pkl"
            joblib.dump(self.scalers['ensemble'], scaler_path)
            logger.info(f"💾 Scaler saved: {scaler_path}")
            
            # Training history kaydet
            history_path = f"{self.model_dir}/training_history.json"
            import json
            with open(history_path, 'w') as f:
                json.dump(self.history, f, indent=2)
            
            logger.info("🎉 All neural network models saved successfully!")
            
        except Exception as e:
            logger.error(f"❌ Model save error: {e}")
    
    def load_models(self):
        """Kayıtlı modelleri yükle"""
        try:
            loaded_count = 0
            
            for model_name in self.models.keys():
                model_path = f"{self.model_dir}/{model_name}/model.h5"
                if os.path.exists(model_path):
                    self.models[model_name] = tf.keras.models.load_model(model_path)
                    loaded_count += 1
                    logger.info(f"📂 {model_name.upper()} model loaded: {model_path}")
            
            # Scaler yükle
            scaler_path = f"{self.model_dir}/scalers/ensemble_scaler.pkl"
            if os.path.exists(scaler_path):
                self.scalers['ensemble'] = joblib.load(scaler_path)
                loaded_count += 1
                logger.info(f"📂 Scaler loaded: {scaler_path}")
            
            # History yükle
            history_path = f"{self.model_dir}/training_history.json"
            if os.path.exists(history_path):
                import json
                with open(history_path, 'r') as f:
                    self.history = json.load(f)
                logger.info(f"📂 Training history loaded: {history_path}")
            
            if loaded_count >= 2:  # At least one model + scaler
                self.is_trained = True
                logger.info("🎉 Neural network models loaded - System ready!")
            else:
                logger.warning("⚠️ Some models could not be loaded")
                
        except Exception as e:
            logger.error(f"❌ Model load error: {e}")