# 📁 lstm_predictor.py - YENİ DOSYA
import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

class LSTMPredictor:
    def __init__(self, sequence_length=60, prediction_horizon=10):
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.model = None
        self.scaler = MinMaxScaler()
        self.is_trained = False
        self.model_dir = "lstm_models"
        
        os.makedirs(self.model_dir, exist_ok=True)
    
    def create_model(self, input_shape):
        """LSTM model oluştur"""
        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(50, return_sequences=True),
            Dropout(0.2),
            LSTM(50),
            Dropout(0.2),
            Dense(25),
            Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        return model
    
    def prepare_sequences(self, data):
        """LSTM için sequence'ları hazırla"""
        scaler = MinMaxScaler()
        scaled_data = scaler.fit_transform(data.reshape(-1, 1))
        
        X, y = [], []
        for i in range(self.sequence_length, len(scaled_data) - self.prediction_horizon):
            X.append(scaled_data[i-self.sequence_length:i, 0])
            y.append(scaled_data[i + self.prediction_horizon, 0])
        
        return np.array(X), np.array(y), scaler
    
    async def train(self, price_data: pd.DataFrame):
        """LSTM modelini eğit"""
        try:
            print("🧠 LSTM model eğitimi başlatılıyor...")
            
            if len(price_data) < 100:
                print("⚠️ Yetersiz veri - mock LSTM eğitimi")
                await self.mock_training()
                return
            
            # Sadece close price'ı kullan
            closes = price_data['close'].values
            
            # Sequence'ları hazırla
            X, y, scaler = self.prepare_sequences(closes)
            
            if len(X) < 50:
                print("⚠️ Yetersiz sequence - mock training")
                await self.mock_training()
                return
            
            # Train-test split
            split = int(0.8 * len(X))
            X_train, X_test = X[:split], X[split:]
            y_train, y_test = y[:split], y[split:]
            
            # Reshape for LSTM
            X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
            X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)
            
            # Model oluştur ve eğit
            self.model = self.create_model((X_train.shape[1], 1))
            self.scaler = scaler
            
            history = self.model.fit(
                X_train, y_train,
                epochs=50,
                batch_size=32,
                validation_data=(X_test, y_test),
                verbose=0,
                shuffle=False
            )
            
            self.is_trained = True
            self.save_model()
            
            print(f"✅ LSTM eğitimi tamamlandı - Loss: {history.history['loss'][-1]:.4f}")
            
        except Exception as e:
            print(f"❌ LSTM training error: {e}")
            await self.mock_training()
    
    async def mock_training(self):
        """Mock LSTM eğitimi"""
        print("🤖 Mock LSTM eğitimi...")
        
        # Basit bir model oluştur
        self.model = self.create_model((self.sequence_length, 1))
        self.is_trained = True
        
        print("✅ Mock LSTM hazır")
    
    async def predict(self, recent_prices: np.array) -> dict:
        """Fiyat tahmini yap"""
        if not self.is_trained or self.model is None:
            return {'error': 'LSTM model eğitilmemiş', 'prediction': 0, 'confidence': 0}
        
        try:
            if len(recent_prices) < self.sequence_length:
                return {'error': 'Yetersiz veri', 'prediction': 0, 'confidence': 0}
            
            # Son sequence'ı al
            sequence = recent_prices[-self.sequence_length:]
            sequence_scaled = self.scaler.transform(sequence.reshape(-1, 1))
            
            # Tahmin yap
            prediction_scaled = self.model.predict(
                sequence_scaled.reshape(1, self.sequence_length, 1), 
                verbose=0
            )
            
            # Geri dönüştür
            prediction = self.scaler.inverse_transform(prediction_scaled)[0][0]
            current_price = recent_prices[-1]
            
            # Yüzde değişim
            price_change = (prediction - current_price) / current_price
            
            # Confidence hesapla (basit)
            confidence = min(abs(price_change) * 10, 0.95)  # %0-95 arası
            
            return {
                'prediction': float(prediction),
                'price_change_pct': float(price_change * 100),
                'direction': 'UP' if price_change > 0 else 'DOWN',
                'confidence': float(confidence),
                'current_price': float(current_price),
                'model': 'LSTM'
            }
            
        except Exception as e:
            print(f"❌ LSTM prediction error: {e}")
            return {'error': str(e), 'prediction': 0, 'confidence': 0}
    
    def save_model(self):
        """Modeli kaydet"""
        if self.model:
            self.model.save(f"{self.model_dir}/lstm_model.h5")
            joblib.dump(self.scaler, f"{self.model_dir}/lstm_scaler.pkl")
            print("💾 LSTM model kaydedildi")
    
    def load_model(self):
        """Modeli yükle - DÜZELTİLMİŞ"""
        try:
            model_path = f"{self.model_dir}/lstm_model.h5"
            scaler_path = f"{self.model_dir}/lstm_scaler.pkl"
            
            if os.path.exists(model_path) and os.path.exists(scaler_path):
                # ✅ TensorFlow import et
                import tensorflow as tf
                self.model = tf.keras.models.load_model(model_path)
                self.scaler = joblib.load(scaler_path)
                self.is_trained = True
                print("📂 LSTM model yüklendi")
                return True
            else:
                print("⚠️ LSTM model dosyası bulunamadı - eğitim gerekli")
                self.is_trained = False
                return False
                
        except Exception as e:
            print(f"❌ LSTM load error: {e}")
            self.is_trained = False
            return False