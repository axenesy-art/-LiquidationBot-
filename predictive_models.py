# predictive_models.py
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import logging
from datetime import datetime, timedelta
import threading
from collections import deque

class PredictiveModels:
    def __init__(self):
        self.logger = logging.getLogger('predictive_models')
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = []
        self.is_trained = False
        self.prediction_cache = {}
        self.cache_duration = timedelta(minutes=5)
        
        # Model parametreleri
        self.model_params = {
            'n_estimators': 100,
            'max_depth': 10,
            'random_state': 42
        }
        
        # Özellikler için history
        self.feature_history = {}
        self.max_history_size = 100
        
        self.logger.info("🤖 Predictive Models initialized")

    def extract_features(self, symbol, current_price, order_book, volume_data, liquidation_data):
        """ML modeli için özellikler çıkar"""
        try:
            features = {}
            
            # 1. Fiyat ve Volatilite Özellikleri
            features['price'] = current_price
            features['volatility_5m'] = self._calculate_volatility(symbol, current_price)
            features['price_change_1h'] = self._get_price_change(symbol, current_price, '1h')
            
            # 2. Order Book Özellikleri
            ob_features = self._extract_order_book_features(order_book)
            features.update(ob_features)
            
            # 3. Volume Özellikleri
            volume_features = self._extract_volume_features(volume_data)
            features.update(volume_features)
            
            # 4. Liquidation Özellikleri
            liq_features = self._extract_liquidation_features(liquidation_data)
            features.update(liq_features)
            
            # 5. Teknik Göstergeler
            tech_features = self._calculate_technical_indicators(symbol, current_price)
            features.update(tech_features)
            
            return features
            
        except Exception as e:
            self.logger.error(f"Feature extraction error for {symbol}: {e}")
            return {}

    def _calculate_volatility(self, symbol, current_price):
        """Volatilite hesapla"""
        try:
            if symbol not in self.feature_history:
                self.feature_history[symbol] = deque(maxlen=self.max_history_size)
            
            self.feature_history[symbol].append(current_price)
            
            if len(self.feature_history[symbol]) > 1:
                prices = list(self.feature_history[symbol])
                returns = np.diff(prices) / prices[:-1]
                return np.std(returns) * 100  # Yüzde volatilite
            return 0.0
        except:
            return 0.0
        

    def _get_price_change(self, symbol, current_price, timeframe):
        """Price change hesapla - BASİT VERSİYON"""
        try:
            if symbol not in self.feature_history:
                return 0.0
                
            prices = list(self.feature_history[symbol])
            if len(prices) < 2:
                return 0.0
                
            # Basit price change hesaplama
            if timeframe == '1h':
                # Son 60 dakikalık değişim (approx)
                lookback = min(60, len(prices))
                if lookback > 1:
                    old_price = prices[-lookback]
                    price_change = ((current_price - old_price) / old_price) * 100
                    return price_change
            
            # Default: son 10 dakika
            lookback = min(10, len(prices))
            if lookback > 1:
                old_price = prices[-lookback] 
                price_change = ((current_price - old_price) / old_price) * 100
                return price_change
                
            return 0.0
            
        except Exception as e:
            self.logger.error(f"Price change calculation error for {symbol}: {e}")
            return 0.0


    def _extract_order_book_features(self, order_book):
        """Order book'dan özellikler çıkar"""
        try:
            bids = np.array([float(bid[1]) for bid in order_book['bids'][:10]])
            asks = np.array([float(ask[1]) for ask in order_book['asks'][:10]])
            
            total_bid_volume = np.sum(bids)
            total_ask_volume = np.sum(asks)
            
            return {
                'bid_ask_ratio': total_bid_volume / (total_ask_volume + 1e-8),
                'order_book_imbalance': (total_bid_volume - total_ask_volume) / (total_bid_volume + total_ask_volume + 1e-8),
                'spread_percentage': (float(order_book['asks'][0][0]) - float(order_book['bids'][0][0])) / float(order_book['bids'][0][0]) * 100
            }
        except:
            return {'bid_ask_ratio': 1.0, 'order_book_imbalance': 0.0, 'spread_percentage': 0.1}

    def _extract_volume_features(self, volume_data):
        """Volume özelliklerini çıkar"""
        try:
            return {
                'volume_24h': volume_data.get('volume_24h', 0),
                'volume_change_24h': volume_data.get('volume_change_24h', 0),
                'buy_sell_ratio': volume_data.get('buy_sell_ratio', 1.0)
            }
        except:
            return {'volume_24h': 0, 'volume_change_24h': 0, 'buy_sell_ratio': 1.0}

    def _extract_liquidation_features(self, liquidation_data):
        """Liquidation özelliklerini çıkar"""
        try:
            return {
                'liquidation_risk_score': liquidation_data.get('risk_score', 0),
                'liquidation_clusters': liquidation_data.get('cluster_count', 0),
                'estimated_liq_volume': liquidation_data.get('estimated_volume', 0)
            }
        except:
            return {'liquidation_risk_score': 0, 'liquidation_clusters': 0, 'estimated_liq_volume': 0}

    def _calculate_technical_indicators(self, symbol, current_price):
        """Temel teknik göstergeler"""
        try:
            if symbol not in self.feature_history:
                return {'rsi': 50, 'price_momentum': 0}
            
            prices = list(self.feature_history[symbol])
            if len(prices) < 14:
                return {'rsi': 50, 'price_momentum': 0}
            
            # Basit RSI hesaplama
            gains = []
            losses = []
            for i in range(1, min(14, len(prices))):
                change = prices[i] - prices[i-1]
                if change > 0:
                    gains.append(change)
                else:
                    losses.append(abs(change))
            
            avg_gain = np.mean(gains) if gains else 0
            avg_loss = np.mean(losses) if losses else 0
            
            if avg_loss == 0:
                rsi = 100
            else:
                rs = avg_gain / avg_loss
                rsi = 100 - (100 / (1 + rs))
            
            # Price momentum
            momentum = ((current_price - prices[0]) / prices[0]) * 100 if prices[0] != 0 else 0
            
            return {'rsi': rsi, 'price_momentum': momentum}
            
        except:
            return {'rsi': 50, 'price_momentum': 0}

    def train_model(self, training_data):
        """ML modelini eğit"""
        try:
            if not training_data or len(training_data) < 50:
                self.logger.warning("Yeterli training data yok")
                return False
            
            # DataFrame oluştur
            df = pd.DataFrame(training_data)
            
            # Hedef değişken: 1 = Liquidation riski yüksek, 0 = Düşük
            if 'target' not in df.columns:
                self.logger.warning("Target column bulunamadı")
                return False
            
            # Özellikleri ve hedefi ayır
            X = df.drop('target', axis=1)
            y = df['target']
            
            # Numeric kolonları seç
            numeric_columns = X.select_dtypes(include=[np.number]).columns.tolist()
            X = X[numeric_columns]
            
            if len(numeric_columns) < 5:
                self.logger.warning("Yeterli numeric feature yok")
                return False
            
            self.feature_columns = numeric_columns
            
            # Ölçeklendirme
            X_scaled = self.scaler.fit_transform(X)
            
            # Modeli eğit
            self.model = RandomForestClassifier(**self.model_params)
            self.model.fit(X_scaled, y)
            
            self.is_trained = True
            self.logger.info(f"✅ Model başarıyla eğitildi. Features: {len(self.feature_columns)}")
            return True
            
        except Exception as e:
            self.logger.error(f"Model training error: {e}")
            return False

    def predict_liquidation_risk(self, symbol, features):
        """Liquidation riskini tahmin et"""
        try:
            if not self.is_trained or self.model is None:
                return 0.5  # Default risk score
                
            # Cache kontrolü
            cache_key = f"{symbol}_{datetime.now().strftime('%H:%M')}"
            if cache_key in self.prediction_cache:
                return self.prediction_cache[cache_key]
            
            # Özellikleri hazırla
            feature_vector = []
            for col in self.feature_columns:
                feature_vector.append(features.get(col, 0))
            
            # Ölçeklendirme ve tahmin
            features_scaled = self.scaler.transform([feature_vector])
            probability = self.model.predict_proba(features_scaled)[0][1]  # Risk class probability
            
            # Cache'e kaydet
            self.prediction_cache[cache_key] = probability
            
            # Cache temizleme
            self._clean_old_cache()
            
            return probability
            
        except Exception as e:
            self.logger.error(f"Prediction error for {symbol}: {e}")
            return 0.5

    def calculate_price_targets(self, symbol, current_price, liquidation_data, risk_probability):
        """Price target hesapla"""
        try:
            # Liquidation seviyelerine göre target'lar
            liquidation_levels = liquidation_data.get('liquidation_levels', {})
            long_liq_levels = liquidation_levels.get('long', [])
            short_liq_levels = liquidation_levels.get('short', [])
            
            # Yakın liquidation seviyelerini bul
            nearby_long_liq = [liq for liq in long_liq_levels if liq > current_price]
            nearby_short_liq = [liq for liq in short_liq_levels if liq < current_price]
            
            # Price target hesaplama
            if risk_probability > 0.7:  # Yüksek risk
                take_profit = current_price * 0.98  # Conservative
                stop_loss = current_price * 1.03
            elif risk_probability < 0.3:  # Düşük risk
                take_profit = current_price * 1.02  # Aggressive
                stop_loss = current_price * 0.98
            else:  # Orta risk
                take_profit = current_price * 1.01
                stop_loss = current_price * 0.99
            
            # Liquidation seviyelerine göre adjust et
            if nearby_short_liq:
                take_profit = min(take_profit, min(nearby_short_liq) * 0.995)
            if nearby_long_liq:
                stop_loss = max(stop_loss, max(nearby_long_liq) * 1.005)
            
            return {
                'take_profit': take_profit,
                'stop_loss': stop_loss,
                'risk_reward_ratio': abs(take_profit - current_price) / abs(stop_loss - current_price) if stop_loss != current_price else 1,
                'confidence': risk_probability
            }
            
        except Exception as e:
            self.logger.error(f"Price target calculation error: {e}")
            return {
                'take_profit': current_price * 1.01,
                'stop_loss': current_price * 0.99,
                'risk_reward_ratio': 1.0,
                'confidence': 0.5
            }
        

    # predictive_models.py - calculate_price_targets'tan SONRA ekleyelim

    def risk_assessment(self, symbol, current_price, liquidation_data, risk_probability, features):
        """4. DETAYLI RİSK DEĞERLENDİRMESİ"""
        try:
            risk_report = {
                'symbol': symbol,
                'overall_risk_score': risk_probability,
                'risk_category': 'LOW',
                'risk_factors': [],
                'recommendation': 'HOLD',
                'position_size_suggestion': 0.0,
                'confidence_score': 0.0
            }
            
            # Risk faktörlerini analiz et
            risk_factors = []
            
            # 1. Liquidation Risk Faktörü
            liq_risk_score = liquidation_data.get('risk_score', 0)
            if liq_risk_score > 7:
                risk_factors.append({'factor': 'LIQUIDATION_CLUSTERS', 'score': 'HIGH', 'weight': 0.3})
            elif liq_risk_score > 4:
                risk_factors.append({'factor': 'LIQUIDATION_CLUSTERS', 'score': 'MEDIUM', 'weight': 0.2})
            
            # 2. Order Book Risk Faktörü
            bid_ask_ratio = features.get('bid_ask_ratio', 1.0)
            if bid_ask_ratio < 0.5:
                risk_factors.append({'factor': 'ORDER_BOOK_IMBALANCE', 'score': 'HIGH', 'weight': 0.25})
            elif bid_ask_ratio < 0.8:
                risk_factors.append({'factor': 'ORDER_BOOK_IMBALANCE', 'score': 'MEDIUM', 'weight': 0.15})
            
            # 3. Volatilite Risk Faktörü
            volatility = features.get('volatility_5m', 0)
            if volatility > 3.0:
                risk_factors.append({'factor': 'HIGH_VOLATILITY', 'score': 'HIGH', 'weight': 0.2})
            elif volatility > 1.5:
                risk_factors.append({'factor': 'HIGH_VOLATILITY', 'score': 'MEDIUM', 'weight': 0.1})
            
            # 4. Teknik Gösterge Risk Faktörü
            rsi = features.get('rsi', 50)
            if rsi > 80 or rsi < 20:
                risk_factors.append({'factor': 'EXTREME_RSI', 'score': 'HIGH', 'weight': 0.15})
            elif rsi > 70 or rsi < 30:
                risk_factors.append({'factor': 'EXTREME_RSI', 'score': 'MEDIUM', 'weight': 0.1})
            
            # Toplam risk skoru hesapla
            total_weighted_score = 0
            total_weight = 0
            
            for factor in risk_factors:
                score_value = 0.8 if factor['score'] == 'HIGH' else 0.5 if factor['score'] == 'MEDIUM' else 0.2
                total_weighted_score += score_value * factor['weight']
                total_weight += factor['weight']
            
            # Base risk probability'i de ekle
            base_risk_weight = 1.0 - total_weight
            final_risk_score = (total_weighted_score + risk_probability * base_risk_weight)
            
            # Risk kategorisini belirle
            if final_risk_score > 0.7:
                risk_category = 'HIGH'
                recommendation = 'AVOID_OR_REDUCE'
                position_size = 0.1  # %10 max position
            elif final_risk_score > 0.4:
                risk_category = 'MEDIUM' 
                recommendation = 'CAUTION'
                position_size = 0.3  # %30 max position
            else:
                risk_category = 'LOW'
                recommendation = 'CONSIDER_ENTRY'
                position_size = 0.5  # %50 max position
            
            risk_report.update({
                'risk_factors': risk_factors,
                'risk_category': risk_category,
                'overall_risk_score': final_risk_score,
                'recommendation': recommendation,
                'position_size_suggestion': position_size,
                'confidence_score': min(len(risk_factors) * 0.15 + 0.3, 0.9)  # Faktör sayısına göre confidence
            })
            
            return risk_report
            
        except Exception as e:
            self.logger.error(f"Risk assessment error for {symbol}: {e}")
            return {
                'symbol': symbol,
                'overall_risk_score': risk_probability,
                'risk_category': 'UNKNOWN',
                'risk_factors': [],
                'recommendation': 'HOLD',
                'position_size_suggestion': 0.1,
                'confidence_score': 0.1
            }

    def timing_optimization(self, symbol, current_price, risk_report, market_regime='NORMAL'):
        """5. ZAMANLAMA OPTİMİZASYONU"""
        try:
            timing_suggestions = {
                'symbol': symbol,
                'optimal_entry_time': 'IMMEDIATE',
                'entry_confidence': 0.5,
                'suggested_timeframes': [],
                'market_regime': market_regime,
                'volatility_adjustment': 1.0
            }
            
            risk_score = risk_report.get('overall_risk_score', 0.5)
            risk_category = risk_report.get('risk_category', 'MEDIUM')
            
            # Piyasa rejimine göre optimizasyon
            if market_regime == 'HIGH_VOLATILITY':
                if risk_score > 0.6:
                    timing_suggestions.update({
                        'optimal_entry_time': 'DELAY_1H',
                        'entry_confidence': 0.3,
                        'suggested_timeframes': ['1H', '4H'],
                        'volatility_adjustment': 0.7  # Daha konservatif
                    })
                else:
                    timing_suggestions.update({
                        'optimal_entry_time': 'WAIT_30M', 
                        'entry_confidence': 0.6,
                        'suggested_timeframes': ['30M', '1H'],
                        'volatility_adjustment': 0.8
                    })
                    
            elif market_regime == 'LOW_VOLATILITY':
                if risk_score < 0.3:
                    timing_suggestions.update({
                        'optimal_entry_time': 'IMMEDIATE',
                        'entry_confidence': 0.8,
                        'suggested_timeframes': ['15M', '30M'],
                        'volatility_adjustment': 1.2  # Daha agresif
                    })
                else:
                    timing_suggestions.update({
                        'optimal_entry_time': 'WAIT_15M',
                        'entry_confidence': 0.7,
                        'suggested_timeframes': ['15M', '30M'],
                        'volatility_adjustment': 1.0
                    })
                    
            else:  # NORMAL regime
                if risk_score > 0.7:
                    timing_suggestions.update({
                        'optimal_entry_time': 'AVOID',
                        'entry_confidence': 0.9,
                        'suggested_timeframes': ['AVOID_TRADING'],
                        'volatility_adjustment': 0.5
                    })
                elif risk_score > 0.5:
                    timing_suggestions.update({
                        'optimal_entry_time': 'WAIT_1H',
                        'entry_confidence': 0.6,
                        'suggested_timeframes': ['1H', '4H'],
                        'volatility_adjustment': 0.8
                    })
                else:
                    timing_suggestions.update({
                        'optimal_entry_time': 'IMMEDIATE',
                        'entry_confidence': 0.7,
                        'suggested_timeframes': ['15M', '30M'],
                        'volatility_adjustment': 1.0
                    })
            
            # Risk faktörlerine göre ince ayar
            risk_factors = risk_report.get('risk_factors', [])
            high_risk_factors = len([f for f in risk_factors if f['score'] == 'HIGH'])
            
            if high_risk_factors >= 2:
                timing_suggestions['optimal_entry_time'] = 'DELAY_2H'
                timing_suggestions['entry_confidence'] = max(0.8, timing_suggestions['entry_confidence'])
                timing_suggestions['volatility_adjustment'] *= 0.6
            
            return timing_suggestions
            
        except Exception as e:
            self.logger.error(f"Timing optimization error for {symbol}: {e}")
            return {
                'symbol': symbol,
                'optimal_entry_time': 'IMMEDIATE',
                'entry_confidence': 0.5,
                'suggested_timeframes': ['30M', '1H'],
                'market_regime': 'NORMAL',
                'volatility_adjustment': 1.0
            }


    def pattern_forecasting(self, symbol, current_price, pattern_data, market_regime):
        """6. PATTERN FORECASTING - Pattern'lere dayalı tahmin"""
        try:
            forecast = {
                'symbol': symbol,
                'pattern_based_direction': 'NEUTRAL',
                'forecast_confidence': 0.5,
                'expected_volatility': 'LOW',
                'timeframe_suggestions': ['1H', '4H'],
                'pattern_analysis': []
            }
            
            # Pattern verisi yoksa default dön
            if not pattern_data or pattern_data.get('error'):
                return forecast
            
            detected_patterns = pattern_data.get('detected_patterns', [])
            dominant_pattern = pattern_data.get('dominant_pattern', {})
            
            # Pattern analizi
            pattern_analysis = []
            bull_signals = 0
            bear_signals = 0
            
            # Dominant pattern analizi
            if dominant_pattern:
                pattern_name = dominant_pattern.get('name', '')
                pattern_type = dominant_pattern.get('type', '')
                strength = dominant_pattern.get('strength', 'WEAK')
                
                # Pattern tipine göre yön tahmini
                if pattern_type == 'BULLISH':
                    bull_signals += 2 if strength == 'STRONG' else 1
                    pattern_analysis.append(f"BULLISH_{pattern_name}")
                elif pattern_type == 'BEARISH':
                    bear_signals += 2 if strength == 'STRONG' else 1
                    pattern_analysis.append(f"BEARISH_{pattern_name}")
            
            # Diğer pattern'leri analiz et
            for pattern in detected_patterns[:5]:  # İlk 5 pattern
                pattern_type = pattern.get('type', 'NEUTRAL')
                if pattern_type == 'BULLISH':
                    bull_signals += 1
                elif pattern_type == 'BEARISH':
                    bear_signals += 1
            
            # Yön tahmini
            if bull_signals > bear_signals + 2:
                direction = 'BULLISH'
                confidence = min(0.3 + (bull_signals * 0.1), 0.8)
            elif bear_signals > bull_signals + 2:
                direction = 'BEARISH' 
                confidence = min(0.3 + (bear_signals * 0.1), 0.8)
            else:
                direction = 'NEUTRAL'
                confidence = 0.5
            
            # Volatilite tahmini
            total_signals = bull_signals + bear_signals
            if total_signals >= 5:
                expected_volatility = 'HIGH'
            elif total_signals >= 3:
                expected_volatility = 'MEDIUM'
            else:
                expected_volatility = 'LOW'
            
            # Piyasa rejimine göre adjust
            if market_regime == 'HIGH_VOLATILITY':
                confidence *= 0.8  # Yüksek volatilitede confidence düşür
            elif market_regime == 'LOW_VOLATILITY':
                confidence *= 1.1  # Düşük volatilitede confidence artır
            
            forecast.update({
                'pattern_based_direction': direction,
                'forecast_confidence': confidence,
                'expected_volatility': expected_volatility,
                'pattern_analysis': pattern_analysis,
                'bull_signals': bull_signals,
                'bear_signals': bear_signals
            })
            
            return forecast
            
        except Exception as e:
            self.logger.error(f"Pattern forecasting error for {symbol}: {e}")
            return {
                'symbol': symbol,
                'pattern_based_direction': 'NEUTRAL',
                'forecast_confidence': 0.5,
                'expected_volatility': 'LOW',
                'timeframe_suggestions': ['1H', '4H'],
                'pattern_analysis': []
            }

    def regime_detection(self, symbol, volatility_5m, volume_24h, price_change_1h, order_book_imbalance):
        """7. REGIME DETECTION - Piyasa rejimi tespiti"""
        try:
            regime_score = 0
            regime_factors = []
            
            # 1. Volatilite faktörü
            if volatility_5m > 3.0:
                regime_score += 3
                regime_factors.append('HIGH_VOLATILITY')
            elif volatility_5m > 1.5:
                regime_score += 1
                regime_factors.append('MEDIUM_VOLATILITY')
            else:
                regime_factors.append('LOW_VOLATILITY')
            
            # 2. Volume faktörü
            if volume_24h > 100000000:  # 100M+ volume
                regime_score += 2
                regime_factors.append('HIGH_VOLUME')
            elif volume_24h > 50000000:  # 50M+ volume
                regime_score += 1
                regime_factors.append('MEDIUM_VOLUME')
            
            # 3. Price change faktörü
            if abs(price_change_1h) > 5.0:
                regime_score += 2
                regime_factors.append('HIGH_MOMENTUM')
            elif abs(price_change_1h) > 2.0:
                regime_score += 1
                regime_factors.append('MEDIUM_MOMENTUM')
            
            # 4. Order book imbalance faktörü
            if abs(order_book_imbalance) > 0.3:
                regime_score += 2
                regime_factors.append('HIGH_IMBALANCE')
            elif abs(order_book_imbalance) > 0.1:
                regime_score += 1
                regime_factors.append('MEDIUM_IMBALANCE')
            
            # Rejim belirleme
            if regime_score >= 6:
                regime = 'HIGH_VOLATILITY'
                description = 'Yüksek volatilite - Dikkatli ol'
            elif regime_score >= 3:
                regime = 'MEDIUM_VOLATILITY' 
                description = 'Orta volatilite - Normal işlem'
            else:
                regime = 'LOW_VOLATILITY'
                description = 'Düşük volatilite - Stabil'
            
            return {
                'symbol': symbol,
                'market_regime': regime,
                'regime_score': regime_score,
                'regime_factors': regime_factors,
                'description': description,
                'trading_suggestion': self._get_regime_suggestion(regime)
            }
            
        except Exception as e:
            self.logger.error(f"Regime detection error for {symbol}: {e}")
            return {
                'symbol': symbol,
                'market_regime': 'UNKNOWN',
                'regime_score': 0,
                'regime_factors': [],
                'description': 'Rejim tespit edilemedi',
                'trading_suggestion': 'CAUTION'
            }

    def _get_regime_suggestion(self, regime):
        """Regime'e göre işlem önerisi"""
        suggestions = {
            'HIGH_VOLATILITY': 'REDUCE_POSITION_SIZE',
            'MEDIUM_VOLATILITY': 'NORMAL_TRADING',
            'LOW_VOLATILITY': 'INCREASE_POSITION_SIZE',
            'UNKNOWN': 'CAUTION'
        }
        return suggestions.get(regime, 'CAUTION')


    def volatility_prediction(self, symbol, feature_history, current_volatility, market_regime):
        """8. VOLATILITY PREDICTION - Volatilite tahmini"""
        try:
            if symbol not in feature_history or len(feature_history[symbol]) < 10:
                return {
                    'symbol': symbol,
                    'predicted_volatility': current_volatility,
                    'volatility_trend': 'STABLE',
                    'confidence': 0.5,
                    'prediction_horizon': '1H',
                    'risk_level': 'MEDIUM'
                }
            
            prices = list(feature_history[symbol])
            
            # Geçmiş volatilite hesapla
            volatilities = []
            for i in range(1, min(20, len(prices))):
                if i >= len(prices):
                    break
                returns = []
                for j in range(max(0, i-5), i):
                    if j > 0 and prices[j] > 0:
                        return_val = (prices[j] - prices[j-1]) / prices[j-1]
                        returns.append(return_val)
                if returns:
                    vol = np.std(returns) * 100
                    volatilities.append(vol)
            
            if not volatilities:
                return {
                    'symbol': symbol,
                    'predicted_volatility': current_volatility,
                    'volatility_trend': 'STABLE',
                    'confidence': 0.5,
                    'prediction_horizon': '1H',
                    'risk_level': 'MEDIUM'
                }
            
            # Volatilite trend analizi
            recent_vol = volatilities[-1] if volatilities else current_volatility
            avg_vol = np.mean(volatilities)
            
            if recent_vol > avg_vol * 1.5:
                trend = 'INCREASING'
                predicted_vol = min(recent_vol * 1.1, 10.0)  # Max %10 volatilite
                confidence = 0.7
                risk_level = 'HIGH'
            elif recent_vol > avg_vol * 1.2:
                trend = 'SLIGHTLY_INCREASING'
                predicted_vol = recent_vol * 1.05
                confidence = 0.6
                risk_level = 'MEDIUM_HIGH'
            elif recent_vol < avg_vol * 0.7:
                trend = 'DECREASING'
                predicted_vol = max(recent_vol * 0.9, 0.1)  # Min %0.1 volatilite
                confidence = 0.7
                risk_level = 'LOW'
            else:
                trend = 'STABLE'
                predicted_vol = recent_vol
                confidence = 0.8
                risk_level = 'MEDIUM'
            
            # Piyasa rejimine göre adjust
            if market_regime == 'HIGH_VOLATILITY':
                predicted_vol *= 1.2
                confidence *= 0.9
            elif market_regime == 'LOW_VOLATILITY':
                predicted_vol *= 0.8
                confidence *= 1.1
            
            return {
                'symbol': symbol,
                'predicted_volatility': predicted_vol,
                'current_volatility': current_volatility,
                'volatility_trend': trend,
                'confidence': min(confidence, 0.95),
                'prediction_horizon': '1H',
                'risk_level': risk_level,
                'suggestion': self._get_volatility_suggestion(predicted_vol)
            }
            
        except Exception as e:
            self.logger.error(f"Volatility prediction error for {symbol}: {e}")
            return {
                'symbol': symbol,
                'predicted_volatility': current_volatility,
                'volatility_trend': 'STABLE',
                'confidence': 0.5,
                'prediction_horizon': '1H',
                'risk_level': 'MEDIUM'
            }

    def _get_volatility_suggestion(self, predicted_volatility):
        """Volatiliteye göre işlem önerisi"""
        if predicted_volatility > 5.0:
            return "REDUCE_POSITION_SIZE - High volatility expected"
        elif predicted_volatility > 3.0:
            return "USE_TIGHTER_STOPS - Medium-high volatility"
        elif predicted_volatility > 1.5:
            return "NORMAL_TRADING - Moderate volatility"
        else:
            return "INCREASE_POSITION_SIZE - Low volatility"

    def cascade_effect_modeling(self, symbol, current_risk_score, correlated_symbols, market_regime):
        """9. CASCADE EFFECT MODELING - Domino etkisi modellemesi"""
        try:
            cascade_risk = {
                'symbol': symbol,
                'cascade_risk_score': 0.0,
                'cascade_level': 'LOW',
                'affected_symbols': [],
                'propagation_probability': 0.0,
                'recommendation': 'NO_ACTION'
            }
            
            # Base cascade risk
            base_risk = current_risk_score / 10.0  # 0-1 scale
            
            # Correlated symbols'dan cascade risk hesapla
            if correlated_symbols and len(correlated_symbols) > 0:
                high_risk_correlated = [s for s in correlated_symbols if s.get('correlation', 0) > 0.7]
                
                if high_risk_correlated:
                    cascade_risk_score = base_risk + (len(high_risk_correlated) * 0.1)
                    affected_symbols = [s['symbol'] for s in high_risk_correlated[:3]]
                    
                    # Cascade level belirleme
                    if cascade_risk_score > 0.7:
                        cascade_level = 'HIGH'
                        propagation_probability = 0.8
                        recommendation = 'REDUCE_EXPOSURE_IMMEDIATELY'
                    elif cascade_risk_score > 0.5:
                        cascade_level = 'MEDIUM_HIGH'
                        propagation_probability = 0.6
                        recommendation = 'REDUCE_POSITION_SIZE'
                    elif cascade_risk_score > 0.3:
                        cascade_level = 'MEDIUM'
                        propagation_probability = 0.4
                        recommendation = 'MONITOR_CLOSELY'
                    else:
                        cascade_level = 'LOW'
                        propagation_probability = 0.2
                        recommendation = 'NO_ACTION'
                    
                    # Market regime adjust
                    if market_regime == 'HIGH_VOLATILITY':
                        cascade_risk_score = min(cascade_risk_score * 1.3, 1.0)
                        propagation_probability = min(propagation_probability * 1.2, 0.95)
                    
                    cascade_risk.update({
                        'cascade_risk_score': cascade_risk_score,
                        'cascade_level': cascade_level,
                        'affected_symbols': affected_symbols,
                        'propagation_probability': propagation_probability,
                        'recommendation': recommendation
                    })
            
            return cascade_risk

        


        except Exception as e:
            self.logger.error(f"Cascade effect modeling error for {symbol}: {e}")
            return {
                'symbol': symbol,
                'cascade_risk_score': 0.0,
                'cascade_level': 'LOW',
                'affected_symbols': [],
                'propagation_probability': 0.0,
                'recommendation': 'NO_ACTION'
            }

    def recovery_estimation(self, symbol, current_price, liquidation_data, volatility_prediction, market_regime):
        """10. RECOVERY ESTIMATION - Toparlanma tahmini"""
        try:
            recovery_analysis = {
                'symbol': symbol,
                'recovery_probability': 0.5,
                'recovery_time_estimate': 'UNKNOWN',
                'recovery_confidence': 0.5,
                'key_levels': [],
                'scenario_analysis': [],
                'recommendation': 'HOLD'
            }
            
            # Liquidation datadan temel analiz
            liquidation_levels = liquidation_data.get('liquidation_levels', {})
            long_liq_levels = liquidation_levels.get('long', [])
            short_liq_levels = liquidation_levels.get('short', [])
            risk_score = liquidation_data.get('risk_score', 0)
            
            # Yakın liquidation seviyelerini bul
            nearby_long_liq = [liq for liq in long_liq_levels if liq > current_price]
            nearby_short_liq = [liq for liq in short_liq_levels if liq < current_price]
            
            # Key levels belirleme
            key_levels = []
            
            # Support levels (short liquidation seviyeleri)
            if nearby_short_liq:
                support_level = min(nearby_short_liq)
                key_levels.append({
                    'level': support_level,
                    'type': 'SUPPORT',
                    'strength': 'STRONG' if len(nearby_short_liq) > 3 else 'MEDIUM',
                    'distance_percent': ((current_price - support_level) / current_price) * 100
                })
            
            # Resistance levels (long liquidation seviyeleri)
            if nearby_long_liq:
                resistance_level = min(nearby_long_liq)
                key_levels.append({
                    'level': resistance_level,
                    'type': 'RESISTANCE', 
                    'strength': 'STRONG' if len(nearby_long_liq) > 3 else 'MEDIUM',
                    'distance_percent': ((resistance_level - current_price) / current_price) * 100
                })
            
            # Recovery probability hesaplama
            base_recovery_prob = 0.5
            
            # Risk skoruna göre adjust
            if risk_score >= 8:
                base_recovery_prob = 0.2  # Yüksek riskte düşük recovery
            elif risk_score >= 6:
                base_recovery_prob = 0.4
            elif risk_score <= 3:
                base_recovery_prob = 0.7  # Düşük riskte yüksek recovery
            
            # Volatiliteye göre adjust
            predicted_volatility = volatility_prediction.get('predicted_volatility', 0)
            if predicted_volatility > 5.0:
                base_recovery_prob *= 0.7  # Yüksek volatilitede recovery zor
            elif predicted_volatility < 1.0:
                base_recovery_prob *= 1.2  # Düşük volatilitede recovery kolay
            
            # Piyasa rejimine göre adjust
            if market_regime == 'HIGH_VOLATILITY':
                base_recovery_prob *= 0.8
                recovery_time = '4H-1D'
            elif market_regime == 'LOW_VOLATILITY':
                base_recovery_prob *= 1.1
                recovery_time = '1H-4H'
            else:
                recovery_time = '2H-8H'
            
            # Senaryo analizi
            scenarios = []
            
            # Bullish scenario
            if len(nearby_short_liq) > len(nearby_long_liq):
                scenarios.append({
                    'scenario': 'BULLISH_RECOVERY',
                    'probability': base_recovery_prob * 1.2,
                    'target': min(nearby_long_liq) if nearby_long_liq else current_price * 1.03,
                    'description': 'Short liquidation baskısı ile yukarı hareket'
                })
            
            # Bearish scenario
            if len(nearby_long_liq) > len(nearby_short_liq):
                scenarios.append({
                    'scenario': 'BEARISH_CONTINUATION', 
                    'probability': 1 - base_recovery_prob,
                    'target': max(nearby_short_liq) if nearby_short_liq else current_price * 0.97,
                    'description': 'Long liquidation ile aşağı hareket'
                })
            
            # Sideways scenario
            scenarios.append({
                'scenario': 'SIDEWAYS_CONSOLIDATION',
                'probability': 0.3,
                'target': current_price,
                'description': 'Konsolidasyon ve denge arayışı'
            })
            
            # Recommendation belirleme
            if base_recovery_prob > 0.7:
                recommendation = 'CONSIDER_ENTRY'
            elif base_recovery_prob > 0.5:
                recommendation = 'HOLD_AND_MONITOR'
            elif base_recovery_prob > 0.3:
                recommendation = 'REDUCE_EXPOSURE'
            else:
                recommendation = 'AVOID_OR_EXIT'
            
            recovery_analysis.update({
                'recovery_probability': min(base_recovery_prob, 0.95),
                'recovery_time_estimate': recovery_time,
                'recovery_confidence': min(base_recovery_prob * 1.5, 0.9),
                'key_levels': key_levels,
                'scenario_analysis': scenarios[:2],  # İlk 2 senaryo
                'recommendation': recommendation
            })
            
            return recovery_analysis
            
        except Exception as e:
            self.logger.error(f"Recovery estimation error for {symbol}: {e}")
            return {
                'symbol': symbol,
                'recovery_probability': 0.5,
                'recovery_time_estimate': 'UNKNOWN',
                'recovery_confidence': 0.5,
                'key_levels': [],
                'scenario_analysis': [],
                'recommendation': 'HOLD'
            }

        # predictive_models.py - recovery_estimation'dan SONRA ekleyelim

    def collect_training_data(self, symbol, features, actual_outcome):
        """Training data topla - Gerçek piyasa verileriyle"""
        try:
            # Features'a actual outcome'u ekle
            training_sample = features.copy()
            training_sample['target'] = actual_outcome  # 1 = Liquidation oldu, 0 = Olmadı
            training_sample['timestamp'] = datetime.now().timestamp()
            
            # Training data'yı kaydet (geçici olarak memory'de tut)
            if not hasattr(self, 'training_dataset'):
                self.training_dataset = []
            
            self.training_dataset.append(training_sample)
            
            # Maximum 1000 sample tut, eski verileri temizle
            if len(self.training_dataset) > 1000:
                self.training_dataset = self.training_dataset[-1000:]
                
            self.logger.info(f"📊 Training data collected for {symbol}. Total samples: {len(self.training_dataset)}")
            
        except Exception as e:
            self.logger.error(f"Training data collection error: {e}")

    def train_with_real_data(self):
        """Gerçek data ile modeli eğit"""
        try:
            if not hasattr(self, 'training_dataset') or len(self.training_dataset) < 100:
                self.logger.warning("❌ Yeterli training data yok. Minimum 100 sample gerekli.")
                return False
            
            self.logger.info(f"🔄 Model eğitimi başlıyor... {len(self.training_dataset)} sample ile")
            
            # DataFrame oluştur
            df = pd.DataFrame(self.training_dataset)
            
            # NaN değerleri temizle
            df = df.dropna()
            
            if len(df) < 50:
                self.logger.warning("❌ Temizlenmiş data yetersiz.")
                return False
            
            # Features ve target'ı ayır
            X = df.drop(['target', 'timestamp'], axis=1, errors='ignore')
            y = df['target']
            
            # Sadece numeric kolonları seç
            numeric_columns = X.select_dtypes(include=[np.number]).columns.tolist()
            X = X[numeric_columns]
            
            if len(numeric_columns) < 5:
                self.logger.warning("❌ Yeterli numeric feature yok.")
                return False
            
            self.feature_columns = numeric_columns
            
            # Train-test split
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            # Ölçeklendirme
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Modeli eğit
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42
            )
            self.model.fit(X_train_scaled, y_train)
            
            # Accuracy hesapla
            train_accuracy = self.model.score(X_train_scaled, y_train)
            test_accuracy = self.model.score(X_test_scaled, y_test)
            
            self.is_trained = True
            
            self.logger.info(f"✅ Model eğitildi! Train Accuracy: {train_accuracy:.3f}, Test Accuracy: {test_accuracy:.3f}")
            self.logger.info(f"📊 Features: {len(self.feature_columns)}, Samples: {len(df)}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Model training error: {e}")
            return False

    def initialize_with_synthetic_data(self):
        """İlk başlangıç için synthetic data ile eğit"""
        try:
            self.logger.info("🔄 Synthetic data ile ilk model eğitimi...")
            
            synthetic_data = []
            
            # Synthetic HIGH risk samples (liquidation olmuş)
            for i in range(100):
                high_risk_sample = {
                    'price': 50000 + np.random.normal(0, 5000),
                    'volatility_5m': 2.5 + np.random.random() * 3,
                    'bid_ask_ratio': 0.2 + np.random.random() * 0.3,
                    'order_book_imbalance': -0.6 + np.random.random() * 0.4,
                    'liquidation_risk_score': 8 + np.random.randint(0, 3),
                    'liquidation_clusters': 4 + np.random.randint(0, 4),
                    'rsi': 75 + np.random.randint(0, 20),
                    'spread_percentage': 0.15 + np.random.random() * 0.2,
                    'price_change_1h': -3 + np.random.random() * 6,
                    'target': 1  # HIGH risk
                }
                synthetic_data.append(high_risk_sample)
            
            # Synthetic LOW risk samples (liquidation olmamış)
            for i in range(100):
                low_risk_sample = {
                    'price': 50000 + np.random.normal(0, 5000),
                    'volatility_5m': 0.5 + np.random.random() * 1,
                    'bid_ask_ratio': 1.1 + np.random.random() * 0.5,
                    'order_book_imbalance': 0.1 + np.random.random() * 0.3,
                    'liquidation_risk_score': 1 + np.random.randint(0, 3),
                    'liquidation_clusters': 0 + np.random.randint(0, 2),
                    'rsi': 45 + np.random.randint(0, 20),
                    'spread_percentage': 0.03 + np.random.random() * 0.05,
                    'price_change_1h': -1 + np.random.random() * 2,
                    'target': 0  # LOW risk
                }
                synthetic_data.append(low_risk_sample)
            
            # Modeli eğit
            success = self.train_model(synthetic_data)
            
            if success:
                self.logger.info("✅ Synthetic model başarıyla eğitildi!")
                # Model durumunu göster
                status = self.get_model_status()
                self.logger.info(f"📊 Model Status: {status}")
            else:
                self.logger.error("❌ Synthetic model eğitilemedi!")
                
            return success
            
        except Exception as e:
            self.logger.error(f"❌ Synthetic training error: {e}")
            return False



    def _clean_old_cache(self):
        """Eski cache'leri temizle"""
        try:
            current_time = datetime.now()
            keys_to_remove = []
            
            for key, (value, timestamp) in self.prediction_cache.items():
                if current_time - timestamp > self.cache_duration:
                    keys_to_remove.append(key)
            
            for key in keys_to_remove:
                del self.prediction_cache[key]
                
        except Exception as e:
            self.logger.error(f"Cache cleaning error: {e}")

    def get_model_status(self):
        """Model durumunu raporla"""
        return {
            'is_trained': self.is_trained,
            'feature_count': len(self.feature_columns),
            'cache_size': len(self.prediction_cache),
            'model_type': 'RandomForest',
            'accuracy_estimate': 'N/A'  # Backtest sonrası dolacak
        }