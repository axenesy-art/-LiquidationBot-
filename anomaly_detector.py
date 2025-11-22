# anomaly_detector.py - TAM FIXLENMİŞ
import logging
import numpy as np
from collections import deque
from datetime import datetime, timedelta
import statistics

class AnomalyDetector:
    def __init__(self, config=None):
        self.config = config or {}
        self.logger = logging.getLogger('AnomalyDetector')
        
        # Volume spike detection için
        self.volume_history = {}
        self.volume_spike_threshold = 3.0  # 3x normal volume
        
        # Price deviation için  
        self.price_history = {}
        self.price_deviation_threshold = 2.0  # 2x standart sapma
        
        # Liquidation anomaly için
        self.liquidation_history = {}
        
        # Whale movement tracking
        self.whale_alert_history = {}
        
        # Anomaly scoring
        self.anomaly_scores = {}
        
        # 🆕 EKSİK OLANLARI EKLEDİM
        self.anomaly_cache = {}
        
        self.logger.info("🔍 Anomaly Detector initialized")

    def detect_volume_spike(self, symbol, current_volume):
        """
        Volume spike detection - ML_ENGINE İÇİN UYUMLU
        Returns: Dict with anomaly detection results
        """
        try:
            if symbol not in self.volume_history:
                self.volume_history[symbol] = deque(maxlen=100)
            
            self.volume_history[symbol].append(current_volume)
            
            if len(self.volume_history[symbol]) < 20:
                return {
                    'is_anomaly': False,
                    'anomaly_score': 0.0,
                    'spike_ratio': 1.0,
                    'current_volume': current_volume,
                    'average_volume': current_volume,
                    'confidence': 0.1
                }
            
            volumes = list(self.volume_history[symbol])[-20:]
            previous_volumes = volumes[:-1]
            
            if len(previous_volumes) < 5:
                return {
                    'is_anomaly': False,
                    'anomaly_score': 0.0,
                    'spike_ratio': 1.0,
                    'current_volume': current_volume,
                    'average_volume': current_volume,
                    'confidence': 0.1
                }
            
            avg_volume = statistics.mean(previous_volumes)
            
            if avg_volume == 0:
                return {
                    'is_anomaly': False,
                    'anomaly_score': 0.0,
                    'spike_ratio': 1.0,
                    'current_volume': current_volume,
                    'average_volume': current_volume,
                    'confidence': 0.1
                }
            
            spike_ratio = current_volume / avg_volume
            is_anomaly = spike_ratio > self.volume_spike_threshold
            
            # Anomaly score hesapla (0.0 - 1.0 arası)
            anomaly_score = min((spike_ratio - 1.0) / 5.0, 1.0) if is_anomaly else 0.0
            confidence = min(spike_ratio / 10.0, 0.9) if is_anomaly else 0.1
            
            result = {
                'is_anomaly': is_anomaly,
                'anomaly_score': anomaly_score,
                'spike_ratio': round(spike_ratio, 2),
                'current_volume': current_volume,
                'average_volume': avg_volume,
                'confidence': confidence,
                'type': 'VOLUME_SPIKE' if is_anomaly else 'NORMAL'
            }
            
            return result
            
        except Exception as e:
            self.logger.error(f"Volume spike detection error for {symbol}: {e}")
            return {
                'is_anomaly': False,
                'anomaly_score': 0.0,
                'spike_ratio': 1.0,
                'current_volume': current_volume,
                'average_volume': current_volume,
                'confidence': 0.1,
                'type': 'ERROR'
            }

    def detect_price_deviation(self, price_data):
        """
        Price deviation detection - ML_ENGINE İÇİN UYUMLU
        price_data: dict with 'current' and 'previous' prices
        """
        try:
            if not price_data or 'current' not in price_data:
                return {
                    'is_anomaly': False,
                    'anomaly_score': 0.0,
                    'price_change': 0.0,
                    'current_price': 0,
                    'previous_price': 0,
                    'confidence': 0.1
                }
            
            current_price = price_data['current']
            previous_price = price_data.get('previous', current_price * 0.99)
            
            if previous_price == 0:
                return {
                    'is_anomaly': False,
                    'anomaly_score': 0.0,
                    'price_change': 0.0,
                    'current_price': current_price,
                    'previous_price': previous_price,
                    'confidence': 0.1
                }
            
            price_change = abs(current_price - previous_price) / previous_price
            is_anomaly = price_change > 0.05  # %5'ten fazla değişim
            
            # Anomaly score hesapla
            anomaly_score = min(price_change / 0.1, 1.0) if is_anomaly else 0.0
            confidence = min(price_change / 0.15, 0.9) if is_anomaly else 0.1
            
            result = {
                'is_anomaly': is_anomaly,
                'anomaly_score': anomaly_score,
                'price_change': round(price_change, 4),
                'current_price': current_price,
                'previous_price': previous_price,
                'confidence': confidence,
                'type': 'PRICE_DEVIATION' if is_anomaly else 'NORMAL'
            }
            
            return result
            
        except Exception as e:
            self.logger.error(f"Price deviation detection error: {e}")
            return {
                'is_anomaly': False,
                'anomaly_score': 0.0,
                'price_change': 0.0,
                'current_price': 0,
                'previous_price': 0,
                'confidence': 0.1,
                'type': 'ERROR'
            }

    def update_volume_data(self, symbol, volume, timestamp):
        """Volume data güncelleme ve spike detection"""
        if symbol not in self.volume_history:
            self.volume_history[symbol] = deque(maxlen=100)
        
        self.volume_history[symbol].append((volume, timestamp))
        return self._detect_volume_spike(symbol, volume)

    def _detect_volume_spike(self, symbol, current_volume):
        """Volume spike tespiti - HATA DÜZELTME"""
        if symbol not in self.volume_history or len(self.volume_history[symbol]) < 20:
            return None
            
        volumes = [v[0] for v in self.volume_history[symbol][-20:]]
        
        if len(volumes) < 5:
            return None
            
        previous_volumes = volumes[:-1]
        if len(previous_volumes) == 0:
            return None
            
        avg_volume = statistics.mean(previous_volumes)
        
        if avg_volume == 0:
            return None
            
        spike_ratio = current_volume / avg_volume
        
        if spike_ratio > self.volume_spike_threshold:
            anomaly_level = "HIGH" if spike_ratio > 5.0 else "MEDIUM"
            return {
                'type': 'VOLUME_SPIKE',
                'symbol': symbol,
                'current_volume': current_volume,
                'average_volume': avg_volume,
                'spike_ratio': round(spike_ratio, 2),
                'level': anomaly_level,
                'timestamp': datetime.now()
            }
        return None

    def update_price_data(self, symbol, price, timestamp):
        """Price data güncelleme ve deviation detection"""
        if symbol not in self.price_history:
            self.price_history[symbol] = deque(maxlen=50)
        
        self.price_history[symbol].append((price, timestamp))
        return self._detect_price_deviation(symbol, price)

    def _detect_price_deviation(self, symbol, current_price):
        """Price deviation tespiti - HATA DÜZELTME"""
        if symbol not in self.price_history or len(self.price_history[symbol]) < 30:
            return None
            
        prices = [p[0] for p in self.price_history[symbol][-30:]]
        
        if len(prices) < 10:
            return None
            
        previous_prices = prices[:-1]
        if len(previous_prices) < 2:
            return None
            
        mean_price = statistics.mean(previous_prices)
        stdev = statistics.stdev(previous_prices)
        
        if stdev == 0:
            return None
            
        deviation = abs(current_price - mean_price) / stdev
        
        if deviation > self.price_deviation_threshold:
            anomaly_level = "EXTREME" if deviation > 3.0 else "HIGH"
            return {
                'type': 'PRICE_DEVIATION',
                'symbol': symbol,
                'current_price': current_price,
                'mean_price': mean_price,
                'deviation_ratio': round(deviation, 2),
                'level': anomaly_level,
                'timestamp': datetime.now()
            }
        return None

    def detect_liquidation_anomaly(self, symbol, liquidation_data):
        """Liquidation pattern anomaly detection"""
        if symbol not in self.liquidation_history:
            self.liquidation_history[symbol] = deque(maxlen=50)
        
        self.liquidation_history[symbol].append(liquidation_data)
        
        if len(self.liquidation_history[symbol]) >= 10:
            recent_liquidations = list(self.liquidation_history[symbol])[-5:]
            avg_liquidation = statistics.mean([l['estimated_size'] for l in recent_liquidations if 'estimated_size' in l])
            
            current_size = liquidation_data.get('estimated_size', 0)
            if current_size > avg_liquidation * 2:
                return {
                    'type': 'LIQUIDATION_SPIKE',
                    'symbol': symbol,
                    'current_size': current_size,
                    'average_size': avg_liquidation,
                    'spike_ratio': round(current_size / avg_liquidation, 2),
                    'level': "HIGH",
                    'timestamp': datetime.now()
                }
        return None

    def detect_whale_anomaly(self, symbol, whale_data):
        """Whale movement anomaly detection"""
        if symbol not in self.whale_alert_history:
            self.whale_alert_history[symbol] = deque(maxlen=20)
        
        self.whale_alert_history[symbol].append(whale_data)
        
        recent_alerts = list(self.whale_alert_history[symbol])[-10:]
        if len(recent_alerts) >= 5:
            time_spans = []
            for i in range(1, len(recent_alerts)):
                time_diff = recent_alerts[i]['timestamp'] - recent_alerts[i-1]['timestamp']
                time_spans.append(time_diff.total_seconds())
            
            if time_spans:
                avg_time_span = statistics.mean(time_spans)
                if avg_time_span < 300:
                    return {
                        'type': 'WHALE_ACTIVITY_SPIKE',
                        'symbol': symbol,
                        'alerts_count': len(recent_alerts),
                        'avg_time_between_alerts': round(avg_time_span, 2),
                        'level': "HIGH",
                        'timestamp': datetime.now()
                    }
        return None

    def calculate_anomaly_score(self, symbol, anomalies):
        """Anomaly scoring sistemi"""
        if symbol not in self.anomaly_scores:
            self.anomaly_scores[symbol] = 0
        
        score_increase = 0
        for anomaly in anomalies:
            if anomaly['level'] == 'EXTREME':
                score_increase += 30
            elif anomaly['level'] == 'HIGH':
                score_increase += 20
            elif anomaly['level'] == 'MEDIUM':
                score_increase += 10
        
        self.anomaly_scores[symbol] = max(0, self.anomaly_scores[symbol] * 0.8 + score_increase)
        return self.anomaly_scores[symbol]

    def analyze_market_anomalies(self, symbol, market_data):
        """Tüm anomaly detection'ları çalıştır"""
        anomalies = []
        
        if 'volume' in market_data:
            volume_anomaly = self.update_volume_data(symbol, market_data['volume'], market_data.get('timestamp'))
            if volume_anomaly:
                anomalies.append(volume_anomaly)
        
        if 'price' in market_data:
            price_anomaly = self.update_price_data(symbol, market_data['price'], market_data.get('timestamp'))
            if price_anomaly:
                anomalies.append(price_anomaly)
        
        if 'liquidation_data' in market_data:
            liq_anomaly = self.detect_liquidation_anomaly(symbol, market_data['liquidation_data'])
            if liq_anomaly:
                anomalies.append(liq_anomaly)
        
        if 'whale_data' in market_data:
            whale_anomaly = self.detect_whale_anomaly(symbol, market_data['whale_data'])
            if whale_anomaly:
                anomalies.append(whale_anomaly)
        
        if anomalies:
            anomaly_score = self.calculate_anomaly_score(symbol, anomalies)
            return {
                'symbol': symbol,
                'anomalies': anomalies,
                'total_score': anomaly_score,
                'alert_level': 'HIGH' if anomaly_score > 50 else 'MEDIUM' if anomaly_score > 25 else 'LOW',
                'timestamp': datetime.now()
            }
        
        return None