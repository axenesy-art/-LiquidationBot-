# liquidation_detector.py - SON VE TAM ÇALIŞAN VERSİYON
import time
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import logging
from dataclasses import dataclass
from enum import Enum

class RiskLevel(Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM" 
    HIGH = "HIGH"
    EXTREME = "EXTREME"

class LiquidationSide(Enum):
    LONG = "LONG"
    SHORT = "SHORT"
    BOTH = "BOTH"

@dataclass
class LiquidationZone:
    symbol: str
    price_level: float
    side: LiquidationSide
    density: float
    estimated_liq_amount: float
    distance_to_current: float
    confidence: float

@dataclass
class MarketConditions:
    volatility_24h: float
    volume_24h: float
    volume_change_24h: float
    market_cap: float
    price_change_24h: float
    dominance: float

class LiquidationDetector:
    def __init__(self, 
                 volatility_threshold: float = 1.0,  # %1.0'e düşürüldü
                 cluster_range: float = 0.03,        # %3
                 high_risk_threshold: float = 1.0,   # %1.0
                 volume_spike_threshold: float = 2.0,
                 time_window: int = 60):
        """
        GELİŞMİŞ LIQUIDATION DETECTION ENGINE - GERÇEKÇİ
        """
        self.volatility_threshold = volatility_threshold
        self.cluster_range = cluster_range
        self.high_risk_threshold = high_risk_threshold
        self.volume_spike_threshold = volume_spike_threshold
        self.time_window = time_window
        
        # Veri yapıları
        self.price_history = {}
        self.liq_zones_history = {}
        self.market_conditions = {}
        
        # Liquidation pattern parametreleri
        self.liq_cascade_threshold = 0.03
        self.whale_activity_threshold = 1000000
        self.funding_rate_impact = 0.001
        
        # Advanced metrics
        self.volume_profile = {}
        self.order_book_snapshot = {}
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger('LiquidationDetector')

    def detect_clusters(self, 
                       symbol: str, 
                       current_price: float, 
                       volume: float = None,
                       market_data: Dict = None) -> Dict:
        """
        GERÇEKÇİ LIQUIDATION CLUSTER TESPİTİ
        """
        start_time = time.time()
        
        try:
            if not self._validate_input(symbol, current_price):
                return self._get_default_result(symbol, current_price)

            self._update_market_data(symbol, current_price, volume, market_data)
            
            # GERÇEKÇİ liquidation seviyeleri
            liq_levels = self._calculate_realistic_liquidation_levels(symbol, current_price)
            
            # Gerçekçi cluster analizi
            cluster_analysis = self._analyze_realistic_clusters(symbol, liq_levels, current_price)
            
            # Risk değerlendirmesi
            risk_assessment = self._assess_realistic_risk(symbol, cluster_analysis, current_price)
            
            # Pattern recognition
            patterns = self._detect_realistic_patterns(symbol, cluster_analysis)
            
            result = {
                'symbol': symbol,
                'current_price': current_price,
                'timestamp': time.time(),
                'liquidation_levels': liq_levels,
                'cluster_analysis': cluster_analysis,
                'risk_assessment': risk_assessment,
                'patterns': patterns,
                'high_risk_signal': risk_assessment['overall_risk'] in ['HIGH', 'EXTREME'],
                'immediate_liq_risk': risk_assessment['immediate_risk'],
                'predicted_liq_price': risk_assessment['predicted_liq_price'],
                'processing_time': time.time() - start_time,
                'data_quality': self._assess_data_quality(symbol)
            }
            
            self._log_detection_result(symbol, result)
            return result
            
        except Exception as e:
            self.logger.error(f"Liquidation detection error for {symbol}: {str(e)}")
            return self._get_error_result(symbol, current_price, str(e))

    def _validate_input(self, symbol: str, current_price: float) -> bool:
        """Girdi validasyonu"""
        if not symbol or not isinstance(symbol, str):
            return False
        if not isinstance(current_price, (int, float)) or current_price <= 0:
            return False
        return True

    def _update_market_data(self, symbol: str, current_price: float, volume: float = None, market_data: Dict = None):
        """Market verilerini güncelle"""
        if symbol not in self.price_history:
            self.price_history[symbol] = []
        
        price_data = {
            'price': current_price,
            'volume': volume,
            'timestamp': time.time(),
            'market_data': market_data
        }
        
        self.price_history[symbol].append(price_data)
        
        # Eski verileri temizle
        current_time = time.time()
        self.price_history[symbol] = [
            data for data in self.price_history[symbol] 
            if current_time - data['timestamp'] <= self.time_window * 60
        ][-100:]  # Son 100 veriyi tut
        
        self._update_market_conditions(symbol)

    def _update_market_conditions(self, symbol: str):
        """Market koşullarını güncelle"""
        if symbol not in self.price_history or len(self.price_history[symbol]) < 5:
            return
        
        prices = [data['price'] for data in self.price_history[symbol]]
        
        # Gerçek volatility hesapla
        returns = np.diff(prices) / prices[:-1]
        volatility = np.std(returns) * 100 * np.sqrt(24) if len(returns) > 0 else 2.0
        
        # Price change
        price_change = ((prices[-1] - prices[0]) / prices[0]) * 100 if len(prices) > 1 else 0
        
        self.market_conditions[symbol] = MarketConditions(
            volatility_24h=volatility,
            volume_24h=0,
            volume_change_24h=0,
            market_cap=0,
            price_change_24h=price_change,
            dominance=0
        )

    def _calculate_realistic_liquidation_levels(self, symbol: str, current_price: float) -> Dict:
        """GERÇEKÇİ LIQUIDATION SEVİYELERİ"""
        
        # Gerçek volatility
        volatility = self._calculate_real_volatility(symbol)
        market_cond = self.market_conditions.get(symbol)
        
        # Dynamic liquidation distances - GERÇEKÇİ
        base_distance = max(0.5, min(5.0, volatility * 0.8))  # %0.5 - %5 arası
        
        # Price history-based levels
        price_history = self._get_recent_price_history(symbol)
        support, resistance = self._calculate_real_support_resistance(price_history, current_price)
        
        # Long liquidation (daha gerçekçi)
        long_liq_distance = current_price * (base_distance / 100)
        long_liq_level = current_price - long_liq_distance
        
        # Support'a yakınsa adjustment
        if support > 0 and (current_price - support) < long_liq_distance:
            long_liq_level = support * 0.995  # Support'un %0.5 altı
        
        # Short liquidation (daha gerçekçi)
        short_liq_distance = current_price * (base_distance / 100)
        short_liq_level = current_price + short_liq_distance
        
        # Resistance'a yakınsa adjustment
        if resistance > 0 and (resistance - current_price) < short_liq_distance:
            short_liq_level = resistance * 1.005  # Resistance'ın %0.5 üstü
        
        return {
            'long_liquidation': long_liq_level,
            'short_liquidation': short_liq_level,
            'support_level': support,
            'resistance_level': resistance,
            'volatility_percent': volatility,
            'long_liq_distance_percent': ((current_price - long_liq_level) / current_price) * 100,
            'short_liq_distance_percent': ((short_liq_level - current_price) / current_price) * 100,
            'base_volatility': base_distance,
            'current_price': current_price
        }

    def _calculate_real_volatility(self, symbol: str) -> float:
        """GERÇEK VOLATİLİTE HESAPLA"""
        if symbol not in self.price_history or len(self.price_history[symbol]) < 10:
            return 2.0
        
        prices = [data['price'] for data in self.price_history[symbol][-50:]]
        
        if len(prices) < 5:
            return 2.0
        
        returns = []
        for i in range(1, len(prices)):
            daily_return = (prices[i] - prices[i-1]) / prices[i-1]
            returns.append(abs(daily_return))
        
        if returns:
            real_volatility = np.std(returns) * 100 * np.sqrt(24)
            return min(15.0, max(0.3, real_volatility))  # %0.3 - %15 arası
        
        return 2.0

    def _get_recent_price_history(self, symbol: str) -> List[float]:
        """Son fiyat geçmişini getir"""
        if symbol not in self.price_history:
            return []
        return [data['price'] for data in self.price_history[symbol]]

    def _calculate_real_support_resistance(self, prices: List[float], current_price: float) -> tuple:
        """GERÇEK SUPPORT/RESISTANCE SEVİYELERİ"""
        if len(prices) < 10:
            return current_price * 0.98, current_price * 1.02
        
        # Recent high/low
        recent_prices = prices[-20:] if len(prices) >= 20 else prices
        support = min(recent_prices) * 0.995
        resistance = max(recent_prices) * 1.005
        
        return support, resistance

    def _analyze_realistic_clusters(self, symbol: str, liq_levels: Dict, current_price: float) -> Dict:
        """GERÇEKÇİ CLUSTER ANALİZİ"""
        
        long_liq = liq_levels['long_liquidation']
        short_liq = liq_levels['short_liquidation']
        
        # GERÇEK distance hesapla
        long_distance = ((current_price - long_liq) / current_price) * 100
        short_distance = ((short_liq - current_price) / current_price) * 100
        
        # Gerçek cluster density
        long_density = self._calculate_real_cluster_density(symbol, long_liq, 'long')
        short_density = self._calculate_real_cluster_density(symbol, short_liq, 'short')
        
        return {
            'long_liquidation_distance_percent': max(0.1, round(long_distance, 2)),
            'short_liquidation_distance_percent': max(0.1, round(short_distance, 2)),
            'long_cluster_density': long_density,
            'short_cluster_density': short_density,
            'nearest_liquidation': 'LONG' if long_distance < short_distance else 'SHORT',
            'nearest_distance_percent': round(min(long_distance, short_distance), 2),
            'volatility': liq_levels.get('volatility_percent', 2.0)
        }

    def _calculate_real_cluster_density(self, symbol: str, price_level: float, side: str) -> Dict:
        """GERÇEK CLUSTER YOĞUNLUĞU"""
        if symbol not in self.price_history or len(self.price_history[symbol]) < 5:
            return {'density': 'LOW', 'score': 10, 'trades_count': 0}
        
        nearby_trades = 0
        total_trades = len(self.price_history[symbol])
        
        # %1.5 band içindeki trade'leri say
        for data in self.price_history[symbol]:
            price_diff = abs(data['price'] - price_level) / price_level * 100
            if price_diff <= 1.5:
                nearby_trades += 1
        
        density_ratio = (nearby_trades / total_trades) * 100 if total_trades > 0 else 0
        
        if density_ratio > 25:
            density_level = 'HIGH'
        elif density_ratio > 12:
            density_level = 'MEDIUM'
        else:
            density_level = 'LOW'
        
        return {
            'density': density_level,
            'score': round(density_ratio, 1),
            'trades_count': nearby_trades
        }

    def _assess_realistic_risk(self, symbol: str, cluster_analysis: Dict, current_price: float) -> Dict:
        """GERÇEKÇİ RİSK DEĞERLENDİRMESİ"""
        
        risk_score = 0
        risk_factors = []
        immediate_risk = False
        
        # 1. Proximity Risk - DAHA HASSAS
        nearest_distance = cluster_analysis['nearest_distance_percent']
        if nearest_distance < 0.5:
            risk_score += 4
            risk_factors.append('EXTREME_PROXIMITY')
            immediate_risk = True
        elif nearest_distance < 1.0:
            risk_score += 3
            risk_factors.append('HIGH_PROXIMITY')
            immediate_risk = True
        elif nearest_distance < 1.5:
            risk_score += 2
            risk_factors.append('MEDIUM_PROXIMITY')
        elif nearest_distance < 2.5:
            risk_score += 1
            risk_factors.append('LOW_PROXIMITY')
        
        # 2. Density Risk
        long_density = cluster_analysis['long_cluster_density']['density']
        short_density = cluster_analysis['short_cluster_density']['density']
        
        if long_density == 'HIGH' and short_density == 'HIGH':
            risk_score += 3
            risk_factors.append('DUAL_HIGH_DENSITY')
        elif long_density == 'HIGH' or short_density == 'HIGH':
            risk_score += 2
            risk_factors.append('SINGLE_HIGH_DENSITY')
        elif long_density == 'MEDIUM' or short_density == 'MEDIUM':
            risk_score += 1
            risk_factors.append('MEDIUM_DENSITY')
        
        # 3. Volatility Risk
        market_cond = self.market_conditions.get(symbol)
        if market_cond and market_cond.volatility_24h > 5.0:
            risk_score += 2
            risk_factors.append('HIGH_VOLATILITY')
        elif market_cond and market_cond.volatility_24h > 8.0:
            risk_score += 3
            risk_factors.append('EXTREME_VOLATILITY')
            immediate_risk = True
        
        # Overall Risk Classification
        if risk_score >= 6:
            overall_risk = 'EXTREME'
            immediate_risk = True
        elif risk_score >= 4:
            overall_risk = 'HIGH'
            immediate_risk = True
        elif risk_score >= 2:
            overall_risk = 'MEDIUM'
        else:
            overall_risk = 'LOW'
        
        # Predicted liquidation price
        predicted_liq_price = self._predict_realistic_liquidation_price(symbol, cluster_analysis, current_price)
        
        return {
            'risk_score': risk_score,
            'overall_risk': overall_risk,
            'immediate_risk': immediate_risk,
            'risk_factors': risk_factors,
            'predicted_liq_price': predicted_liq_price,
            'recommendation': self._get_risk_recommendation(overall_risk, immediate_risk),
            'confidence': min(95, max(50, risk_score * 12))
        }

    def _detect_realistic_patterns(self, symbol: str, cluster_analysis: Dict) -> List[str]:
        """GERÇEKÇİ PATTERN TESPİTİ"""
        patterns = []
        
        # Yakın liquidation pattern - DAHA HASSAS
        if cluster_analysis['nearest_distance_percent'] < 1.0:
            patterns.append("NEAR_LIQUIDATION_ZONE")
        elif cluster_analysis['nearest_distance_percent'] < 2.0:
            patterns.append("CLOSE_LIQUIDATION_ZONE")
        
        # Yoğun cluster pattern
        long_density = cluster_analysis['long_cluster_density']['density']
        short_density = cluster_analysis['short_cluster_density']['density']
        
        if long_density == 'HIGH' and short_density == 'HIGH':
            patterns.append("DUAL_CLUSTER_DENSITY")
        elif long_density == 'HIGH':
            patterns.append("LONG_CLUSTER_DENSITY")
        elif short_density == 'HIGH':
            patterns.append("SHORT_CLUSTER_DENSITY")
        
        # High volatility pattern
        market_cond = self.market_conditions.get(symbol)
        if market_cond and market_cond.volatility_24h > 5.0:
            patterns.append("HIGH_VOLATILITY_ENVIRONMENT")
        
        return patterns

    def _predict_realistic_liquidation_price(self, symbol: str, cluster_analysis: Dict, current_price: float) -> float:
        """GERÇEKÇİ LIQUIDATION PRICE TAHMİNİ"""
        nearest_side = cluster_analysis['nearest_liquidation']
        nearest_distance = cluster_analysis['nearest_distance_percent']
        
        if nearest_side == 'LONG':
            return current_price * (1 - nearest_distance / 100)
        else:
            return current_price * (1 + nearest_distance / 100)

    def _get_risk_recommendation(self, risk_level: str, immediate_risk: bool) -> str:
        """Risk seviyesine göre detaylı öneri"""
        recommendations = {
            'EXTREME': '🚨🚨 AŞIRI RİSK - Tüm pozisyonları kapatın, işlem yapmayın!',
            'HIGH': '🚨 YÜKSEK RİSK - Pozisyon açmaktan kaçının, stop-loss kontrolü yapın',
            'MEDIUM': '⚠️ ORTA RİSK - Dikkatli olun, küçük pozisyonlar, kesin stop-loss',
            'LOW': '🔶 DÜŞÜK RİSK - Normal işlem koşulları, stop-loss kullanın'
        }
        
        base_recommendation = recommendations.get(risk_level, 'Belirsiz risk seviyesi')
        
        if immediate_risk:
            return base_recommendation + " - ⚡ ACİL DURUM"
        
        return base_recommendation

    def _assess_data_quality(self, symbol: str) -> Dict:
        """Veri kalitesi değerlendirmesi"""
        if symbol not in self.price_history:
            return {'quality': 'LOW', 'data_points': 0, 'time_coverage': 0}
        
        data_points = len(self.price_history[symbol])
        current_time = time.time()
        time_coverage = 0
        
        if data_points > 0:
            oldest_data = min(data['timestamp'] for data in self.price_history[symbol])
            time_coverage = current_time - oldest_data
        
        if data_points >= 15 and time_coverage >= 180:
            quality = 'HIGH'
        elif data_points >= 8 and time_coverage >= 60:
            quality = 'MEDIUM'
        else:
            quality = 'LOW'
        
        return {
            'quality': quality,
            'data_points': data_points,
            'time_coverage_minutes': round(time_coverage / 60, 1),
            'sufficient_for_analysis': quality in ['MEDIUM', 'HIGH']
        }

    def _log_detection_result(self, symbol: str, result: Dict):
        """Detection sonucunu logla"""
        risk_level = result['risk_assessment']['overall_risk']
        patterns = result['patterns']
        distance = result['cluster_analysis']['nearest_distance_percent']
        
        self.logger.info(
            f"🔍 {symbol} | Risk: {risk_level} | "
            f"Distance: {distance}% | "
            f"Patterns: {patterns}"
        )

    def _get_default_result(self, symbol: str, current_price: float) -> Dict:
        """Default result for invalid input"""
        return {
            'symbol': symbol,
            'current_price': current_price,
            'timestamp': time.time(),
            'liquidation_levels': {},
            'cluster_analysis': {},
            'risk_assessment': {
                'risk_score': 0,
                'overall_risk': 'UNKNOWN',
                'immediate_risk': False,
                'risk_factors': ['INSUFFICIENT_DATA'],
                'predicted_liq_price': 0,
                'recommendation': 'Veri yetersiz - analiz yapılamadı',
                'confidence': 0
            },
            'patterns': [],
            'high_risk_signal': False,
            'immediate_liq_risk': False,
            'processing_time': 0,
            'data_quality': {'quality': 'LOW', 'sufficient_for_analysis': False}
        }

    def _get_error_result(self, symbol: str, current_price: float, error_msg: str) -> Dict:
        """Error result"""
        result = self._get_default_result(symbol, current_price)
        result['error'] = error_msg
        result['risk_assessment']['risk_factors'].append(f'ERROR: {error_msg}')
        return result

    def get_summary(self, detection_results: Dict) -> Dict:
        """Tüm detection sonuçları için detaylı özet"""
        if not detection_results:
            return {
                'total_symbols': 0,
                'high_risk_signals': 0,
                'extreme_risk_signals': 0,
                'risk_distribution': {},
                'timestamp': time.time()
            }
        
        risk_distribution = {
            'EXTREME': 0,
            'HIGH': 0,
            'MEDIUM': 0,
            'LOW': 0,
            'UNKNOWN': 0
        }
        
        high_risk_count = 0
        extreme_risk_count = 0
        
        for symbol, result in detection_results.items():
            if isinstance(result, dict):
                risk_level = result.get('risk_assessment', {}).get('overall_risk', 'UNKNOWN')
                risk_distribution[risk_level] += 1
                
                if risk_level in ['HIGH', 'EXTREME']:
                    high_risk_count += 1
                if risk_level == 'EXTREME':
                    extreme_risk_count += 1
        
        return {
            'total_symbols': len(detection_results),
            'high_risk_signals': high_risk_count,
            'extreme_risk_signals': extreme_risk_count,
            'risk_distribution': risk_distribution,
            'timestamp': time.time()
        }

    def clear_history(self, symbol: str = None):
        """Veri geçmişini temizle"""
        if symbol:
            if symbol in self.price_history:
                del self.price_history[symbol]
            if symbol in self.market_conditions:
                del self.market_conditions[symbol]
        else:
            self.price_history.clear()
            self.market_conditions.clear()

def create_liquidation_detector() -> LiquidationDetector:
    """Factory function for LiquidationDetector"""
    return LiquidationDetector(
        volatility_threshold=1.0,
        cluster_range=0.03,
        high_risk_threshold=1.0,
        volume_spike_threshold=2.0,
        time_window=60
    )