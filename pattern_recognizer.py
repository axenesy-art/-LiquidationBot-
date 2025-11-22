# pattern_recognizer.py
import logging
import numpy as np
from collections import defaultdict, deque
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from enum import Enum

class PatternType(Enum):
    """Pattern tipleri"""
    LIQUIDATION_CASCADE = "LIQUIDATION_CASCADE"
    WHALE_ACCUMULATION = "WHALE_ACCUMULATION" 
    WHALE_DISTRIBUTION = "WHALE_DISTRIBUTION"
    ORDER_BOOK_TRAP = "ORDER_BOOK_TRAP"
    SUPPORT_BREAK = "SUPPORT_BREAK"
    RESISTANCE_BREAK = "RESISTANCE_BREAK"
    VOLUME_SPIKE = "VOLUME_SPIKE"
    PRICE_SQUEEZE = "PRICE_SQUEEZE"
    TREND_REVERSAL = "TREND_REVERSAL"
    MOMENTUM_SHIFT = "MOMENTUM_SHIFT"

class PatternStrength(Enum):
    """Pattern güç seviyeleri"""
    WEAK = "WEAK"
    MODERATE = "MODERATE" 
    STRONG = "STRONG"
    VERY_STRONG = "VERY_STRONG"

class PatternRecognizer:
    """
    PATTERN RECOGNITION MODÜLÜ
    Çoklu timeframe ve çoklu data source pattern tespiti
    """
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger('PatternRecognizer')
        
        # Data storage
        self.price_data = defaultdict(lambda: deque(maxlen=200))  # Son 200 fiyat
        self.volume_data = defaultdict(lambda: deque(maxlen=100))  # Son 100 volume
        self.liquidation_data = defaultdict(lambda: deque(maxlen=50))  # Son 50 liquidation
        self.order_book_data = defaultdict(lambda: deque(maxlen=30))  # Son 30 order book
        
        # Pattern thresholds
        self.pattern_thresholds = {
            'volume_spike_ratio': 2.5,
            'liquidation_cluster_size': 3,
            'whale_accumulation_ratio': 2.0,
            'support_resistance_touch': 3,
            'momentum_threshold': 0.02
        }
        
        # Pattern history
        self.detected_patterns = defaultdict(list)
        self.pattern_confidence = defaultdict(float)
        
        self.logger.info("🎯 Pattern Recognizer initialized")

    def update_market_data(self, symbol: str, market_data: Dict):
        """Market data güncelleme"""
        try:
            timestamp = datetime.now()
            
            # Price data
            if 'price' in market_data:
                self.price_data[symbol].append((market_data['price'], timestamp))
            
            # Volume data
            if 'volume' in market_data:
                self.volume_data[symbol].append((market_data['volume'], timestamp))
            
            # Liquidation data
            if 'liquidation_data' in market_data:
                liq_size = market_data['liquidation_data'].get('estimated_size', 0)
                self.liquidation_data[symbol].append((liq_size, timestamp))
            
            # Order book data
            if 'order_book' in market_data:
                self.order_book_data[symbol].append((market_data['order_book'], timestamp))
                
        except Exception as e:
            self.logger.debug(f"Pattern data update error {symbol}: {e}")

    def analyze_patterns(self, symbol: str, current_data: Dict) -> Dict:
        """Tüm pattern analizlerini çalıştır"""
        try:
            patterns = {}
            
            # 1. Liquidation Pattern Analysis
            liquidation_patterns = self._analyze_liquidation_patterns(symbol, current_data)
            patterns.update(liquidation_patterns)
            
            # 2. Order Book Pattern Analysis  
            order_book_patterns = self._analyze_order_book_patterns(symbol, current_data)
            patterns.update(order_book_patterns)
            
            # 3. Price Action Pattern Analysis
            price_patterns = self._analyze_price_action_patterns(symbol, current_data)
            patterns.update(price_patterns)
            
            # 4. Whale Behavior Pattern Analysis
            whale_patterns = self._analyze_whale_behavior_patterns(symbol, current_data)
            patterns.update(whale_patterns)
            
            # 5. Combined Pattern Analysis
            combined_patterns = self._analyze_combined_patterns(patterns)
            patterns['combined_analysis'] = combined_patterns
            
            # Pattern confidence scoring
            patterns['pattern_confidence'] = self._calculate_pattern_confidence(patterns)
            patterns['dominant_pattern'] = self._identify_dominant_pattern(patterns)
            
            # Clean old patterns
            self._clean_old_patterns(symbol)
            
            return patterns
            
        except Exception as e:
            self.logger.error(f"Pattern analysis error {symbol}: {e}")
            return {'error': str(e)}

    def _analyze_liquidation_patterns(self, symbol: str, current_data: Dict) -> Dict:
        """Liquidation pattern analizi"""
        patterns = {}
        
        try:
            liquidation_history = list(self.liquidation_data[symbol])
            
            if len(liquidation_history) < 10:
                return patterns
            
            # Liquidation cascade pattern
            cascade_pattern = self._detect_liquidation_cascade(symbol, liquidation_history)
            if cascade_pattern:
                patterns['liquidation_cascade'] = cascade_pattern
            
            # Liquidation cluster pattern
            cluster_pattern = self._detect_liquidation_cluster(symbol, liquidation_history)
            if cluster_pattern:
                patterns['liquidation_cluster'] = cluster_pattern
            
            # Liquidation spike pattern
            spike_pattern = self._detect_liquidation_spike(symbol, current_data)
            if spike_pattern:
                patterns['liquidation_spike'] = spike_pattern
                
        except Exception as e:
            self.logger.debug(f"Liquidation pattern error {symbol}: {e}")
        
        return patterns

    def _detect_liquidation_cascade(self, symbol: str, liquidation_history: List) -> Optional[Dict]:
        """Liquidation cascade pattern tespiti"""
        try:
            if len(liquidation_history) < 15:
                return None
            
            recent_liquidations = [liq[0] for liq in liquidation_history[-10:]]
            
            # Artan liquidation trend kontrolü
            increasing_trend = all(
                recent_liquidations[i] <= recent_liquidations[i+1] 
                for i in range(len(recent_liquidations)-1)
            )
            
            if increasing_trend and recent_liquidations[-1] > np.mean(recent_liquidations) * 1.5:
                return {
                    'type': PatternType.LIQUIDATION_CASCADE,
                    'strength': PatternStrength.STRONG,
                    'confidence': 0.8,
                    'description': 'Artan liquidation cascade tespit edildi',
                    'trend_duration': f'{len(recent_liquidations)} period',
                    'current_size': recent_liquidations[-1]
                }
                
        except Exception as e:
            self.logger.debug(f"Cascade detection error {symbol}: {e}")
        
        return None

    def _detect_liquidation_cluster(self, symbol: str, liquidation_history: List) -> Optional[Dict]:
        """Liquidation cluster pattern tespiti"""
        try:
            if len(liquidation_history) < 20:
                return None
            
            liquidation_sizes = [liq[0] for liq in liquidation_history]
            avg_liq = np.mean(liquidation_sizes)
            std_liq = np.std(liquidation_sizes)
            
            # Büyük liquidation cluster'ları tespit et
            large_liquidations = [liq for liq in liquidation_sizes if liq > avg_liq + std_liq]
            
            if len(large_liquidations) >= self.pattern_thresholds['liquidation_cluster_size']:
                return {
                    'type': PatternType.LIQUIDATION_CASCADE,
                    'strength': PatternStrength.MODERATE,
                    'confidence': 0.7,
                    'description': 'Liquidation cluster tespit edildi',
                    'cluster_size': len(large_liquidations),
                    'avg_cluster_size': np.mean(large_liquidations)
                }
                
        except Exception as e:
            self.logger.debug(f"Cluster detection error {symbol}: {e}")
        
        return None

    def _detect_liquidation_spike(self, symbol: str, current_data: Dict) -> Optional[Dict]:
        """Liquidation spike pattern tespiti"""
        try:
            current_liq = current_data.get('liquidation_data', {}).get('estimated_size', 0)
            liquidation_history = list(self.liquidation_data[symbol])
            
            if len(liquidation_history) < 5:
                return None
            
            historical_liq = [liq[0] for liq in liquidation_history[:-1]]  # Sonuncu hariç
            
            if historical_liq:
                avg_historical = np.mean(historical_liq)
                
                if avg_historical > 0 and current_liq > avg_historical * 3:
                    return {
                        'type': PatternType.VOLUME_SPIKE,
                        'strength': PatternStrength.STRONG,
                        'confidence': 0.85,
                        'description': 'Liquidation spike tespit edildi',
                        'spike_ratio': current_liq / avg_historical,
                        'current_vs_avg': f'{current_liq:.0f} vs {avg_historical:.0f}'
                    }
                    
        except Exception as e:
            self.logger.debug(f"Spike detection error {symbol}: {e}")
        
        return None

    def _analyze_order_book_patterns(self, symbol: str, current_data: Dict) -> Dict:
        """Order book pattern analizi"""
        patterns = {}
        
        try:
            order_book_history = list(self.order_book_data[symbol])
            
            if len(order_book_history) < 10:
                return patterns
            
            current_ob = current_data.get('order_book', {})
            
            # Order book trap pattern
            trap_pattern = self._detect_order_book_trap(symbol, current_ob, order_book_history)
            if trap_pattern:
                patterns['order_book_trap'] = trap_pattern
            
            # Support/Resistance pattern
            sr_pattern = self._detect_support_resistance(symbol, order_book_history)
            if sr_pattern:
                patterns['support_resistance'] = sr_pattern
                
        except Exception as e:
            self.logger.debug(f"Order book pattern error {symbol}: {e}")
        
        return patterns

    def _detect_order_book_trap(self, symbol: str, current_ob: Dict, ob_history: List) -> Optional[Dict]:
        """Order book trap pattern tespiti"""
        try:
            if not current_ob:
                return None
            
            bids = current_ob.get('bids', [])
            asks = current_ob.get('asks', [])
            
            if not bids or not asks:
                return None
            
            # Large bid wall with small asks (bull trap)
            bid_volume = sum(float(bid[1]) for bid in bids[:5])
            ask_volume = sum(float(ask[1]) for ask in asks[:5])
            
            if bid_volume > ask_volume * 3:
                return {
                    'type': PatternType.ORDER_BOOK_TRAP,
                    'subtype': 'BULL_TRAP',
                    'strength': PatternStrength.MODERATE,
                    'confidence': 0.7,
                    'description': 'Bull trap pattern tespit edildi',
                    'bid_ask_ratio': bid_volume / ask_volume,
                    'signal': 'CAUTION_LONG'
                }
            
            # Large ask wall with small bids (bear trap)  
            elif ask_volume > bid_volume * 3:
                return {
                    'type': PatternType.ORDER_BOOK_TRAP,
                    'subtype': 'BEAR_TRAP',
                    'strength': PatternStrength.MODERATE,
                    'confidence': 0.7,
                    'description': 'Bear trap pattern tespit edildi',
                    'bid_ask_ratio': bid_volume / ask_volume,
                    'signal': 'CAUTION_SHORT'
                }
                
        except Exception as e:
            self.logger.debug(f"Order book trap error {symbol}: {e}")
        
        return None

    def _detect_support_resistance(self, symbol: str, ob_history: List) -> Optional[Dict]:
        """Support/Resistance pattern tespiti"""
        try:
            if len(ob_history) < 15:
                return None
            
            # Son 15 order book'tan price level'ları topla
            price_levels = []
            
            for ob in ob_history[-15:]:
                bids = ob[0].get('bids', [])
                asks = ob[0].get('asks', [])
                
                # Önemli bid/ask level'ları
                significant_bids = [float(bid[0]) for bid in bids[:3] if float(bid[1]) > 1000]
                significant_asks = [float(ask[0]) for ask in asks[:3] if float(ask[1]) > 1000]
                
                price_levels.extend(significant_bids)
                price_levels.extend(significant_asks)
            
            # Sık tekrarlanan price level'ları bul
            from collections import Counter
            level_counts = Counter(price_levels)
            common_levels = [level for level, count in level_counts.items() 
                           if count >= self.pattern_thresholds['support_resistance_touch']]
            
            if common_levels:
                return {
                    'type': PatternType.SUPPORT_BREAK,
                    'strength': PatternStrength.MODERATE,
                    'confidence': 0.6,
                    'description': 'Support/Resistance level tespit edildi',
                    'key_levels': sorted(common_levels)[:5],  # İlk 5 önemli level
                    'level_count': len(common_levels)
                }
                
        except Exception as e:
            self.logger.debug(f"Support resistance error {symbol}: {e}")
        
        return None

    def _analyze_price_action_patterns(self, symbol: str, current_data: Dict) -> Dict:
        """Price action pattern analizi"""
        patterns = {}
        
        try:
            price_history = list(self.price_data[symbol])
            
            if len(price_history) < 50:
                return patterns
            
            prices = [price[0] for price in price_history]
            current_price = current_data.get('price', 0)
            
            # Trend reversal pattern
            reversal_pattern = self._detect_trend_reversal(symbol, prices, current_price)
            if reversal_pattern:
                patterns['trend_reversal'] = reversal_pattern
            
            # Momentum shift pattern
            momentum_pattern = self._detect_momentum_shift(symbol, prices)
            if momentum_pattern:
                patterns['momentum_shift'] = momentum_pattern
                
        except Exception as e:
            self.logger.debug(f"Price action pattern error {symbol}: {e}")
        
        return patterns

    def _detect_trend_reversal(self, symbol: str, prices: List[float], current_price: float) -> Optional[Dict]:
        """Trend reversal pattern tespiti"""
        try:
            if len(prices) < 30:
                return None
            
            # Kısa ve uzun vadeli moving average'lar
            short_ma = np.mean(prices[-10:])
            long_ma = np.mean(prices[-30:])
            
            # Önceki trend
            prev_short_ma = np.mean(prices[-11:-1])
            prev_long_ma = np.mean(prices[-31:-1])
            
            # Trend reversal kontrolü
            was_uptrend = prev_short_ma > prev_long_ma
            is_downtrend = short_ma < long_ma
            
            was_downtrend = prev_short_ma < prev_long_ma  
            is_uptrend = short_ma > long_ma
            
            if (was_uptrend and is_downtrend) or (was_downtrend and is_uptrend):
                pattern_type = PatternType.TREND_REVERSAL
                strength = PatternStrength.STRONG
                
                return {
                    'type': pattern_type,
                    'strength': strength,
                    'confidence': 0.75,
                    'description': f'Trend reversal tespit edildi',
                    'previous_trend': 'UPTREND' if was_uptrend else 'DOWNTREND',
                    'current_trend': 'UPTREND' if is_uptrend else 'DOWNTREND',
                    'signal': 'REVERSAL_ALERT'
                }
                
        except Exception as e:
            self.logger.debug(f"Trend reversal error {symbol}: {e}")
        
        return None

    def _detect_momentum_shift(self, symbol: str, prices: List[float]) -> Optional[Dict]:
        """Momentum shift pattern tespiti"""
        try:
            if len(prices) < 20:
                return None
            
            # Price momentum hesapla
            recent_prices = prices[-10:]
            previous_prices = prices[-20:-10]
            
            if not previous_prices:
                return None
            
            recent_momentum = (recent_prices[-1] - recent_prices[0]) / recent_prices[0]
            previous_momentum = (previous_prices[-1] - previous_prices[0]) / previous_prices[0]
            
            # Momentum değişimi
            momentum_change = abs(recent_momentum - previous_momentum)
            
            if momentum_change > self.pattern_thresholds['momentum_threshold']:
                direction = "ACCELERATING" if recent_momentum > previous_momentum else "DECELERATING"
                
                return {
                    'type': PatternType.MOMENTUM_SHIFT,
                    'strength': PatternStrength.MODERATE,
                    'confidence': 0.65,
                    'description': f'Momentum shift tespit edildi',
                    'momentum_change': momentum_change,
                    'direction': direction,
                    'signal': 'MOMENTUM_ALERT'
                }
                
        except Exception as e:
            self.logger.debug(f"Momentum shift error {symbol}: {e}")
        
        return None

    def _analyze_whale_behavior_patterns(self, symbol: str, current_data: Dict) -> Dict:
        """Whale behavior pattern analizi"""
        patterns = {}
        
        try:
            # Whale data'sı anomaly detection'dan gelecek
            whale_data = current_data.get('whale_data', {})
            
            if not whale_data:
                return patterns
            
            # Whale accumulation pattern
            accumulation_pattern = self._detect_whale_accumulation(symbol, whale_data)
            if accumulation_pattern:
                patterns['whale_accumulation'] = accumulation_pattern
            
            # Whale distribution pattern  
            distribution_pattern = self._detect_whale_distribution(symbol, whale_data)
            if distribution_pattern:
                patterns['whale_distribution'] = distribution_pattern
                
        except Exception as e:
            self.logger.debug(f"Whale pattern error {symbol}: {e}")
        
        return patterns

    def _detect_whale_accumulation(self, symbol: str, whale_data: Dict) -> Optional[Dict]:
        """Whale accumulation pattern tespiti"""
        try:
            # Büyük bid cluster'ları ve whale alert'leri kontrol et
            if 'alert_type' in whale_data and whale_data.get('alert_type') == 'WHALE_ACCUMULATION':
                return {
                    'type': PatternType.WHALE_ACCUMULATION,
                    'strength': PatternStrength.STRONG,
                    'confidence': 0.8,
                    'description': 'Whale accumulation pattern tespit edildi',
                    'size': whale_data.get('size', 0),
                    'signal': 'BULLISH_WHALE'
                }
                
        except Exception as e:
            self.logger.debug(f"Whale accumulation error {symbol}: {e}")
        
        return None

    def _detect_whale_distribution(self, symbol: str, whale_data: Dict) -> Optional[Dict]:
        """Whale distribution pattern tespiti"""
        try:
            # Büyük ask cluster'ları ve whale alert'leri kontrol et
            if 'alert_type' in whale_data and whale_data.get('alert_type') == 'WHALE_DISTRIBUTION':
                return {
                    'type': PatternType.WHALE_DISTRIBUTION,
                    'strength': PatternStrength.STRONG,
                    'confidence': 0.8,
                    'description': 'Whale distribution pattern tespit edildi',
                    'size': whale_data.get('size', 0),
                    'signal': 'BEARISH_WHALE'
                }
                
        except Exception as e:
            self.logger.debug(f"Whale distribution error {symbol}: {e}")
        
        return None

    def _analyze_combined_patterns(self, patterns: Dict) -> Dict:
        """Kombine pattern analizi"""
        combined = {
            'total_patterns': len(patterns),
            'strong_patterns': 0,
            'bullish_signals': 0,
            'bearish_signals': 0,
            'combined_signal': 'NEUTRAL'
        }
        
        try:
            for pattern_name, pattern_data in patterns.items():
                if pattern_name == 'combined_analysis':
                    continue
                    
                # Pattern strength count
                if pattern_data.get('strength') in [PatternStrength.STRONG, PatternStrength.VERY_STRONG]:
                    combined['strong_patterns'] += 1
                
                # Signal direction
                signal = pattern_data.get('signal', '')
                if 'BULL' in signal or 'LONG' in signal:
                    combined['bullish_signals'] += 1
                elif 'BEAR' in signal or 'SHORT' in signal:
                    combined['bearish_signals'] += 1
            
            # Combined signal
            if combined['bullish_signals'] > combined['bearish_signals']:
                combined['combined_signal'] = 'BULLISH'
            elif combined['bearish_signals'] > combined['bullish_signals']:
                combined['combined_signal'] = 'BEARISH'
            else:
                combined['combined_signal'] = 'NEUTRAL'
                
        except Exception as e:
            self.logger.debug(f"Combined pattern error: {e}")
        
        return combined

    def _calculate_pattern_confidence(self, patterns: Dict) -> float:
        """Pattern confidence skoru hesapla"""
        try:
            if not patterns:
                return 0.0
            
            total_confidence = 0
            pattern_count = 0
            
            for pattern_name, pattern_data in patterns.items():
                if pattern_name != 'combined_analysis':
                    confidence = pattern_data.get('confidence', 0)
                    total_confidence += confidence
                    pattern_count += 1
            
            return total_confidence / pattern_count if pattern_count > 0 else 0.0
            
        except Exception as e:
            self.logger.debug(f"Confidence calculation error: {e}")
            return 0.0

    def _identify_dominant_pattern(self, patterns: Dict) -> Optional[Dict]:
        """Dominant pattern'ı belirle"""
        try:
            if not patterns:
                return None
            
            dominant_pattern = None
            highest_confidence = 0
            
            for pattern_name, pattern_data in patterns.items():
                if pattern_name == 'combined_analysis':
                    continue
                    
                confidence = pattern_data.get('confidence', 0)
                if confidence > highest_confidence:
                    highest_confidence = confidence
                    dominant_pattern = {
                        'name': pattern_name,
                        'type': pattern_data.get('type'),
                        'confidence': confidence,
                        'strength': pattern_data.get('strength'),
                        'signal': pattern_data.get('signal', '')
                    }
            
            return dominant_pattern
            
        except Exception as e:
            self.logger.debug(f"Dominant pattern error: {e}")
            return None

    def _clean_old_patterns(self, symbol: str):
        """Eski pattern'leri temizle"""
        try:
            cutoff_time = datetime.now() - timedelta(hours=24)
            
            # Price data temizleme
            self.price_data[symbol] = deque(
                [p for p in self.price_data[symbol] if p[1] > cutoff_time],
                maxlen=200
            )
            
            # Pattern history temizleme
            self.detected_patterns[symbol] = [
                p for p in self.detected_patterns[symbol] 
                if p.get('timestamp', datetime.now()) > cutoff_time
            ]
            
        except Exception as e:
            self.logger.debug(f"Clean patterns error {symbol}: {e}")