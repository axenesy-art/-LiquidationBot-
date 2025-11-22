# correlation_analyzer.py
import logging
import numpy as np
import pandas as pd
from collections import defaultdict, deque
from datetime import datetime, timedelta
import statistics
from typing import Dict, List, Tuple, Optional

class CorrelationAnalyzer:
    """
    CORRELATION ANALYSIS MODÜLÜ
    Coinler arası ilişki ve bağımlılık analizi
    """
    
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger('CorrelationAnalyzer')
        
        # Data storage
        self.price_history = defaultdict(lambda: deque(maxlen=100))  # Son 100 fiyat
        self.volume_history = defaultdict(lambda: deque(maxlen=50))   # Son 50 volume
        self.liquidation_history = defaultdict(lambda: deque(maxlen=30))  # Son 30 liquidation
        self.risk_history = defaultdict(lambda: deque(maxlen=50))     # Son 50 risk score
        
        # Correlation thresholds
        self.high_correlation_threshold = 0.7
        self.medium_correlation_threshold = 0.5
        self.low_correlation_threshold = 0.3
        
        # Market segments (gruplandırma)
        self.market_segments = {
            'LAYER1': ['ETHUSDT', 'ADAUSDT', 'SOLUSDT', 'AVAXUSDT', 'DOTUSDT'],
            'DEFI': ['UNIUSDT', 'LINKUSDT', 'AAVEUSDT', 'MKRUSDT', 'COMPUSDT'],
            'MEME': ['DOGEUSDT', 'SHIBUSDT', 'PEPEUSDT', 'FLOKIUSDT', 'BONKUSDT'],
            'AI': ['AGIXUSDT', 'FETUSDT', 'OCEANUSDT', 'RNDRUSDT', 'TAOUSDT'],
            'GAMING': ['SANDUSDT', 'MANAUSDT', 'GALAUSDT', 'ENJUSDT', 'AXSUSDT']
        }
        
        self.btc_symbol = 'BTCUSDT'  # Market lideri
        
        self.logger.info("🔗 Correlation Analyzer initialized")

    def update_market_data(self, symbol: str, price: float, volume: float, 
                          liquidation_data: Dict = None, risk_score: float = 0):
        """Market data güncelleme"""
        timestamp = datetime.now()
        
        # Price data
        self.price_history[symbol].append((price, timestamp))
        
        # Volume data  
        self.volume_history[symbol].append((volume, timestamp))
        
        # Liquidation data
        if liquidation_data:
            liq_size = liquidation_data.get('estimated_size', 0)
            self.liquidation_history[symbol].append((liq_size, timestamp))
        
        # Risk data
        self.risk_history[symbol].append((risk_score, timestamp))

    def calculate_price_correlation(self, symbol1: str, symbol2: str, 
                                  lookback_period: int = 50) -> Optional[float]:
        """İki coin arası price correlation hesapla"""
        try:
            prices1 = [p[0] for p in list(self.price_history[symbol1])[-lookback_period:]]
            prices2 = [p[0] for p in list(self.price_history[symbol2])[-lookback_period:]]
            
            # Minimum data kontrolü
            min_data_points = 10
            if len(prices1) < min_data_points or len(prices2) < min_data_points:
                return None
            
            # Price returns hesapla
            returns1 = self._calculate_returns(prices1)
            returns2 = self._calculate_returns(prices2)
            
            # Correlation hesapla
            if len(returns1) != len(returns2):
                min_len = min(len(returns1), len(returns2))
                returns1 = returns1[:min_len]
                returns2 = returns2[:min_len]
            
            if len(returns1) < 5:  # En az 5 data point
                return None
                
            correlation = np.corrcoef(returns1, returns2)[0, 1]
            
            # NaN kontrolü
            if np.isnan(correlation):
                return None
                
            return correlation
            
        except Exception as e:
            self.logger.debug(f"Price correlation error {symbol1}-{symbol2}: {e}")
            return None

    def calculate_btc_correlation(self, symbol: str) -> Dict:
        """BTC ile correlation analizi"""
        correlation = self.calculate_price_correlation(symbol, self.btc_symbol)
        
        if correlation is None:
            return {'correlation': 0, 'strength': 'UNKNOWN', 'direction': 'UNKNOWN'}
        
        strength, direction = self._interpret_correlation(correlation)
        
        return {
            'correlation': round(correlation, 3),
            'strength': strength,
            'direction': direction,
            'market_dependency': self._assess_market_dependency(correlation)
        }

    def analyze_sector_correlation(self, symbol: str) -> Dict:
        """Sektör bazlı correlation analizi"""
        sector = self._identify_sector(symbol)
        sector_correlations = {}
        
        if sector and symbol in self.market_segments[sector]:
            sector_coins = [s for s in self.market_segments[sector] if s != symbol]
            
            for sector_coin in sector_coins[:3]:  # İlk 3 coin
                corr = self.calculate_price_correlation(symbol, sector_coin, 30)
                if corr is not None:
                    sector_correlations[sector_coin] = {
                        'correlation': round(corr, 3),
                        'strength': self._interpret_correlation(corr)[0]
                    }
        
        return {
            'sector': sector,
            'sector_correlations': sector_correlations,
            'sector_strength': self._calculate_sector_strength(sector_correlations)
        }

    def analyze_liquidation_correlation(self, symbol: str, liquidation_data: Dict) -> Dict:
        """Liquidation correlation analizi"""
        try:
            current_liq_size = liquidation_data.get('estimated_size', 0)
            current_time = datetime.now()
            
            # BTC liquidation ile correlation
            btc_liquidation_corr = self._calculate_liquidation_correlation(symbol, self.btc_symbol)
            
            # Sektör liquidation correlation
            sector_liq_corr = self._calculate_sector_liquidation_correlation(symbol)
            
            # Liquidation spike detection
            liq_spike = self._detect_liquidation_spike(symbol, current_liq_size)
            
            return {
                'btc_liquidation_correlation': btc_liquidation_corr,
                'sector_liquidation_correlation': sector_liq_corr,
                'liquidation_spike': liq_spike,
                'current_liquidation_size': current_liq_size
            }
            
        except Exception as e:
            self.logger.debug(f"Liquidation correlation error {symbol}: {e}")
            return {}

    def analyze_whale_correlation(self, symbol: str, whale_data: Dict) -> Dict:
        """Whale hareketleri correlation analizi"""
        # Bu kısım whale tracker ile entegre edilecek
        return {
            'whale_movement_correlation': 'TO_BE_IMPLEMENTED',
            'whale_activity_trend': self._analyze_whale_trend(symbol, whale_data)
        }

    def calculate_risk_correlation_matrix(self, symbols: List[str]) -> Dict:
        """Risk correlation matrix hesapla"""
        try:
            risk_correlations = {}
            
            for i, sym1 in enumerate(symbols[:10]):  # İlk 10 coin
                for sym2 in symbols[i+1:11]:  # Diğer coinler
                    corr = self.calculate_risk_correlation(sym1, sym2)
                    if corr is not None:
                        key = f"{sym1}_{sym2}"
                        risk_correlations[key] = {
                            'correlation': round(corr, 3),
                            'strength': self._interpret_correlation(corr)[0],
                            'interpretation': self._interpret_risk_correlation(corr)
                        }
            
            return risk_correlations
            
        except Exception as e:
            self.logger.debug(f"Risk correlation matrix error: {e}")
            return {}

    def calculate_risk_correlation(self, symbol1: str, symbol2: str) -> Optional[float]:
        """İki coin arası risk correlation hesapla"""
        try:
            risks1 = [r[0] for r in list(self.risk_history[symbol1])[-30:]]
            risks2 = [r[0] for r in list(self.risk_history[symbol2])[-30:]]
            
            if len(risks1) < 10 or len(risks2) < 10:
                return None
                
            # Risk correlation
            if len(risks1) != len(risks2):
                min_len = min(len(risks1), len(risks2))
                risks1 = risks1[:min_len]
                risks2 = risks2[:min_len]
            
            correlation = np.corrcoef(risks1, risks2)[0, 1]
            
            return correlation if not np.isnan(correlation) else None
            
        except Exception as e:
            self.logger.debug(f"Risk correlation error {symbol1}-{symbol2}: {e}")
            return None

    def generate_correlation_insights(self, symbol: str, market_data: Dict) -> Dict:
        """Tüm correlation analizlerini birleştir"""
        insights = {
            'symbol': symbol,
            'timestamp': datetime.now(),
            'market_correlation': self.calculate_btc_correlation(symbol),
            'sector_analysis': self.analyze_sector_correlation(symbol),
            'liquidation_correlation': self.analyze_liquidation_correlation(
                symbol, market_data.get('liquidation_data', {})
            ),
            'whale_correlation': self.analyze_whale_correlation(
                symbol, market_data.get('whale_data', {})
            ),
            'overall_correlation_risk': 0
        }
        
        # Overall correlation risk score
        insights['overall_correlation_risk'] = self._calculate_correlation_risk(insights)
        
        return insights

    # HELPER METHODS
    def _calculate_returns(self, prices: List[float]) -> List[float]:
        """Price returns hesapla"""
        returns = []
        for i in range(1, len(prices)):
            if prices[i-1] != 0:
                returns.append((prices[i] - prices[i-1]) / prices[i-1])
        return returns

    def _interpret_correlation(self, correlation: float) -> Tuple[str, str]:
        """Correlation değerini yorumla"""
        abs_corr = abs(correlation)
        
        if abs_corr >= self.high_correlation_threshold:
            strength = "HIGH"
        elif abs_corr >= self.medium_correlation_threshold:
            strength = "MEDIUM" 
        elif abs_corr >= self.low_correlation_threshold:
            strength = "LOW"
        else:
            strength = "VERY_LOW"
            
        direction = "POSITIVE" if correlation > 0 else "NEGATIVE"
        
        return strength, direction

    def _identify_sector(self, symbol: str) -> Optional[str]:
        """Coin'in sektörünü belirle"""
        for sector, coins in self.market_segments.items():
            if symbol in coins:
                return sector
        return None

    def _assess_market_dependency(self, correlation: float) -> str:
        """Market bağımlılığını değerlendir"""
        abs_corr = abs(correlation)
        
        if abs_corr >= 0.8:
            return "VERY_HIGH_DEPENDENCY"
        elif abs_corr >= 0.6:
            return "HIGH_DEPENDENCY"
        elif abs_corr >= 0.4:
            return "MEDIUM_DEPENDENCY"
        elif abs_corr >= 0.2:
            return "LOW_DEPENDENCY"
        else:
            return "INDEPENDENT"

    def _calculate_sector_strength(self, sector_correlations: Dict) -> str:
        """Sektör correlation gücünü hesapla"""
        if not sector_correlations:
            return "UNKNOWN"
            
        avg_correlation = np.mean([v['correlation'] for v in sector_correlations.values()])
        abs_avg = abs(avg_correlation)
        
        if abs_avg >= 0.6:
            return "STRONG_SECTOR_CORRELATION"
        elif abs_avg >= 0.4:
            return "MODERATE_SECTOR_CORRELATION"
        elif abs_avg >= 0.2:
            return "WEAK_SECTOR_CORRELATION"
        else:
            return "NO_SECTOR_CORRELATION"

    def _calculate_liquidation_correlation(self, symbol1: str, symbol2: str) -> Dict:
        """Liquidation correlation hesapla"""
        try:
            liq1 = [l[0] for l in list(self.liquidation_history[symbol1])[-20:]]
            liq2 = [l[0] for l in list(self.liquidation_history[symbol2])[-20:]]
            
            if len(liq1) < 5 or len(liq2) < 5:
                return {'correlation': 0, 'strength': 'INSUFFICIENT_DATA'}
            
            if len(liq1) != len(liq2):
                min_len = min(len(liq1), len(liq2))
                liq1 = liq1[:min_len]
                liq2 = liq2[:min_len]
            
            correlation = np.corrcoef(liq1, liq2)[0, 1]
            
            if np.isnan(correlation):
                return {'correlation': 0, 'strength': 'UNKNOWN'}
                
            strength, direction = self._interpret_correlation(correlation)
            
            return {
                'correlation': round(correlation, 3),
                'strength': strength,
                'direction': direction
            }
            
        except Exception as e:
            return {'correlation': 0, 'strength': 'ERROR'}

    def _calculate_sector_liquidation_correlation(self, symbol: str) -> Dict:
        """Sektör liquidation correlation"""
        sector = self._identify_sector(symbol)
        if not sector:
            return {'sector_correlation': 'UNKNOWN_SECTOR'}
            
        return {'sector': sector, 'analysis': 'TO_BE_IMPLEMENTED'}

    def _detect_liquidation_spike(self, symbol: str, current_liq: float) -> Dict:
        """Liquidation spike tespiti"""
        try:
            liq_history = [l[0] for l in list(self.liquidation_history[symbol])[-10:]]
            
            if len(liq_history) < 5:
                return {'spike_detected': False, 'reason': 'INSUFFICIENT_DATA'}
            
            avg_liq = statistics.mean(liq_history[:-1])  # Sonuncu hariç
            if avg_liq == 0:
                return {'spike_detected': False, 'reason': 'ZERO_AVERAGE'}
            
            spike_ratio = current_liq / avg_liq
            
            return {
                'spike_detected': spike_ratio > 2.0,
                'spike_ratio': round(spike_ratio, 2),
                'current_vs_average': f"{current_liq:.0f} vs {avg_liq:.0f}",
                'threshold_exceeded': spike_ratio > 2.0
            }
            
        except Exception as e:
            return {'spike_detected': False, 'reason': f'ERROR: {str(e)}'}

    def _analyze_whale_trend(self, symbol: str, whale_data: Dict) -> str:
        """Whale trend analizi"""
        # Whale tracker entegrasyonu sonra yapılacak
        return "WHALE_ANALYSIS_PENDING"

    def _calculate_correlation_risk(self, insights: Dict) -> float:
        """Genel correlation risk skoru hesapla"""
        risk_score = 0.5  # Default
        
        try:
            # BTC correlation risk
            btc_corr = insights['market_correlation'].get('correlation', 0)
            btc_risk = abs(btc_corr) * 0.3  # Yüksek correlation = yüksek risk
            
            # Sector correlation risk
            sector_strength = insights['sector_analysis'].get('sector_strength', 'UNKNOWN')
            sector_risk_map = {
                'STRONG_SECTOR_CORRELATION': 0.3,
                'MODERATE_SECTOR_CORRELATION': 0.2, 
                'WEAK_SECTOR_CORRELATION': 0.1,
                'NO_SECTOR_CORRELATION': 0.0,
                'UNKNOWN': 0.1
            }
            sector_risk = sector_risk_map.get(sector_strength, 0.1)
            
            # Liquidation spike risk
            liq_spike = insights['liquidation_correlation'].get('liquidation_spike', {})
            if liq_spike.get('spike_detected', False):
                spike_risk = 0.2
            else:
                spike_risk = 0.0
            
            risk_score = min(btc_risk + sector_risk + spike_risk, 1.0)
            
        except Exception as e:
            self.logger.debug(f"Correlation risk calculation error: {e}")
            
        return risk_score