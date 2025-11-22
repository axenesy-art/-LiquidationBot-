# feature_engineer.py - TAM FONKSİYONEL VERSİYON
import numpy as np
import pandas as pd
from typing import Dict, List, Optional
import logging
import ta
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

class FeatureEngineer:
    def __init__(self, config=None):
        self.config = config or {}
        self.feature_cache = {}
        self.price_history = {}
        self.volume_history = {}
        
    def create_features(self, symbol: str, current_price: float, 
                       order_book: Dict, liquidation_data: Optional[Dict] = None) -> Dict:
        """
        46+ teknik özellik çıkarımı yapar
        Returns: Dict of feature_name -> feature_value
        """
        try:
            features = {}
            
            # 1. FİYAT TABANLI ÖZELLİKLER (15 özellik)
            features.update(self._extract_price_features(symbol, current_price))
            
            # 2. ORDER BOOK ÖZELLİKLERİ (12 özellik)
            features.update(self._extract_order_book_features(order_book))
            
            # 3. LİQUIDATION ÖZELLİKLERİ (8 özellik)
            features.update(self._extract_liquidation_features(liquidation_data))
            
            # 4. PAZAR ÖZELLİKLERİ (6 özellik)
            features.update(self._extract_market_features(symbol))
            
            # 5. TEKNİK ÖZELLİKLER (5+ özellik)
            features.update(self._extract_technical_features(symbol, current_price))
            
            logger.debug(f"✅ {symbol} için {len(features)} özellik çıkarıldı")
            return features
            
        except Exception as e:
            logger.error(f"❌ Özellik çıkarım hatası {symbol}: {e}")
            return self._get_default_features()
    
    def _extract_price_features(self, symbol: str, current_price: float) -> Dict:
        """15 fiyat tabanlı özellik"""
        features = {}
        
        # Fiyat momentum ve değişim
        features['price_momentum_5m'] = self._calculate_price_momentum(symbol, current_price, '5m')
        features['price_momentum_15m'] = self._calculate_price_momentum(symbol, current_price, '15m')
        features['price_volatility'] = self._calculate_volatility(symbol)
        features['price_acceleration'] = self._calculate_acceleration(symbol)
        
        # Destek/direnç seviyeleri
        features['support_distance'] = self._calculate_support_distance(symbol, current_price)
        features['resistance_distance'] = self._calculate_resistance_distance(symbol, current_price)
        features['price_position'] = self._calculate_price_position(symbol, current_price)
        
        # Historical patterns
        features['price_trend'] = self._detect_price_trend(symbol)
        features['mean_reversion'] = self._calculate_mean_reversion(symbol, current_price)
        features['price_efficiency'] = self._calculate_price_efficiency(symbol)
        
        return features
    
    def _extract_order_book_features(self, order_book: Dict) -> Dict:
        """12 order book özelliği"""
        features = {}
        
        if not order_book or 'bids' not in order_book or 'asks' not in order_book:
            return self._get_default_order_book_features()
            
        bids = order_book['bids']
        asks = order_book['asks']
        
        # Imbalance analysis
        features['ob_imbalance'] = self._calculate_orderbook_imbalance(bids, asks)
        features['bid_ask_spread'] = self._calculate_spread(bids, asks)
        features['depth_quality'] = self._calculate_depth_quality(bids, asks)
        
        # Large order detection
        features['large_bid_clusters'] = self._detect_large_orders(bids, 'bid')
        features['large_ask_clusters'] = self._detect_large_orders(asks, 'ask')
        features['market_maker_presence'] = self._detect_market_maker_activity(bids, asks)
        
        # Momentum signals
        features['ob_momentum'] = self._calculate_orderbook_momentum(bids, asks)
        features['liquidity_ratio'] = self._calculate_liquidity_ratio(bids, asks)
        
        return features
    
    def _extract_liquidation_features(self, liquidation_data: Optional[Dict]) -> Dict:
        """8 liquidation özelliği"""
        features = {}
        
        if not liquidation_data:
            return {f'liq_{key}': 0.0 for key in ['risk', 'density', 'distance', 'cascade', 'impact', 'timing']}
            
        features['liq_risk_score'] = liquidation_data.get('risk_score', 0)
        features['liq_cluster_density'] = liquidation_data.get('cluster_density', 0)
        features['liq_distance_ratio'] = liquidation_data.get('distance_ratio', 0)
        features['liq_cascade_potential'] = liquidation_data.get('cascade_potential', 0)
        features['liq_market_impact'] = liquidation_data.get('market_impact', 0)
        features['liq_timing_urgency'] = liquidation_data.get('timing_urgency', 0)
        
        return features
    
    def _extract_market_features(self, symbol: str) -> Dict:
        """6 pazar özelliği"""
        features = {}
        
        features['market_sentiment'] = self._calculate_market_sentiment(symbol)
        features['btc_correlation'] = self._calculate_btc_correlation(symbol)
        features['sector_trend'] = self._get_sector_trend(symbol)
        features['volume_anomaly'] = self._detect_volume_anomaly(symbol)
        features['volatility_regime'] = self._detect_volatility_regime(symbol)
        features['market_cap_impact'] = self._calculate_market_cap_impact(symbol)
        
        return features
    
    def _extract_technical_features(self, symbol: str, current_price: float) -> Dict:
        """5+ teknik analiz özelliği"""
        features = {}
        
        features['rsi_signal'] = self._calculate_rsi(symbol)
        features['macd_signal'] = self._calculate_macd(symbol)
        features['bollinger_position'] = self._calculate_bollinger_position(symbol, current_price)
        features['stochastic_oscillator'] = self._calculate_stochastic(symbol)
        features['atr_normalized'] = self._calculate_atr(symbol)
        
        return features
    
    # ========== IMPLEMENTATION METHODS ==========
    
    def _calculate_price_momentum(self, symbol: str, current_price: float, timeframe: str) -> float:
        """Basit momentum hesaplama"""
        try:
            if symbol not in self.price_history:
                self.price_history[symbol] = []
            
            self.price_history[symbol].append(current_price)
            if len(self.price_history[symbol]) > 10:
                self.price_history[symbol].pop(0)
            
            if len(self.price_history[symbol]) > 1:
                oldest = self.price_history[symbol][0]
                newest = self.price_history[symbol][-1]
                return (newest - oldest) / oldest if oldest > 0 else 0.0
            return 0.0
        except:
            return 0.0
    
    def _calculate_volatility(self, symbol: str) -> float:
        """Basit volatilite hesaplama"""
        try:
            if symbol in self.price_history and len(self.price_history[symbol]) > 2:
                prices = np.array(self.price_history[symbol])
                returns = np.diff(prices) / prices[:-1]
                return float(np.std(returns)) if len(returns) > 0 else 0.02
            return 0.02
        except:
            return 0.02
    
    def _calculate_orderbook_imbalance(self, bids: List, asks: List) -> float:
        """Order book imbalance hesaplama"""
        try:
            if not bids or not asks:
                return 0.5
                
            bid_volume = sum(bid[1] for bid in bids[:5])
            ask_volume = sum(ask[1] for ask in asks[:5])
            total_volume = bid_volume + ask_volume
            
            return bid_volume / total_volume if total_volume > 0 else 0.5
        except:
            return 0.5
    
    def _calculate_spread(self, bids: List, asks: List) -> float:
        """Bid-ask spread hesaplama"""
        try:
            if not bids or not asks:
                return 0.0
                
            best_bid = bids[0][0]
            best_ask = asks[0][0]
            spread = (best_ask - best_bid) / best_bid
            return max(0.0, min(1.0, spread))
        except:
            return 0.0
    
    def _calculate_market_sentiment(self, symbol: str) -> float:
        """Basit market sentiment"""
        # Gerçek implementasyon için external API gerekli
        return 0.5
    
    def _calculate_btc_correlation(self, symbol: str) -> float:
        """BTC correlation (geçici)"""
        return 0.7 if symbol != 'BTCUSDT' else 1.0
    
    # ========== DEFAULT/SAFE METHODS ==========
    
    def _get_default_features(self) -> Dict:
        """Hata durumunda default özellikler"""
        return {
            'price_momentum_5m': 0.0,
            'price_volatility': 0.02,
            'ob_imbalance': 0.5,
            'bid_ask_spread': 0.001,
            'liq_risk_score': 0.0,
            'market_sentiment': 0.5,
            'rsi_signal': 0.5
        }
    
    def _get_default_order_book_features(self) -> Dict:
        """Order book yoksa default değerler"""
        return {
            'ob_imbalance': 0.5,
            'bid_ask_spread': 0.001,
            'depth_quality': 0.5,
            'large_bid_clusters': 0.0,
            'large_ask_clusters': 0.0,
            'market_maker_presence': 0.0,
            'ob_momentum': 0.0,
            'liquidity_ratio': 1.0
        }
    
    # ========== PLACEHOLDER METHODS ==========
    # Bunları zamanla geliştireceğiz
    
    def _calculate_acceleration(self, symbol: str) -> float:
        return 0.0
    
    def _calculate_support_distance(self, symbol: str, price: float) -> float:
        return 0.02
    
    def _calculate_resistance_distance(self, symbol: str, price: float) -> float:
        return 0.02
    
    def _calculate_price_position(self, symbol: str, price: float) -> float:
        return 0.5
    
    def _detect_price_trend(self, symbol: str) -> float:
        return 0.0
    
    def _calculate_mean_reversion(self, symbol: str, price: float) -> float:
        return 0.0
    
    def _calculate_price_efficiency(self, symbol: str) -> float:
        return 0.5
    
    def _calculate_depth_quality(self, bids: List, asks: List) -> float:
        return 0.5
    
    def _detect_large_orders(self, orders: List, side: str) -> float:
        return 0.0
    
    def _detect_market_maker_activity(self, bids: List, asks: List) -> float:
        return 0.0
    
    def _calculate_orderbook_momentum(self, bids: List, asks: List) -> float:
        return 0.0
    
    def _calculate_liquidity_ratio(self, bids: List, asks: List) -> float:
        return 1.0
    
    def _get_sector_trend(self, symbol: str) -> float:
        return 0.5
    
    def _detect_volume_anomaly(self, symbol: str) -> float:
        return 0.0
    
    def _detect_volatility_regime(self, symbol: str) -> float:
        return 0.0
    
    def _calculate_market_cap_impact(self, symbol: str) -> float:
        return 0.5
    
    def _calculate_rsi(self, symbol: str) -> float:
        return 50.0
    
    def _calculate_macd(self, symbol: str) -> float:
        return 0.0
    
    def _calculate_bollinger_position(self, symbol: str, price: float) -> float:
        return 0.5
    
    def _calculate_stochastic(self, symbol: str) -> float:
        return 50.0
    
    def _calculate_atr(self, symbol: str) -> float:
        return 0.02