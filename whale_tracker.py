import time
import logging
from typing import Dict, List, Optional
from dataclasses import dataclass
from datetime import datetime, timedelta
import numpy as np

@dataclass
class WhaleAlert:
    symbol: str
    alert_type: str  # 'LARGE_BUY', 'LARGE_SELL', 'WHALE_ACCUMULATION', 'WHALE_DISTRIBUTION'
    size: float
    price: float
    timestamp: datetime
    confidence: float
    details: Dict

class WhaleTracker:
    def __init__(self, data_collector, min_whale_size: float = 50000):
        self.data_collector = data_collector
        self.min_whale_size = min_whale_size  # $50k minimum whale size
        self.whale_alerts: List[WhaleAlert] = []
        self.position_changes: Dict[str, List] = {}
        self.accumulation_data: Dict[str, Dict] = {}
        
        # Whale pattern thresholds
        self.LARGE_TRADE_THRESHOLD = 100000  # $100k
        self.ACCUMULATION_THRESHOLD = 500000  # $500k in 24h
        self.DISTRIBUTION_THRESHOLD = 500000  # $500k in 24h
        
        logging.info("🐋 WhaleTracker initialized")

    def analyze_order_book_whales(self, symbol: str, order_book: Dict) -> List[WhaleAlert]:
        """Order book'ta whale aktivitesi tespit et"""
        alerts = []
        
        try:
            bids = order_book.get('bids', [])
            asks = order_book.get('asks', [])
            
            # Large bid clusters (whale accumulation)
            large_bids = self._detect_large_bid_clusters(symbol, bids)
            if large_bids:
                alerts.append(large_bids)
            
            # Large ask clusters (whale distribution)  
            large_asks = self._detect_large_ask_clusters(symbol, asks)
            if large_asks:
                alerts.append(large_asks)
            
            # Order book imbalance (whale pressure)
            imbalance_alert = self._detect_order_book_imbalance(symbol, bids, asks)
            if imbalance_alert:
                alerts.append(imbalance_alert)
                
        except Exception as e:
            logging.error(f"Order book whale analysis error for {symbol}: {e}")
            
        return alerts

    def _detect_large_bid_clusters(self, symbol: str, bids: List) -> Optional[WhaleAlert]:
        """Büyük alım (bid) cluster'ları tespit et"""
        if not bids:
            return None
            
        current_price = self.data_collector.get_current_price(symbol)
        if not current_price:
            return None
            
        large_bids = []
        total_size = 0
        
        for bid in bids[:20]:  # İlk 20 bid level
            price, quantity = float(bid[0]), float(bid[1])
            size = price * quantity
            
            if size > self.min_whale_size:
                large_bids.append({
                    'price': price,
                    'quantity': quantity,
                    'size': size,
                    'distance_percent': ((current_price - price) / current_price) * 100
                })
                total_size += size
        
        if total_size > self.LARGE_TRADE_THRESHOLD:
            return WhaleAlert(
                symbol=symbol,
                alert_type='WHALE_ACCUMULATION',
                size=total_size,
                price=current_price,
                timestamp=datetime.now(),
                confidence=min(0.9, total_size / self.LARGE_TRADE_THRESHOLD * 0.7),
                details={
                    'large_bids_count': len(large_bids),
                    'total_size': total_size,
                    'bids_details': large_bids,
                    'message': f'🐋 Whale accumulation detected: ${total_size:,.0f} in bids'
                }
            )
        return None

    def _detect_large_ask_clusters(self, symbol: str, asks: List) -> Optional[WhaleAlert]:
        """Büyük satım (ask) cluster'ları tespit et"""
        if not asks:
            return None
            
        current_price = self.data_collector.get_current_price(symbol)
        if not current_price:
            return None
            
        large_asks = []
        total_size = 0
        
        for ask in asks[:20]:  # İlk 20 ask level
            price, quantity = float(ask[0]), float(ask[1])
            size = price * quantity
            
            if size > self.min_whale_size:
                large_asks.append({
                    'price': price,
                    'quantity': quantity,
                    'size': size,
                    'distance_percent': ((price - current_price) / current_price) * 100
                })
                total_size += size
        
        if total_size > self.LARGE_TRADE_THRESHOLD:
            return WhaleAlert(
                symbol=symbol,
                alert_type='WHALE_DISTRIBUTION',
                size=total_size,
                price=current_price,
                timestamp=datetime.now(),
                confidence=min(0.9, total_size / self.LARGE_TRADE_THRESHOLD * 0.7),
                details={
                    'large_asks_count': len(large_asks),
                    'total_size': total_size,
                    'asks_details': large_asks,
                    'message': f'🐋 Whale distribution detected: ${total_size:,.0f} in asks'
                }
            )
        return None

    def _detect_order_book_imbalance(self, symbol: str, bids: List, asks: List) -> Optional[WhaleAlert]:
        """Order book imbalance tespit et"""
        if not bids or not asks:
            return None
            
        bid_volume = sum(float(bid[1]) for bid in bids[:10])
        ask_volume = sum(float(ask[1]) for ask in asks[:10])
        
        if bid_volume == 0 or ask_volume == 0:
            return None
            
        imbalance_ratio = bid_volume / ask_volume
        current_price = self.data_collector.get_current_price(symbol)
        
        # Significant imbalance detection
        if imbalance_ratio > 2.0:  # Strong buying pressure
            return WhaleAlert(
                symbol=symbol,
                alert_type='LARGE_BUY',
                size=bid_volume * current_price,
                price=current_price,
                timestamp=datetime.now(),
                confidence=0.7,
                details={
                    'imbalance_ratio': imbalance_ratio,
                    'bid_volume': bid_volume,
                    'ask_volume': ask_volume,
                    'message': f'📈 Strong buy pressure: {imbalance_ratio:.1f}x more bids'
                }
            )
        elif imbalance_ratio < 0.5:  # Strong selling pressure
            return WhaleAlert(
                symbol=symbol,
                alert_type='LARGE_SELL', 
                size=ask_volume * current_price,
                price=current_price,
                timestamp=datetime.now(),
                confidence=0.7,
                details={
                    'imbalance_ratio': imbalance_ratio,
                    'bid_volume': bid_volume,
                    'ask_volume': ask_volume,
                    'message': f'📉 Strong sell pressure: {1/imbalance_ratio:.1f}x more asks'
                }
            )
        return None

    def track_whale_movements(self, symbol: str, order_book: Dict) -> List[WhaleAlert]:
        """Ana whale tracking fonksiyonu"""
        all_alerts = []
        
        # Order book analysis
        order_book_alerts = self.analyze_order_book_whales(symbol, order_book)
        all_alerts.extend(order_book_alerts)
        
        # Clean old alerts (keep only last hour)
        self._clean_old_alerts()
        
        return all_alerts

    def _clean_old_alerts(self):
        """1 saatten eski alert'leri temizle"""
        cutoff_time = datetime.now() - timedelta(hours=1)
        self.whale_alerts = [
            alert for alert in self.whale_alerts 
            if alert.timestamp > cutoff_time
        ]

    def get_whale_summary(self, symbol: str) -> Dict:
        """Whale aktivite özeti"""
        symbol_alerts = [a for a in self.whale_alerts if a.symbol == symbol]
        
        buy_pressure = len([a for a in symbol_alerts if a.alert_type in ['LARGE_BUY', 'WHALE_ACCUMULATION']])
        sell_pressure = len([a for a in symbol_alerts if a.alert_type in ['LARGE_SELL', 'WHALE_DISTRIBUTION']])
        
        return {
            'total_whale_alerts': len(symbol_alerts),
            'buy_pressure': buy_pressure,
            'sell_pressure': sell_pressure,
            'net_pressure': buy_pressure - sell_pressure,
            'recent_alerts': symbol_alerts[-5:] if symbol_alerts else []
        }