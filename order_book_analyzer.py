# 📁 order_book_analyzer.py
import logging
from typing import Dict, List, Optional
from dataclasses import dataclass
import time
import json

@dataclass
class OrderBookLevel:
    price: float
    quantity: float
    is_bid: bool

@dataclass 
class OrderBookImbalance:
    symbol: str
    bid_volume: float
    ask_volume: float
    imbalance_ratio: float
    largest_bid_cluster: float
    largest_ask_cluster: float
    support_level: Optional[float]
    resistance_level: Optional[float]
    timestamp: int

@dataclass
class LargeOrderCluster:
    price_level: float
    total_quantity: float
    order_count: int
    side: str
    is_whale: bool

class OrderBookAnalyzer:
    """
    🎯 ORDER BOOK IMBALANCE DETECTION MODÜLÜ
    Gerçek zamanlı bid/ask analizi ve büyük emir kümeleri tespiti
    """
    
    def __init__(self, cluster_threshold: float = 50000.0, imbalance_threshold: float = 1.5):
        self.logger = logging.getLogger(__name__)

        # 🆕 TÜM ORDER BOOK LOG'LARINI TAMAMEN KAPAT
        self.logger.disabled = True  # ✅ BU KADAR BASİT!
        
        self.cluster_threshold = cluster_threshold  # $50K+ büyük emir
        self.imbalance_threshold = imbalance_threshold  # 1.5x dengesizlik
        self.order_book_data = {}
        
        self.logger.info("🎯 OrderBookAnalyzer initialized - Cluster Threshold: $%s, Imbalance Threshold: %sx", 
                        cluster_threshold, imbalance_threshold)
    
    def update_order_book(self, symbol: str, bids: List[List], asks: List[List]):
        """Order book verisini güncelle"""
        try:
            self.order_book_data[symbol] = {
                'bids': self._parse_levels(bids, True),
                'asks': self._parse_levels(asks, False),
                'timestamp': int(time.time() * 1000)
            }
            
            # Real-time analiz
            return self.analyze_imbalance(symbol)
            
        except Exception as e:
            self.logger.error("❌ Order book update error for %s: %s", symbol, e)
            return None
    
    def _parse_levels(self, levels: List[List], is_bid: bool) -> List[OrderBookLevel]:
        """Order book seviyelerini parse et"""
        parsed_levels = []
        for level in levels[:20]:  # İlk 20 seviye
            try:
                price = float(level[0])
                quantity = float(level[1])
                parsed_levels.append(OrderBookLevel(price, quantity, is_bid))
            except (ValueError, IndexError):
                continue
        return parsed_levels
    
    def analyze_imbalance(self, symbol: str) -> Optional[OrderBookImbalance]:
        """Order book dengesizliğini analiz et"""
        try:
            if symbol not in self.order_book_data:
                return None
            
            data = self.order_book_data[symbol]
            bids = data['bids']
            asks = data['asks']
            
            # Toplam bid/ask volume hesapla
            total_bid_volume = sum(bid.quantity * bid.price for bid in bids)
            total_ask_volume = sum(ask.quantity * ask.price for ask in asks)
            
            # Dengesizlik oranı
            if total_ask_volume > 0:
                imbalance_ratio = total_bid_volume / total_ask_volume
            else:
                imbalance_ratio = 1.0
            
            # Büyük emir kümelerini tespit et
            bid_clusters = self._find_large_clusters(bids, True)
            ask_clusters = self._find_large_clusters(asks, False)
            
            # En büyük cluster'lar
            largest_bid = max([cluster.total_quantity for cluster in bid_clusters]) if bid_clusters else 0
            largest_ask = max([cluster.total_quantity for cluster in ask_clusters]) if ask_clusters else 0
            
            # Support/Resistance seviyeleri
            support_level = self._find_support_level(bids)
            resistance_level = self._find_resistance_level(asks)
            
            result = OrderBookImbalance(
                symbol=symbol,
                bid_volume=total_bid_volume,
                ask_volume=total_ask_volume,
                imbalance_ratio=imbalance_ratio,
                largest_bid_cluster=largest_bid,
                largest_ask_cluster=largest_ask,
                support_level=support_level,
                resistance_level=resistance_level,
                timestamp=data['timestamp']
            )
            
            # Alert kontrolü
            self._check_imbalance_alerts(result, bid_clusters, ask_clusters)
            
            return result
            
        except Exception as e:
            self.logger.error("❌ Imbalance analysis error for %s: %s", symbol, e)
            return None
    
    def _find_large_clusters(self, levels: List[OrderBookLevel], is_bid: bool) -> List[LargeOrderCluster]:
        """Büyük emir kümelerini tespit et"""
        clusters = []
        
        for level in levels:
            # $50K üzeri büyük emirleri tespit et
            order_value = level.quantity * level.price
            
            if order_value >= self.cluster_threshold:
                cluster = LargeOrderCluster(
                    price_level=level.price,
                    total_quantity=level.quantity,
                    order_count=1,  # Tek emir olarak say
                    side="BID" if is_bid else "ASK",
                    is_whale=order_value > 100000  # $100K+ whale emri
                )
                clusters.append(cluster)
                
                self.logger.warning("🚨 LARGE ORDER CLUSTER: %s %s - Quantity: %s, Value: $%s", 
                                  cluster.side, level.price, level.quantity, int(order_value))
        
        return clusters
    
    def _find_support_level(self, bids: List[OrderBookLevel]) -> Optional[float]:
        """Güçlü support seviyesini bul"""
        if not bids:
            return None
        
        # En yüksek bid price'ı support olarak al
        return max(bid.price for bid in bids)
    
    def _find_resistance_level(self, asks: List[OrderBookLevel]) -> Optional[float]:
        """Güçlü resistance seviyesini bul"""
        if not asks:
            return None
        
        # En düşük ask price'ı resistance olarak al
        return min(ask.price for ask in asks)
    
    def _check_imbalance_alerts(self, imbalance: OrderBookImbalance, 
                               bid_clusters: List[LargeOrderCluster],
                               ask_clusters: List[LargeOrderCluster]):
        """Dengesizlik alert'lerini kontrol et"""
        
        # STRONG BID IMBALANCE
        if imbalance.imbalance_ratio >= 2.0:
            self.logger.warning("🎯 STRONG BID IMBALANCE: %s - Ratio: %.2fx, Bid Volume: $%s", 
                              imbalance.symbol, imbalance.imbalance_ratio, int(imbalance.bid_volume))
        
        # STRONG ASK IMBALANCE  
        elif imbalance.imbalance_ratio <= 0.5:
            self.logger.warning("🎯 STRONG ASK IMBALANCE: %s - Ratio: %.2fx, Ask Volume: $%s", 
                              imbalance.symbol, imbalance.imbalance_ratio, int(imbalance.ask_volume))
        
        # WHALE ACTIVITY DETECTION
        whale_bids = [c for c in bid_clusters if c.is_whale]
        whale_asks = [c for c in ask_clusters if c.is_whale]
        
        if whale_bids:
            self.logger.warning("🐋 WHALE BID DETECTED: %s - %s whale bids, Largest: $%s", 
                              imbalance.symbol, len(whale_bids), int(whale_bids[0].total_quantity * whale_bids[0].price_level))
        
        if whale_asks:
            self.logger.warning("🐋 WHALE ASK DETECTED: %s - %s whale asks, Largest: $%s", 
                              imbalance.symbol, len(whale_asks), int(whale_asks[0].total_quantity * whale_asks[0].price_level))
    
    def get_imbalance_summary(self, symbol: str) -> Dict:
        """İmbalance özeti getir"""
        imbalance = self.analyze_imbalance(symbol)
        if not imbalance:
            return {}
        
        return {
            'symbol': symbol,
            'imbalance_ratio': round(imbalance.imbalance_ratio, 2),
            'bid_volume': int(imbalance.bid_volume),
            'ask_volume': int(imbalance.ask_volume),
            'support': imbalance.support_level,
            'resistance': imbalance.resistance_level,
            'largest_bid_cluster': int(imbalance.largest_bid_cluster),
            'largest_ask_cluster': int(imbalance.largest_ask_cluster),
            'signal': 'STRONG_BID' if imbalance.imbalance_ratio > 1.5 else 
                     'STRONG_ASK' if imbalance.imbalance_ratio < 0.67 else 'BALANCED'
        }