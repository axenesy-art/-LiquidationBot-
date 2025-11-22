# detection_engine.py - SON VE TAM ÇALIŞAN VERSİYON
import time
import threading
import logging
from typing import Dict, List, Optional, Callable
from dataclasses import dataclass
from enum import Enum
import json
from order_book_analyzer import OrderBookAnalyzer, OrderBookImbalance  # 🆕 YENİ IMPORT
from anomaly_detector import AnomalyDetector  # 👈 BU SATIRI EKLE
from correlation_analyzer import CorrelationAnalyzer  # 👈 BU SATIRI EKLE
from pattern_recognizer import PatternRecognizer  # 👈 BU SATIRI EKLE



class EngineStatus(Enum):
    INITIALIZING = "INITIALIZING"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    STOPPED = "STOPPED"
    ERROR = "ERROR"

class DetectionMode(Enum):
    REALTIME = "REALTIME"
    BATCH = "BATCH"
    HYBRID = "HYBRID"

class RiskLevel(Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    EXTREME = "EXTREME"

@dataclass
class DetectionConfig:
    """Detection engine konfigürasyonu"""
    mode: DetectionMode = DetectionMode.REALTIME
    scan_interval: float = 30.0
    batch_size: int = 10
    max_concurrent: int = 5
    risk_threshold: RiskLevel = RiskLevel.MEDIUM
    enable_whale_detection: bool = True
    enable_cascade_analysis: bool = True
    enable_pattern_recognition: bool = True
    data_retention_hours: int = 24
    alert_on_high_risk: bool = True
    alert_on_extreme_risk: bool = True

@dataclass
class DetectionResult:
    """Bireysel detection sonucu"""
    symbol: str
    timestamp: float
    risk_level: RiskLevel
    risk_score: int
    patterns: List[str]
    liquidation_levels: Dict
    cluster_analysis: Dict
    processing_time: float
    data_quality: Dict
    high_risk_signal: bool
    immediate_risk: bool
    risk_assessment: Dict
    anomaly_data: Dict = None  # 🆕 YENİ EKLENDİ 👈 BU SATIRI EKLE
    correlation_data: Dict = None  # 👈 BU SATIRI EKLE
    pattern_data: Dict = None  # 👈 BU SATIRI EKLE


@dataclass
class EngineMetrics:
    """Engine performans metrikleri"""
    total_detections: int = 0
    high_risk_detections: int = 0
    extreme_risk_detections: int = 0
    avg_processing_time: float = 0.0
    last_scan_duration: float = 0.0
    error_count: int = 0
    symbols_scanned: int = 0
    startup_time: float = 0.0

# 🐋 YENİ: WhaleAlert class'ını ekliyoruz
@dataclass
class WhaleAlert:
    symbol: str
    alert_type: str  # 'LARGE_BUY', 'LARGE_SELL', 'WHALE_ACCUMULATION', 'WHALE_DISTRIBUTION'
    size: float
    price: float
    timestamp: float
    confidence: float
    details: Dict

# 🐋 YENİ: WhaleTracker class'ını ekliyoruz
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
                timestamp=time.time(),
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
                timestamp=time.time(),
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
                timestamp=time.time(),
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
                timestamp=time.time(),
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
        cutoff_time = time.time() - 3600  # 1 hour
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

class DetectionEngine:
    """
    GELİŞMİŞ DETECTION ENGINE - MODÜL 2
    """
    
    def __init__(self, coin_manager, data_collector, config: DetectionConfig = None):
        self.coin_manager = coin_manager
        self.data_collector = data_collector
        self.config = config or DetectionConfig()
        self.order_book_analyzer = OrderBookAnalyzer()  # 🆕 YENİ EKLENDİ
        self.whale_tracker = WhaleTracker(data_collector)  # 🐋 YENİ EKLENDİ
        self.anomaly_detector = AnomalyDetector(config)  # 👈 BU SATIRI EKLE
        self.correlation_analyzer = CorrelationAnalyzer(config)  # 👈 BU SATIRI EKLE
        self.pattern_recognizer = PatternRecognizer(config)  # 👈 BU SATIRI EKLE
        self.enhanced_ml_data = {}  # Enhanced ML data storage
        self.symbol_data = {}  # ← BU SATIR KRİTİK!
        
        # Core components
        from liquidation_detector import LiquidationDetector
        self.liquidation_detector = LiquidationDetector()
        
        # Data structures
        self.detection_results = {}
        self.history = []
        self.risk_alerts = []
        self.performance_metrics = EngineMetrics()
        
        # Threading and state management
        self.status = EngineStatus.INITIALIZING
        self._scan_thread = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._lock = threading.RLock()
        
        # 🆕 ALERT COOLDOWN SİSTEMİ
        self.alert_cooldowns = {}  # {symbol: last_alert_time}

        # Callbacks
        self.alert_callbacks = []
        self.update_callbacks = []
        self.error_callbacks = []
        
        # Initialize logging
        self._setup_logging()
        self.performance_metrics.startup_time = time.time()
        
        self.logger.info("🚀 MODÜL 2 - Advanced Detection Engine başlatılıyor...")

    def _setup_logging(self):
        """Logging konfigürasyonu"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler('detection_engine.log', encoding='utf-8')
            ]
        )
        self.logger = logging.getLogger('DetectionEngine')

    # 🆕 YENİ METHOD: Order book güncelleme
    def update_order_book(self, symbol: str, bids: List[List], asks: List[List]):
        """Order book verisini güncelle (data_collector'dan çağırılacak)"""
        try:
            return self.order_book_analyzer.update_order_book(symbol, bids, asks)
        except Exception as e:
            self.logger.error("❌ Order book update error in detection engine: %s", e)
            return None

    # 🆕 YENİ METHOD: Order book summary
    def get_imbalance_summary(self, symbol: str) -> Dict:
        """Order book imbalance özetini getir"""
        try:
            return self.order_book_analyzer.get_imbalance_summary(symbol)
        except Exception as e:
            self.logger.error("❌ Get imbalance summary error: %s", e)
            return {}

    # 🆕 YENİ METHOD: Kombine detection summary
    def get_detection_summary(self, symbol: str) -> Dict:
        """Tespit özetini getir (liquidation + order book)"""
        try:
            # Son tespiti bul
            latest = None
            for detection in reversed(self.history):
                if detection.get('timestamp'):
                    for sym, result_data in detection.get('results', {}).items():
                        if sym == symbol:
                            latest = result_data
                            break
                if latest:
                    break
            
            if not latest:
                return {}
            
            # Order book summary al
            order_book_summary = self.get_imbalance_summary(symbol)
            
            return {
                'symbol': symbol,
                'liquidation_risk': latest.get('risk_level', 'UNKNOWN'),
                'order_book_signal': order_book_summary.get('signal', 'UNKNOWN'),
                'imbalance_ratio': order_book_summary.get('imbalance_ratio', 1.0),
                'support_level': order_book_summary.get('support'),
                'resistance_level': order_book_summary.get('resistance'),
                'combined_risk_score': self._calculate_combined_risk(latest, order_book_summary)
            }
            
        except Exception as e:
            self.logger.error("❌ Get detection summary error: %s", e)
            return {}

    def get_liquidation_data(self, symbol):
        """MODÜL 3 için liquidation data sağla"""
        try:
            if hasattr(self.liquidation_detector, 'liquidation_data'):
                return self.liquidation_detector.liquidation_data.get(symbol, {
                    'risk_score': 0,
                    'cluster_count': 0,
                    'estimated_volume': 0
                })
        except:
            return {
                'risk_score': 0,
                'cluster_count': 0,
                'estimated_volume': 0
            }

    # 🆕 YENİ METHOD: Kombine risk hesaplama
    def _calculate_combined_risk(self, liquidation_data: Dict, order_book_data: Dict) -> float:
        """Liquidation ve order book risk'ini kombine et"""
        try:
            # Liquidation risk skoru
            liquidation_risk_map = {'LOW': 0.2, 'MEDIUM': 0.4, 'HIGH': 0.7, 'EXTREME': 0.9, 'UNKNOWN': 0.5}
            liquidation_risk = liquidation_risk_map.get(liquidation_data.get('risk_level', 'UNKNOWN'), 0.5)
            
            # Order book risk hesaplama
            order_book_risk = 0.5  # Default balanced
            
            if order_book_data.get('signal') == 'STRONG_BID':
                order_book_risk = 0.3  # Lower risk for bid dominance
            elif order_book_data.get('signal') == 'STRONG_ASK':
                order_book_risk = 0.7  # Higher risk for ask dominance
            
            # Combined risk (70% liquidation, 30% order book)
            combined = (liquidation_risk * 0.7) + (order_book_risk * 0.3)
            return min(combined, 1.0)
            
        except Exception as e:
            self.logger.error("❌ Combined risk calculation error: %s", e)
            return 0.5

    def start_engine(self):
        """Detection engine'ı başlat"""
        if self.status == EngineStatus.RUNNING:
            self.logger.warning("Engine zaten çalışıyor")
            return
        
        try:
            self._stop_event.clear()
            self._pause_event.clear()
            
            self._scan_thread = threading.Thread(
                target=self._main_scan_loop,
                daemon=True,
                name="DetectionScanner"
            )
            
            self._scan_thread.start()
            self.status = EngineStatus.RUNNING
            
            self.logger.info(f"✅ Detection Engine başlatıldı")
            
        except Exception as e:
            self.status = EngineStatus.ERROR
            self.logger.error(f"Engine başlatma hatası: {str(e)}")
            self._notify_error("STARTUP_ERROR", str(e))

    def stop_engine(self):
        """Detection engine'ı durdur"""
        self.logger.info("🛑 Detection Engine durduruluyor...")
        self.status = EngineStatus.STOPPED
        self._stop_event.set()
        
        if self._scan_thread and self._scan_thread.is_alive():
            self._scan_thread.join(timeout=5.0)
        
        self.logger.info("✅ Detection Engine durduruldu")

    def _main_scan_loop(self):
        """Ana detection loop'u"""
        self.logger.info("🔄 Ana detection loop'u başlatıldı")
        
        while not self._stop_event.is_set():
            try:
                if self._pause_event.is_set():
                    time.sleep(1)
                    continue
                
                scan_start_time = time.time()
                results = self._run_detection_cycle()
                self._update_metrics(results, time.time() - scan_start_time)
                self._check_and_notify_alerts(results)
                self._notify_update(results)
                
                self._stop_event.wait(self.config.scan_interval)
                
            except Exception as e:
                self.performance_metrics.error_count += 1
                self.logger.error(f"Scan loop hatası: {str(e)}")
                self._notify_error("SCAN_LOOP_ERROR", str(e))
                time.sleep(10)

    def _run_detection_cycle(self):
        """Detection cycle çalıştır"""
        results = {}
        active_symbols = self.coin_manager.get_active_symbols()
        
        for symbol in active_symbols:
            try:
                current_price = self.data_collector.get_current_price(symbol)
                if not current_price:
                    continue
                
                result = self._process_symbol(symbol, current_price)
                if result:
                    results[symbol] = result
                    
            except Exception as e:
                self.logger.error(f"Detection cycle error for {symbol}: {str(e)}")
        
        self._save_to_history(results)
        return results

    def _process_symbol(self, symbol: str, current_price: float) -> Optional[DetectionResult]:
        """Tek bir symbol için detection çalıştır - HATA DÜZELTME"""
        try:
            start_time = time.time()
            
            # 🆕 ORDER BOOK HATA KONTROLÜ
            order_book = self.data_collector.get_order_book(symbol)
            if not order_book or not isinstance(order_book.get('bids'), list):
                self.logger.debug(f"⚠️ Order book data hatası: {symbol}")
                # Liquidation detection devam et, anomaly'i atla
                raw_result = self.liquidation_detector.detect_clusters(
                    symbol=symbol,
                    current_price=current_price
                )
                processing_time = time.time() - start_time
                result = self._create_detection_result(raw_result, processing_time)
                return result
            
            # 🐋 Whale analysis (hata kontrollü)
            whale_analysis = {}
            try:
                whale_analysis = self.whale_tracker.track_whale_movements(symbol, order_book)
            except Exception as e:
                self.logger.debug(f"⚠️ Whale analysis hatası {symbol}: {e}")
            
            # Liquidation detection
            raw_result = self.liquidation_detector.detect_clusters(
                symbol=symbol,
                current_price=current_price
            )

            # 🆕 CORRELATION ANALYZER DATA GÜNCELLEME 👈 BU BLOĞU EKLE
            try:
                volume = order_book.get('total_volume', 0) if order_book else 0
                risk_score = raw_result.get('risk_assessment', {}).get('risk_score', 0)
                
                self.correlation_analyzer.update_market_data(
                    symbol=symbol,
                    price=current_price,
                    volume=volume,
                    liquidation_data=raw_result,
                    risk_score=risk_score
                )
            except Exception as e:
                self.logger.debug(f"⚠️ Correlation data update hatası {symbol}: {e}")

            # Anomaly detection için market data hazırla
            market_data = {
                'price': current_price,
                'volume': order_book.get('total_volume', 0) if order_book else 0,
                'liquidation_data': {},  # Liquidation detector'dan gelecek
                'whale_data': whale_analysis,
                'timestamp': time.time()
            }
            
            # 🆕 PATTERN RECOGNIZER DATA GÜNCELLEME 👈 BU BLOĞU EKLE
            try:
                self.pattern_recognizer.update_market_data(symbol, market_data)
            except Exception as e:
                self.logger.debug(f"⚠️ Pattern data update hatası {symbol}: {e}")
            
            # 🆕 ANOMALY ANALYSIS (HATA YÖNETİMLİ)
            try:
                market_data['liquidation_data'] = raw_result
                anomaly_analysis = self.anomaly_detector.analyze_market_anomalies(symbol, market_data)
                
                # Raw result'ı anomaly ile zenginleştir
                if anomaly_analysis and 'anomalies' in anomaly_analysis:
                    raw_result['anomaly_detection'] = anomaly_analysis
            except Exception as e:
                self.logger.debug(f"⚠️ Anomaly detection hatası {symbol}: {e}")
                # Anomaly hatası detection'ı durdurmasın

            # 🆕 CORRELATION ANALYSIS 👈 BU BLOĞU EKLE
            try:
                correlation_insights = self.correlation_analyzer.generate_correlation_insights(symbol, market_data)
                raw_result['correlation_analysis'] = correlation_insights
            except Exception as e:
                self.logger.debug(f"⚠️ Correlation analysis hatası {symbol}: {e}")
                raw_result['correlation_analysis'] = {'error': str(e)}


            # 🆕 PATTERN RECOGNITION ANALYSIS 👈 BU BLOĞU EKLE
            try:
                pattern_analysis = self.pattern_recognizer.analyze_patterns(symbol, market_data)
                raw_result['pattern_analysis'] = pattern_analysis
                
                # Pattern'leri mevcut pattern listesine ekle
                if 'patterns' not in raw_result:
                    raw_result['patterns'] = []
                
                # Dominant pattern'i patterns listesine ekle
                dominant_pattern = pattern_analysis.get('dominant_pattern')
                if dominant_pattern and dominant_pattern.get('type'):
                    pattern_name = dominant_pattern['type'].value
                    if pattern_name not in raw_result['patterns']:
                        raw_result['patterns'].append(pattern_name)
                
                # Combined signal'i risk assessment'a ekle
                combined_analysis = pattern_analysis.get('combined_analysis', {})
                if combined_analysis.get('combined_signal') != 'NEUTRAL':
                    if 'risk_assessment' not in raw_result:
                        raw_result['risk_assessment'] = {}
                    
                    raw_result['risk_assessment']['pattern_signal'] = combined_analysis['combined_signal']
                    raw_result['risk_assessment']['pattern_confidence'] = pattern_analysis.get('pattern_confidence', 0)
                        
            except Exception as e:
                self.logger.debug(f"⚠️ Pattern recognition hatası {symbol}: {e}")
                raw_result['pattern_analysis'] = {'error': str(e)}

            
            processing_time = time.time() - start_time
            result = self._create_detection_result(raw_result, processing_time)
            
            return result
            
        except Exception as e:
            self.logger.error(f"Symbol processing error for {symbol}: {str(e)}")
            return None

    def _create_detection_result(self, raw_result: Dict, processing_time: float) -> DetectionResult:
        """Raw result'tan DetectionResult oluştur"""
        risk_assessment = raw_result.get('risk_assessment', {})
        
        risk_level_str = risk_assessment.get('overall_risk', 'UNKNOWN')
        try:
            risk_level = RiskLevel[risk_level_str]
        except KeyError:
            risk_level = RiskLevel.LOW

        # 🆕 ANOMALY DATA EKLE 👈 BU KISMI EKLE
        anomaly_data = raw_result.get('anomaly_detection', {})  
        
        return DetectionResult(
            symbol=raw_result['symbol'],
            timestamp=raw_result['timestamp'],
            risk_level=risk_level,
            risk_score=risk_assessment.get('risk_score', 0),
            patterns=raw_result.get('patterns', []),
            liquidation_levels=raw_result.get('liquidation_levels', {}),
            cluster_analysis=raw_result.get('cluster_analysis', {}),
            processing_time=processing_time,
            data_quality=raw_result.get('data_quality', {}),
            high_risk_signal=raw_result.get('high_risk_signal', False),
            immediate_risk=raw_result.get('immediate_liq_risk', False),
            risk_assessment=risk_assessment,
            anomaly_data=raw_result.get('anomaly_detection', {}),
            correlation_data=raw_result.get('correlation_analysis', {}),
            pattern_data=raw_result.get('pattern_analysis', {})  # 👈 BU SATIRI EKLE
        )

    def _check_and_notify_alerts(self, results: Dict):
        """🎯 ÖNCELİKLİ ALERT SİSTEMİ - SPAM ÖNLEYİCİ"""
        current_time = time.time()
        
        # 🆕 ALERT KATEGORİLERİ
        priority_alerts = {
            'EXTREME_NEW': [],      # Yeni EXTREME risk
            'EXTREME_UPGRADE': [],  # LOW/MEDIUM → EXTREME  
            'HIGH_NEW': [],         # Yeni HIGH risk
            'HIGH_UPGRADE': [],     # LOW/MEDIUM → HIGH
            'EXTREME_CONTINUED': [] # Devam eden EXTREME (cooldown'da)
        }
        
        for symbol, result in results.items():
            previous_risk = self._get_previous_risk(symbol)
            current_risk = result.risk_level
            
            # 🆔 ALERT KATEGORİSİNİ BELİRLE
            alert_category = None
            
            # 1. YENİ EXTREME RISK
            if (current_risk == RiskLevel.EXTREME and 
                previous_risk != RiskLevel.EXTREME):
                alert_category = 'EXTREME_NEW'
            
            # 2. RISK YÜKSELMESİ → EXTREME
            elif (current_risk == RiskLevel.EXTREME and 
                previous_risk in [RiskLevel.LOW, RiskLevel.MEDIUM]):
                alert_category = 'EXTREME_UPGRADE'
            
            # 3. YENİ HIGH RISK + HIGH_RISK_SIGNAL
            elif (current_risk == RiskLevel.HIGH and 
                result.high_risk_signal and
                previous_risk != RiskLevel.HIGH):
                alert_category = 'HIGH_NEW'
            
            # 4. RISK YÜKSELMESİ → HIGH  
            elif (current_risk == RiskLevel.HIGH and
                previous_risk in [RiskLevel.LOW, RiskLevel.MEDIUM]):
                alert_category = 'HIGH_UPGRADE'
            
            # 5. DEVAM EDEN EXTREME (cooldown kontrolü)
            elif (current_risk == RiskLevel.EXTREME and
                current_time - self.alert_cooldowns.get(symbol, 0) > 900):  # 30 dakika
                alert_category = 'EXTREME_CONTINUED'
            
            # 🎯 ALERT'E EKLE
            if alert_category:
                priority_alerts[alert_category].append(result)
        
        # 🚀 ALERT'LERİ ÖNCELİK SIRASIYLA GÖNDER
        self._process_priority_alerts(priority_alerts, current_time)

    def _process_priority_alerts(self, priority_alerts: Dict, current_time: float):
        """Öncelikli alert'leri işle"""
        
        # 1. 🚨 EXTREME_NEW (EN YÜKSEK ÖNCELİK)
        if priority_alerts['EXTREME_NEW']:
            alerts = priority_alerts['EXTREME_NEW'][:3]  # Max 3
            for alert in alerts:
                self._create_alert(alert, "EXTREME_RISK")
                self.alert_cooldowns[alert.symbol] = current_time
                self.logger.warning(f"🚨 YENİ EXTREME RISK: {alert.symbol}")
        
        # 2. ⚠️ EXTREME_UPGRADE (YÜKSEK ÖNCELİK)  
        elif priority_alerts['EXTREME_UPGRADE']:
            alerts = priority_alerts['EXTREME_UPGRADE'][:2]  # Max 2
            for alert in alerts:
                self._create_alert(alert, "EXTREME_UPGRADE")
                self.alert_cooldowns[alert.symbol] = current_time
                self.logger.warning(f"⚠️ RISK YÜKSELDİ → EXTREME: {alert.symbol}")
        
        # 3. 🔥 HIGH_NEW (ORTA ÖNCELİK)
        elif priority_alerts['HIGH_NEW']:
            alerts = priority_alerts['HIGH_NEW'][:2]  # Max 2
            for alert in alerts:
                self._create_alert(alert, "HIGH_RISK")
                self.alert_cooldowns[alert.symbol] = current_time
                self.logger.warning(f"🔥 YENİ HIGH RISK: {alert.symbol}")
        
        # 4. 📈 HIGH_UPGRADE (DÜŞÜK ÖNCELİK)
        elif priority_alerts['HIGH_UPGRADE']:
            alerts = priority_alerts['HIGH_UPGRADE'][:1]  # Max 1
            for alert in alerts:
                self._create_alert(alert, "HIGH_UPGRADE") 
                self.alert_cooldowns[alert.symbol] = current_time
                self.logger.warning(f"📈 RISK YÜKSELDİ → HIGH: {alert.symbol}")
        
        # 5. 🔄 EXTREME_CONTINUED (COOLDOWN'LU)
        elif priority_alerts['EXTREME_CONTINUED']:
            alerts = priority_alerts['EXTREME_CONTINUED'][:2]  # Max 2
            for alert in alerts:
                self._create_alert(alert, "EXTREME_CONTINUED")
                self.alert_cooldowns[alert.symbol] = current_time
                self.logger.warning(f"🔄 DEVAM EDEN EXTREME: {alert.symbol}")

    def _get_previous_risk(self, symbol: str) -> RiskLevel:
        """🎯 Önceki risk seviyesini getir (cooldown için)"""
        # Son 5 kaydı kontrol et
        recent_history = list(reversed(self.history))[:5]
        
        for detection in recent_history:
            if symbol in detection.get('results', {}):
                risk_str = detection['results'][symbol].get('risk_level', 'LOW')
                try:
                    return RiskLevel[risk_str]
                except KeyError:
                    continue
        
        return RiskLevel.LOW  # Default

    def _create_alert(self, result: DetectionResult, alert_type: str):
        """Yeni alert oluştur"""
        alert = {
            'symbol': result.symbol,
            'alert_type': alert_type,
            'risk_level': result.risk_level.value,
            'risk_score': result.risk_score,
            'timestamp': time.time(),
            'current_price': result.liquidation_levels.get('current_price', 0),
            'patterns': result.patterns,
            'message': self._generate_alert_message(result, alert_type)
        }
        
        with self._lock:
            self.risk_alerts.append(alert)
        
        self._notify_alert(alert)
        # 🆕 DAHA AZ SPAM LOG
        self.logger.info(f"🔔 {alert_type}: {result.symbol}")

    def _generate_alert_message(self, result: DetectionResult, alert_type: str) -> str:
        """🎯 Güncellenmiş alert mesajları"""
        
        base_messages = {
            'EXTREME_RISK': f"🚨 YENİ AŞIRI RİSK - {result.symbol}",
            'EXTREME_UPGRADE': f"⚠️ RİSK YÜKSELDİ - {result.symbol} → AŞIRI RİSK",
            'HIGH_RISK': f"🔥 YENİ YÜKSEK RİSK - {result.symbol}", 
            'HIGH_UPGRADE': f"📈 RİSK YÜKSELDİ - {result.symbol} → YÜKSEK RİSK",
            'EXTREME_CONTINUED': f"🔄 DEVAM EDEN AŞIRI RİSK - {result.symbol}"
        }
        
        message = base_messages.get(alert_type, f"Alert - {result.symbol}")
        message += f" | Risk: {result.risk_level.value} (Score: {result.risk_score})"
        message += f" | Patterns: {', '.join(result.patterns)}"
        
        # 🆕 ORDER BOOK BİLGİSİ EKLE
        try:
            ob_summary = self.get_imbalance_summary(result.symbol)
            if ob_summary:
                message += f" | OB: {ob_summary.get('signal', 'N/A')}"
                message += f" ({ob_summary.get('imbalance_ratio', 1.0):.2f}x)"
        except:
            pass
        
        if result.immediate_risk:
            message += " | ⚡ ACİL DURUM"
        
        return message

    def _save_to_history(self, results: Dict):
        """Sonuçları history'ye kaydet"""
        history_entry = {
            'timestamp': time.time(),
            'results': {
                symbol: {
                    'risk_level': result.risk_level.value,
                    'risk_score': result.risk_score,
                    'patterns': result.patterns,
                    'high_risk_signal': result.high_risk_signal
                }
                for symbol, result in results.items()
            },
            'summary': self._create_summary(results)
        }
        
        self.history.append(history_entry)
        
        cutoff_time = time.time() - (self.config.data_retention_hours * 3600)
        self.history = [
            entry for entry in self.history 
            if entry['timestamp'] > cutoff_time
        ]

    def _create_summary(self, results: Dict) -> Dict:
        """Kendi summary methodumuz - liquidation_detector'dan bağımsız"""
        risk_dist = {'EXTREME': 0, 'HIGH': 0, 'MEDIUM': 0, 'LOW': 0, 'UNKNOWN': 0}
        high_risk_count = 0
        extreme_risk_count = 0
        
        for result in results.values():
            risk_level = result.risk_level.value
            risk_dist[risk_level] += 1
            
            if risk_level in ['HIGH', 'EXTREME']:
                high_risk_count += 1
            if risk_level == 'EXTREME':
                extreme_risk_count += 1
        
        return {
            'total_symbols': len(results),
            'high_risk_signals': high_risk_count,
            'extreme_risk_signals': extreme_risk_count,
            'risk_distribution': risk_dist,
            'timestamp': time.time()
        }

    def _update_metrics(self, results: Dict, scan_duration: float):
        """Performans metriklerini güncelle"""
        with self._lock:
            self.performance_metrics.total_detections += len(results)
            self.performance_metrics.last_scan_duration = scan_duration
            self.performance_metrics.symbols_scanned = len(results)
            
            high_risk_count = sum(1 for r in results.values() if r.risk_level == RiskLevel.HIGH)
            extreme_risk_count = sum(1 for r in results.values() if r.risk_level == RiskLevel.EXTREME)
            
            self.performance_metrics.high_risk_detections += high_risk_count
            self.performance_metrics.extreme_risk_detections += extreme_risk_count
            
            if results:
                avg_time = sum(r.processing_time for r in results.values()) / len(results)
                self.performance_metrics.avg_processing_time = avg_time

    def _notify_alert(self, alert: Dict):
        """Alert callback'lerini tetikle"""
        for callback in self.alert_callbacks:
            try:
                callback(alert)
            except Exception as e:
                self.logger.error(f"Alert callback error: {str(e)}")

    def _notify_update(self, results: Dict):
        """Update callback'lerini tetikle"""
        for callback in self.update_callbacks:
            try:
                callback(results)
            except Exception as e:
                self.logger.error(f"Update callback error: {str(e)}")

    def _notify_error(self, error_type: str, error_message: str):
        """Error callback'lerini tetikle"""
        error_info = {
            'type': error_type,
            'message': error_message,
            'timestamp': time.time()
        }
        
        for callback in self.error_callbacks:
            try:
                callback(error_info)
            except Exception as e:
                self.logger.error(f"Error callback error: {str(e)}")

    # Public API Methods
    def get_high_priority_signals(self) -> Dict:
        """Yüksek riskli sinyalleri getir"""
        with self._lock:
            return {
                symbol: result for symbol, result in self.detection_results.items()
                if result.high_risk_signal
            }

    def get_risk_distribution(self) -> Dict:
        """Risk dağılımını getir"""
        risk_dist = {level.value: 0 for level in RiskLevel}
        
        with self._lock:
            for result in self.detection_results.values():
                risk_dist[result.risk_level.value] += 1
        
        return risk_dist

    def get_engine_status(self) -> Dict:
        """Engine durumunu getir"""
        return {
            'status': self.status.value,
            'metrics': {
                'total_detections': self.performance_metrics.total_detections,
                'high_risk_detections': self.performance_metrics.high_risk_detections,
                'extreme_risk_detections': self.performance_metrics.extreme_risk_detections,
                'avg_processing_time': self.performance_metrics.avg_processing_time,
                'last_scan_duration': self.performance_metrics.last_scan_duration,
                'error_count': self.performance_metrics.error_count,
            },
            'current_results': {
                'total_symbols': len(self.detection_results),
                'high_risk_signals': len(self.get_high_priority_signals()),
                'risk_distribution': self.get_risk_distribution()
            }
        }

    def set_enhanced_ml_data(self, enhanced_data: Dict):
        """Enhanced ML data almak için method"""
        try:
            self.enhanced_ml_data = enhanced_data
            self.logger.info(f"📥 Received enhanced ML data for {len(enhanced_data)} symbols")
            
            # Enhanced data ile symbol_data'yı güncelle
            for symbol, data in enhanced_data.items():
                if symbol in self.symbol_data:
                    self.symbol_data[symbol]['enhanced_ml'] = data
                    # Pattern analysis'i logla
                    pattern_info = data.get('pattern_analysis', {})
                    if pattern_info.get('dominant_pattern', 'no_pattern') != 'no_pattern':
                        self.logger.info(f"🎨 {symbol}: {pattern_info['dominant_pattern']} pattern detected")
                        
        except Exception as e:
            self.logger.error(f"❌ Error setting enhanced ML data: {e}")

    def get_enhanced_alert_level(self, symbol: str) -> str:
        """Enhanced ML data ile alert level belirle"""
        try:
            if symbol not in self.enhanced_ml_data:
                return "MEDIUM"  # Default
                
            ml_data = self.enhanced_ml_data[symbol]
            confidence = ml_data.get('ml_confidence', 0.5)
            pattern_analysis = ml_data.get('pattern_analysis', {})
            analysis_type = ml_data.get('analysis_type', 'unknown')
            
            # Base risk level
            if confidence > 0.7:
                base_risk = "HIGH"
            elif confidence > 0.6:
                base_risk = "MEDIUM_HIGH" 
            elif confidence > 0.5:
                base_risk = "MEDIUM"
            else:
                base_risk = "LOW"
            
            # Pattern-based risk adjustment
            pattern_confidence = pattern_analysis.get('confidence', 0.0)
            pattern_type = pattern_analysis.get('dominant_pattern', 'no_pattern')
            
            if pattern_confidence > 0.6 and analysis_type == 'ml_pattern_enhanced':
                if pattern_type in ['head_shoulders', 'double_top', 'triangle_descending']:
                    # Bearish patterns - risk artır
                    if base_risk == "MEDIUM":
                        return "MEDIUM_HIGH"
                    elif base_risk == "MEDIUM_HIGH":
                        return "HIGH"
                    elif base_risk == "HIGH":
                        return "VERY_HIGH"
                        
                elif pattern_type in ['inverse_head_shoulders', 'double_bottom', 'triangle_ascending']:
                    # Bullish patterns - risk azalt (sadece UP tahminlerinde)
                    if ml_data.get('ml_prediction') == 'UP' and base_risk in ["HIGH", "MEDIUM_HIGH"]:
                        return "MEDIUM"
            
            return base_risk
            
        except Exception as e:
            self.logger.error(f"❌ Error getting enhanced alert level for {symbol}: {e}")
            return "MEDIUM"

    def register_alert_callback(self, callback: Callable):
        """Alert callback'i kaydet"""
        self.alert_callbacks.append(callback)

    def register_update_callback(self, callback: Callable):
        """Update callback'i kaydet"""
        self.update_callbacks.append(callback)

    def register_error_callback(self, callback: Callable):
        """Error callback'i kaydet"""
        self.error_callbacks.append(callback)

def create_detection_engine(coin_manager, data_collector, **kwargs) -> DetectionEngine:
    """Factory function for DetectionEngine"""
    config = DetectionConfig(**kwargs)
    return DetectionEngine(coin_manager, data_collector, config)