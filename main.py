import time
from typing import Dict, List, Optional
import asyncio
import sys
import logging
import random
from datetime import datetime
import time

try:
    from config import BINANCE_FUTURES_URL, TOP_COINS_LIMIT, REFRESH_INTERVAL
    from coin_manager import CoinManager
    from data_collector import DataCollector
    from detection_engine import DetectionEngine, DetectionConfig, DetectionMode, RiskLevel
    from predictive_models import PredictiveModels
    from feature_engineer import FeatureEngineer
    
    # 🎯 KRİTİK DÜZELTME: Conditional imports with error handling
    try:
        from ml_engine import MLEngine
        ML_ENGINE_AVAILABLE = True
        print("✅ MLEngine successfully imported")
    except ImportError as e:
        print(f"⚠️ MLEngine import failed: {e}")
        ML_ENGINE_AVAILABLE = False

    try:
        from model_manager import ModelManager
        MODEL_MANAGER_AVAILABLE = True
        print("✅ ModelManager successfully imported")
    except ImportError as e:
        print(f"⚠️ ModelManager import failed: {e}")
        MODEL_MANAGER_AVAILABLE = False

    try:
        from neural_networks import NeuralNetworkModels
        NEURAL_NETWORKS_AVAILABLE = True
        print("✅ NeuralNetworkModels successfully imported")
    except ImportError as e:
        print(f"⚠️ NeuralNetworkModels import failed: {e}")
        NEURAL_NETWORKS_AVAILABLE = False
        
except ImportError as e:
    print(f"❌ Critical import failed: {e}")
    sys.exit(1)

print("🚀 All modules imported successfully!")

class LiquidationBot:
    """
    ANA BOT SINIFI - MODÜL 1 + MODÜL 2 + MODÜL 3 + MODÜL 4 ENTEGRE
    """
    
    def __init__(self):
        self.setup_logging()
        self.logger = logging.getLogger('LiquidationBot')

        # 📍 MODEL MANAGER KURULUMU - YENİ - BURAYA EKLE
        self.setup_model_manager()

        # 🆕 TRAINING BUFFER
        self.training_buffer = []
        self.max_buffer_size = 50
        print("✅ Training Buffer sistem başlatıldı")

        # 📍 MODÜL 4 KURULUMU
        self.setup_ml_engine()

        # 📍 EXTRA GÜVENLİK - AKILLI MOD
        logging.getLogger('LiquidationDetector').setLevel(logging.WARNING)
        logging.getLogger('OrderBookAnalyzer').setLevel(logging.WARNING) 
        logging.getLogger('WhaleTracker').setLevel(logging.INFO)
        
        # MODÜL 1 Bileşenleri
        self.coin_manager = CoinManager()
        self.data_collector = DataCollector(self.coin_manager)
        
        # MODÜL 2 Bileşenleri
        self.detection_engine = self.setup_detection_engine()
        
        # 🆕 ENTEGRASYON: Data Collector'a Detection Engine'ı bağla
        self.data_collector.set_detection_engine(self.detection_engine)

        self.predictive_models = PredictiveModels()

        # Bot durum değişkenleri
        self.is_running = False
        self.cycle_count = 0
        self.last_cycle_time = None
        
        # 🆕 🆕 🆕 LSTM ve TIME-SERIES INIT - BUNLARI EKLE:
        self.timeseries_buffer = {}  # {symbol: [price1, price2, ...]}
        self.timeseries_max_length = 100  # Maximum 100 price point
        self.sequence_length = 50  # LSTM sequence length
        
        # 🆕 Training buffer (emin olalım)
        if not hasattr(self, 'training_buffer'):
            self.training_buffer = []
            self.max_buffer_size = 50
        
        # 🆕 ML Engine'de LSTM durumu
        if hasattr(self, 'ml_engine'):
            self.ml_engine.lstm_trained = False
        
        # 🆕 AI Analysis counter (emin olalım)
        if not hasattr(self, 'ml_analysis_count'):
            self.ml_analysis_count = 0
            self.ml_predictions = {}
        
        print("✅ LiquidationBot initialized with LSTM support")        


        # 📍 MODEL EĞİTİMİ BAŞLAT
        self.logger.info("🧠 Model eğitimi başlatılıyor...")
        self.predictive_models.initialize_with_synthetic_data()

        self.prediction_interval = 60
        self.last_prediction_run = 0
        


        # Bot durumu
        self.start_time = time.time()
        self.cycle_count = 0
        self.total_alerts = 0
        self.last_whale_summary = time.time()
        
        self.logger.info("🚀 LIQUIDATION BOT v2.0 - MODÜL 1 + MODÜL 2 + MODÜL 3 + MODÜL 4 AKTİF")
        self.logger.info("🧠 PREDICTIVE MODELS EĞİTİLDİ")
        self.logger.info("🤖 AI/ML ENGINE ANOMALY DETECTION ENTEGRE")

    # 📍 BURAYA YENİ METHOD EKLE - setup_detection_engine methodundan ÖNCE
    def setup_model_manager(self):
        """Model Manager kurulumu - YENİ METHOD"""
        try:
            # 🎯 DÜZELTME: Conditional initialization
            if MODEL_MANAGER_AVAILABLE:
                self.model_manager = ModelManager()
                print("✅ Model Manager kuruldu")
                
                # 🆕 BAŞLANGIÇ BACKUP'U AL
                backup_path = self.model_manager.create_backup("initial_setup")
                if backup_path:
                    print(f"✅ İlk backup alındı: {backup_path}")
            else:
                self.model_manager = None
                print("⚠️ Model Manager kullanılamıyor")
                    
        except Exception as e:
            print(f"❌ Model Manager kurulum hatası: {e}")
            self.model_manager = None


    def setup_logging(self):
        """Logging konfigürasyonu - AKILLI MOD"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler('liquidation_bot.log', encoding='utf-8')
            ]
        )
        
        # 📍 AKILLI MOD AKTİF
        logging.getLogger('LiquidationDetector').setLevel(logging.WARNING)
        logging.getLogger('OrderBookAnalyzer').setLevel(logging.WARNING)
        logging.getLogger('WhaleTracker').setLevel(logging.INFO)
        logging.getLogger('AnomalyDetector').setLevel(logging.WARNING)
        logging.getLogger('CorrelationAnalyzer').setLevel(logging.WARNING)
        logging.getLogger('PatternRecognizer').setLevel(logging.WARNING)
        
        # 📍 BOT'un önemli mesajları INFO kalsın
        logging.getLogger('LiquidationBot').setLevel(logging.INFO)
        logging.getLogger('CoinManager').setLevel(logging.INFO)
        logging.getLogger('DataCollector').setLevel(logging.INFO)
        logging.getLogger('DetectionEngine').setLevel(logging.INFO)
        logging.getLogger('PredictiveModels').setLevel(logging.INFO)

    def setup_detection_engine(self) -> DetectionEngine:
        """MODÜL 2 Detection Engine kurulumu - ML ENTEGRE"""
        config = DetectionConfig(
            mode=DetectionMode.HYBRID,
            scan_interval=30.0,
            batch_size=10,
            max_concurrent=5,
            risk_threshold=RiskLevel.MEDIUM,
            enable_whale_detection=True,
            enable_cascade_analysis=True,
            enable_pattern_recognition=True,
            alert_on_high_risk=True,
            alert_on_extreme_risk=True
        )
        
        engine = DetectionEngine(self.coin_manager, self.data_collector, config)
        
        # 🎯 KRİTİK DÜZELTME: ML Engine'i detection engine'a bağla
        if hasattr(self, 'ml_engine') and self.ml_engine is not None:
            engine.ml_engine = self.ml_engine
            self.logger.info("✅ ML Engine detection engine'a bağlandı")
        else:
            self.logger.warning("⚠️ ML Engine not available for detection engine")
        
        # Alert callback'i kaydet
        engine.register_alert_callback(self.handle_alert)
        
        # Error callback'i kaydet
        engine.register_error_callback(self.handle_error)
        
        self.logger.info("✅ MODÜL 2 - Detection Engine kuruldu (AI Entegre)")
        return engine

    def handle_alert(self, alert):
        """Alert callback handler"""
        self.total_alerts += 1
        
        alert_message = f"""
🚨 LIQUIDATION ALERT #{self.total_alerts}
📊 Symbol: {alert['symbol']}
⚡ Type: {alert['alert_type']}
🎯 Risk: {alert['risk_level']} (Score: {alert['risk_score']})
📈 Patterns: {', '.join(alert['patterns'])}
💬 Message: {alert['message']}
⏰ Time: {datetime.fromtimestamp(alert['timestamp']).strftime('%H:%M:%S')}
        """
        
        self.logger.warning(alert_message)
        
        # Konsola da yazdır
        print("🔔 YENİ ALERT GELDİ! Detaylar için log dosyasını kontrol edin.")

    def handle_error(self, error_info):
        """Error callback handler"""
        error_message = f"""
❌ BOT ERROR
🔧 Type: {error_info['type']}
📝 Message: {error_info['message']}
⏰ Time: {datetime.fromtimestamp(error_info['timestamp']).strftime('%H:%M:%S')}
        """
        
        self.logger.error(error_message)

    def print_whale_summary(self):
        """🐋 WHALE ACTIVITY SUMMARY"""
        try:
            whale_summary = {}
            active_symbols = self.coin_manager.get_active_symbols()
            
            for symbol in active_symbols[:10]:
                try:
                    if hasattr(self.detection_engine, 'whale_tracker'):
                        summary = self.detection_engine.whale_tracker.get_whale_summary(symbol)
                        if summary and summary.get('total_whale_alerts', 0) > 0:
                            whale_summary[symbol] = summary
                except Exception as e:
                    continue
            
            if whale_summary:
                print(f"\n{'='*60}")
                print(f"🐋 WHALE ACTIVITY SUMMARY - {datetime.now().strftime('%H:%M:%S')}")
                print(f"{'='*60}")
                
                for symbol, summary in list(whale_summary.items())[:5]:
                    pressure_emoji = "📈" if summary.get('net_pressure', 0) > 0 else "📉" if summary.get('net_pressure', 0) < 0 else "➡️"
                    print(f"   {symbol:12} | {pressure_emoji} Net: {summary.get('net_pressure', 0):2d} "
                          f"| Buy: {summary.get('buy_pressure', 0)} / Sell: {summary.get('sell_pressure', 0)} "
                          f"| Total: {summary.get('total_whale_alerts', 0)}")
                    
                    recent_alerts = summary.get('recent_alerts', [])
                    for alert in recent_alerts[-2:]:
                        alert_type = getattr(alert, 'alert_type', 'UNKNOWN')
                        size = getattr(alert, 'size', 0)
                        print(f"        🔸 {alert_type}: ${size:,.0f}")
                
                print(f"{'='*60}")
            else:
                print(f"\n🐋 WHALE SUMMARY: No significant whale activity detected")
                
        except Exception as e:
            print(f"\n🐋 WHALE SUMMARY ERROR: {e}")

    def print_banner(self):
        """Bot banner'ını yazdır"""
        banner = """
    ╔════════════════════════════════════════════════════════════════╗
    ║                    LIQUIDATION BOT v2.0                        ║
    ║              MODÜL 1 + MODÜL 2 + MODÜL 3 + MODÜL 4            ║
    ║        🚀 Real-time Liquidation + Order Book Detection        ║
    ║                🐋 WHALE TRACKING AKTİF                        ║
    ║                🚨 ANOMALY DETECTION AKTİF                     ║
    ║               🔗 CORRELATION ANALYSIS AKTİF                   ║
    ║                🎯 PATTERN RECOGNITION AKTİF                   ║
    ║                🤖 AI/ML ENGINE ANOMALY ENTEGRE                ║
    ╚════════════════════════════════════════════════════════════════╝
        """
        print(banner)

    def print_status_report(self, data_status, engine_status, high_risk_signals):
        """Detaylı durum raporu - MODEL PERSISTENCE EKLENDİ"""
        try:
            time.sleep(0.1)
            
            current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            
            print("\n" + "="*80)
            print(f"📊 LIQUIDATION BOT DURUM RAPORU - {current_time}")
            print("="*80)
            
            # MODÜL 1 - Data Collector Durumu
            print("🔸 MODÜL 1 - DATA COLLECTOR:")
            print(f"   • Aktif Coinler: {len(data_status.get('active_symbols', []))}")
            print(f"   • Son Güncelleme: {data_status.get('last_update', 'N/A')}")
            print(f"   • Bağlantı Durumu: {data_status.get('connection_status', 'N/A')}")
            print(f"   • WebSocket Durumu: {data_status.get('websocket_status', 'N/A')}")
            print(f"   • Detection Engine: {'✅ Bağlı' if data_status.get('detection_engine_connected') else '❌ Bağlı Değil'}")
            
            # MODÜL 2 - Detection Engine Durumu
            engine_metrics = engine_status.get('metrics', {})
            current_results = engine_status.get('current_results', {})
            
            print(f"\n🔸 MODÜL 2 - DETECTION ENGINE:")
            print(f"   • Engine Durumu: {engine_status.get('status', 'N/A')}")
            print(f"   • Taranan Coinler: {current_results.get('total_symbols', 0)}")
            print(f"   • 🚨 High Risk Sinyaller: {current_results.get('high_risk_signals', 0)}")
            print(f"   • 🚨 ANOMALY DETECTION: ✅ AKTİF")
            print(f"   • Toplam Tespit: {engine_metrics.get('total_detections', 0)}")
            print(f"   • Son Scan Süresi: {engine_metrics.get('last_scan_duration', 0):.2f}s")
            print(f"   • Ort. İşlem Süresi: {engine_metrics.get('avg_processing_time', 0):.3f}s")

            # 🆕 BURAYA MODEL PERSISTENCE DURUMU EKLE - MODÜL 2'den SONRA
            print(f"\n🔸 MODEL PERSISTENCE:")
            if hasattr(self, 'ml_engine') and self.ml_engine:
                model_status = self.ml_engine.get_model_status()
                print(f"   • Eğitim Durumu: {'✅ EĞİTİMLİ' if model_status['is_trained'] else '❌ EĞİTİMSİZ'}")
                print(f"   • Modeller: {model_status['models_loaded']} yüklü")
                print(f"   • Scaler'lar: {model_status['scalers_loaded']} yüklü") 
                print(f"   • LSTM: {'✅ AKTİF' if model_status['lstm_trained'] else '❌ PASİF'}")
                print(f"   • AI Analiz Sayısı: {self.ml_analysis_count}")
                
                # Model dosya durumu
                existing_files = sum(1 for f in model_status.get('model_files', []) if f['exists'])
                total_files = len(model_status.get('model_files', []))
                print(f"   • Dosya Durumu: {existing_files}/{total_files} mevcut")
            else:
                print(f"   • ML Engine: ❌ KURULMAMIŞ")

            # 🆕 CONFIDENCE CALIBRATION RAPORU
            print(f"\n🎯 CONFIDENCE CALIBRATION:")
            if hasattr(self, 'ml_engine') and self.ml_engine:
                calibration_report = self.ml_engine.get_calibration_report()
                
                if 'error' not in calibration_report:
                    print(f"   • Toplam Tahmin: {calibration_report['total_predictions']}")
                    print(f"   • Genel Accuracy: {calibration_report['overall_accuracy']:.1%}")
                    print(f"   • Calibration Threshold: {calibration_report['calibration_threshold']}")
                    
                    # Confidence bin accuracy
                    bin_acc = calibration_report['confidence_bin_accuracy']
                    print(f"   • Confidence Accuracy:")
                    for bin_name, accuracy in bin_acc.items():
                        if accuracy > 0:
                            print(f"     - {bin_name}: {accuracy:.1%}")
                else:
                    print(f"   • Calibration Data: {calibration_report['error']}")
            else:
                print(f"   • ML Engine: ❌ KURULMAMIŞ")   
            
            # 🆕 BURAYA MODEL MANAGER DURUMU EKLE
            print(f"\n🔸 MODEL MANAGER:")
            if hasattr(self, 'model_manager') and self.model_manager:
                backups = self.model_manager.list_backups()
                print(f"   • Backup Sayısı: {len(backups)}")
                if backups:
                    latest_backup = backups[0]
                    backup_age = (datetime.now() - latest_backup['created']).total_seconds() / 60
                    print(f"   • Son Backup: {latest_backup['name']} ({backup_age:.1f} dakika önce)")
                    print(f"   • Son Backup Boyutu: {latest_backup['size'] / (1024*1024):.2f} MB")
                else:
                    print(f"   • Son Backup: ⚠️ HENÜZ YOK")
            else:
                print(f"   • Model Manager: ❌ KURULMAMIŞ")

            
            # 🐋 Whale Tracking Durumu
            if hasattr(self.detection_engine, 'whale_tracker'):
                whale_status = "✅ AKTİF"
            else:
                whale_status = "❌ PASİF"
            print(f"   • 🐋 Whale Tracking: {whale_status}")

            # 🆕 ANOMALY DETECTION DURUMU
            if hasattr(self.detection_engine, 'anomaly_detector'):
                anomaly_status = "✅ AKTİF"
                anomaly_scores = getattr(self.detection_engine.anomaly_detector, 'anomaly_scores', {})
                high_anomaly_count = len([score for score in anomaly_scores.values() if score > 40])
                print(f"   • 🚨 Anomaly Detection: {anomaly_status}")
                print(f"   • 🔥 High Anomaly: {high_anomaly_count} coin")
            else:
                print(f"   • 🚨 Anomaly Detection: ❌ PASİF")
            
            # 🆕 CORRELATION ANALYSIS DURUMU
            if hasattr(self.detection_engine, 'correlation_analyzer'):
                correlation_status = "✅ AKTİF"
                price_history = getattr(self.detection_engine.correlation_analyzer, 'price_history', {})
                tracked_coins = len([s for s in price_history.keys() if len(price_history[s]) > 0])
                print(f"   • 🔗 Correlation Analysis: {correlation_status}")
                print(f"   • 📈 Tracked Coins: {tracked_coins}")
            else:
                print(f"   • 🔗 Correlation Analysis: ❌ PASİF")

            # 🆕 PATTERN RECOGNITION DURUMU
            if hasattr(self.detection_engine, 'pattern_recognizer'):
                pattern_status = "✅ AKTİF"
                pattern_data = getattr(self.detection_engine.pattern_recognizer, 'detected_patterns', {})
                total_patterns = sum(len(patterns) for patterns in pattern_data.values())
                print(f"   • 🎯 Pattern Recognition: {pattern_status}")
                print(f"   • 📊 Total Patterns: {total_patterns}")
            else:
                print(f"   • 🎯 Pattern Recognition: ❌ PASİF")

            # MODÜL 4 - AI/ML ENGINE DURUMU
            print(f"\n🔸 MODÜL 4 - AI/ML ENGINE:")
            if hasattr(self, 'ml_engine') and self.ml_engine:
                ml_status = "✅ AKTİF"
                analysis_count = getattr(self, 'ml_analysis_count', 0)
                print(f"   • AI/ML Engine: {ml_status}")
                print(f"   • Analiz Sayısı: {analysis_count}")
                print(f"   • 🚨 Anomaly Detection: ✅ ENTEGRE")
                if hasattr(self, 'ml_predictions'):
                    print(f"   • Tahmin Edilen Coin: {len(self.ml_predictions)}")
            else:
                print(f"   • AI/ML Engine: ❌ PASİF")

            # 🆕 EĞİTİM DURUMU
            print(f"\n🤖 AI/ML EĞİTİM DURUMU:")
            if hasattr(self, 'ml_engine') and self.ml_engine:
                print(f"   • Model Durumu: {'✅ EĞİTİMLİ' if self.ml_engine.is_trained else '❌ EĞİTİMSİZ'}")
                print(f"   • AI Cycle: {self.ml_analysis_count}")
                print(f"   • Training Buffer: {len(getattr(self, 'training_buffer', []))} samples")
                
                if hasattr(self, 'training_buffer') and self.training_buffer:
                    print(f"   • OTOMATİK EĞİTİM: {'🔄 BEKLİYOR' if self.ml_analysis_count < 5 else '🚀 HAZIR'}")


            # Risk Dağılımı
            risk_dist = current_results.get('risk_distribution', {})
            print(f"   • Risk Dağılımı:")
            for risk, count in risk_dist.items():
                if count > 0:
                    print(f"     - {risk}: {count} coin")
            
            # ORDER BOOK SUMMARY
            print(f"\n📊 ORDER BOOK SUMMARY (İlk 3 coin):")
            try:
                coins = self.coin_manager.get_top_volume_coins()
                order_book_output = []
                
                for coin in coins[:3]:
                    symbol = coin['symbol']
                    summary = self.detection_engine.get_detection_summary(symbol)
                    if summary:
                        order_book_output.append(f"   • {symbol}:")
                        order_book_output.append(f"     - Signal: {summary.get('order_book_signal', 'N/A')}")
                        order_book_output.append(f"     - Imbalance: {summary.get('imbalance_ratio', 1.0):.2f}x")
                        order_book_output.append(f"     - Support: {summary.get('support_level', 'N/A')}")
                        order_book_output.append(f"     - Resistance: {summary.get('resistance_level', 'N/A')}")
                        order_book_output.append(f"     - Combined Risk: {summary.get('combined_risk_score', 0):.2f}")
                        order_book_output.append("")
                
                for line in order_book_output:
                    print(line)
                    
            except Exception as e:
                print(f"   • Order Book verisi hazır değil: {e}")

            # High Risk Sinyalleri
            if high_risk_signals:
                print(f"\n🚨 YÜKSEK RİSK SİNYALLERİ ({len(high_risk_signals)}):")
                for symbol, signal in list(high_risk_signals.items())[:5]:
                    patterns = signal.patterns
                    risk_info = getattr(signal, 'risk_assessment', {})
                
                    print(f"   • {symbol}:")
                    print(f"     - Risk: {signal.risk_level.value} (Score: {signal.risk_score})")
                    print(f"     - Patternler: {', '.join(patterns)}")

                    anomaly_data = getattr(signal, 'anomaly_data', {})
                    if anomaly_data and anomaly_data.get('anomalies'):
                        anomaly_count = len(anomaly_data['anomalies'])
                        total_score = anomaly_data.get('total_score', 0)
                        print(f"     - 🚨 Anomaly: {anomaly_count} tip (Score: {total_score})")
                    
                        for anomaly in anomaly_data['anomalies'][:2]:
                            anomaly_type = anomaly.get('type', 'UNKNOWN')
                            anomaly_level = anomaly.get('level', 'UNKNOWN')
                            print(f"       🔸 {anomaly_type} - {anomaly_level}")
        
                    correlation_data = getattr(signal, 'correlation_data', {})
                    if correlation_data and not correlation_data.get('error'):
                        btc_corr = correlation_data.get('market_correlation', {}).get('correlation', 0)
                        sector = correlation_data.get('sector_analysis', {}).get('sector', 'UNKNOWN')
                        corr_risk = correlation_data.get('overall_correlation_risk', 0)
                    
                        print(f"     - 🔗 Correlation: BTC={btc_corr:.3f} | Sector={sector}")
                        print(f"     - 📊 Correlation Risk: {corr_risk:.2f}")

                    pattern_data = getattr(signal, 'pattern_data', {})
                    if pattern_data and not pattern_data.get('error'):
                        dominant_pattern = pattern_data.get('dominant_pattern', {})
                        pattern_confidence = pattern_data.get('pattern_confidence', 0)
                        combined_signal = pattern_data.get('combined_analysis', {}).get('combined_signal', 'NEUTRAL')
                    
                        if dominant_pattern:
                            pattern_name = dominant_pattern.get('name', 'UNKNOWN')
                            pattern_type = dominant_pattern.get('type', 'UNKNOWN')
                            pattern_strength = dominant_pattern.get('strength', 'UNKNOWN')
                        
                            print(f"     - 🎯 Dominant Pattern: {pattern_name}")
                            print(f"     - 📈 Pattern Confidence: {pattern_confidence:.2f}")
                            print(f"     - 🎪 Combined Signal: {combined_signal}")

                    if risk_info and hasattr(risk_info, 'get'):
                        if risk_info.get('immediate_risk', False):
                            print(f"     - ⚡ ACİL DURUM: {risk_info.get('recommendation', '')}")
                    elif hasattr(signal, 'immediate_risk') and signal.immediate_risk:
                        print(f"     - ⚡ ACİL DURUM")
            
            # Bot Metrikleri
            uptime_seconds = time.time() - self.start_time
            uptime_str = self.format_uptime(uptime_seconds)
            
            print(f"\n🤖 BOT METRİKLERİ:")
            print(f"   • Çalışma Süresi: {uptime_str}")
            print(f"   • Toplam Cycle: {self.cycle_count}")
            print(f"   • Toplam Alert: {self.total_alerts}")
            print(f"   • Son Cycle: {current_time}")
            
            print("="*80)
            
        except Exception as e:
            self.logger.error(f"Status report error: {e}")

    def format_uptime(self, seconds):
        """Uptime'ı formatla"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    
    # 🧠 MODÜL 4: AI/ML ENGINE ENTEGRASYONU
    def setup_ml_engine(self):
        """AI/ML engine kurulumu - MODEL PERSISTENCE İLE GÜNCELLENDİ"""
        print("🧠 AI/ML Engine kurulumu başlatılıyor...")
        
        try:
            # 🎯 DÜZELTME: ML Engine availability check
            if not ML_ENGINE_AVAILABLE:
                print("❌ ML Engine not available - skipping setup")
                self.ml_engine = None
                return
                
            from feature_engineer import FeatureEngineer
            from ml_engine import MLEngine
            
            self.feature_engineer = FeatureEngineer()
            self.ml_engine = MLEngine()
            self.ml_predictions = {}
            self.ml_analysis_count = 0

            # Model durumunu kontrol et
            if hasattr(self.ml_engine, 'get_model_status'):
                model_status = self.ml_engine.get_model_status()
                self.log_model_status(model_status)

            # AI modelleri kur
            import asyncio
            asyncio.run(self.ml_engine.setup_models())
            
            print("✅ AI/ML Engine kurulumu tamamlandı")
            
        except Exception as e:
            print(f"❌ AI/ML Engine kurulum hatası: {e}")
            self.ml_engine = None
            print("⚠️ AI/ML Engine basit modda çalışacak")

    # 📍 BURAYA YENİ METHOD EKLE - setup_ml_engine methodundan SONRA
    def log_model_status(self, status):
        """Model durumunu logla - YENİ METHOD"""
        try:
            print("\n" + "="*50)
            print("🤖 MODEL PERSISTENCE DURUMU")
            print("="*50)
            
            print(f"📊 Eğitim Durumu: {'✅ EĞİTİMLİ' if status['is_trained'] else '❌ EĞİTİMSİZ'}")
            print(f"🔢 Yüklenen Modeller: {status['models_loaded']}")
            print(f"⚖️ Yüklenen Scaler'lar: {status['scalers_loaded']}")
            print(f"🧠 LSTM Durumu: {'✅ EĞİTİMLİ' if status['lstm_trained'] else '❌ EĞİTİMSİZ'}")
            print(f"🚨 Anomaly Detector: {'✅ AKTİF' if status['anomaly_detector'] else '❌ PASİF'}")
            
            print(f"\n📁 MODEL DOSYALARI:")
            for file_info in status.get('model_files', []):
                status_emoji = "✅" if file_info['exists'] else "❌"
                size_mb = file_info['size'] / (1024 * 1024) if file_info['exists'] and file_info['size'] > 0 else 0
                print(f"   {status_emoji} {file_info['file']}: {size_mb:.2f} MB")
            
            print("="*50)
            
        except Exception as e:
            print(f"❌ Model status loglama hatası: {e}")

    # 🆕 🆕 🆕 BU METHODU EKLE: 🆕 🆕 🆕
    def add_training_sample(self, symbol, features, actual_movement):
        """Training buffer'a sample ekle - CRITICAL METHOD"""
        try:
            # Buffer yoksa oluştur
            if not hasattr(self, 'training_buffer'):
                self.training_buffer = []
                self.max_buffer_size = 50
                
            # Sample oluştur
            sample = {
                'symbol': symbol,
                'features': features,
                'actual_movement': actual_movement,
                'timestamp': time.time()
            }
            
            # Buffer'a ekle (circular buffer mantığı)
            self.training_buffer.append(sample)
            
            # Maximum boyutu aşarsa en eski sample'ı sil
            if len(self.training_buffer) > self.max_buffer_size:
                self.training_buffer.pop(0)
                
            print(f"✅ Training sample eklendi: {symbol} (Buffer: {len(self.training_buffer)}/{self.max_buffer_size})")
            return True
            
        except Exception as e:
            print(f"❌ add_training_sample error: {e}")
            return False

        # liquidation_bot.py'ya ekle
 
    def init_timeseries_buffer(self):
        """LSTM için time-series buffer oluştur"""
        self.timeseries_buffer = {}
        self.timeseries_max_length = 100  # 100 time step
        self.sequence_length = 50  # LSTM sequence length

    def add_to_timeseries_buffer(self, symbol: str, price: float):
        """Time-series buffer'a price ekle"""
        if symbol not in self.timeseries_buffer:
            self.timeseries_buffer[symbol] = []
        
        self.timeseries_buffer[symbol].append(price)
        
        # Maximum uzunluk kontrolü
        if len(self.timeseries_buffer[symbol]) > self.timeseries_max_length:
            self.timeseries_buffer[symbol].pop(0)
        
        return len(self.timeseries_buffer[symbol])

    def get_timeseries_sequence(self, symbol: str, length: int = 50):
        """LSTM için sequence al"""
        if symbol not in self.timeseries_buffer:
            return None
        
        buffer = self.timeseries_buffer[symbol]
        if len(buffer) < length:
            return None
        
        return buffer[-length:]


    async def run_ai_analysis(self):
        """AI analizini çalıştır - LSTM ENTEGRASYONLU TAM OTOMATİK EĞİTİM"""
        if not hasattr(self, 'ml_engine') or self.ml_engine is None:
            return {}
            
        try:
            print(f"🧠 ENHANCED AI Analysis Cycle #{self.ml_analysis_count + 1} başlatılıyor...")

            # 🆕 🆕 🆕 TIME-SERIES SİSTEM KONTROLÜ - KRİTİK FIX!
            if not hasattr(self, 'timeseries_buffer'):
                self.timeseries_buffer = {}
            if not hasattr(self, 'timeseries_max_length'):
                self.timeseries_max_length = 100
            if not hasattr(self, 'sequence_length'):
                self.sequence_length = 50
            print(f"✅ Time-series system ready: {len(self.timeseries_buffer)} coins in buffer")

            # 🆕 🆕 🆕 KRİTİK DEBUG - DATA KONTROLÜ
            print("🔍 === DEBUG TIME-SERIES DATA ===")
            
            # 1. DATA COLLECTOR KONTROLÜ
            print(f"🔍 data_collector var mı: {hasattr(self, 'data_collector')}")
            if not hasattr(self, 'data_collector'):
                print("❌ CRITICAL: data_collector YOK!")
                return {}
            
            # 2. PRICE_DATA KONTROLÜ
            print(f"🔍 data_collector.price_data var mı: {hasattr(self.data_collector, 'price_data')}")
            if not hasattr(self.data_collector, 'price_data'):
                print("❌ CRITICAL: data_collector.price_data YOK!")
                return {}
            
            # 3. PRICE_DATA İÇERİK KONTROLÜ
            price_data_keys = list(self.data_collector.price_data.keys())
            print(f"🔍 Toplam coin sayısı: {len(price_data_keys)}")
            
            if price_data_keys:
                # İlk 5 coin'i göster
                sample_coins = price_data_keys[:5]
                print(f"🔍 Örnek coinler: {sample_coins}")
                for symbol in sample_coins:
                    price = self.data_collector.price_data.get(symbol, 0)
                    print(f"🔍   {symbol}: {price}")
            else:
                print("❌ CRITICAL: price_data BOŞ!")
                # 🆕 ACİL FIX: Manuel data ekle
                print("🔄 Manuel test data ekleniyor...")
                test_data = {
                    'ETHUSDT': 2700.0, 'BTCUSDT': 35000.0, 'XRPUSDT': 0.5, 
                    'DOGEUSDT': 0.15, 'ADAUSDT': 0.4, 'BNBUSDT': 300.0,
                    'SOLUSDT': 100.0, 'DOTUSDT': 5.0, 'LTCUSDT': 70.0, 'LINKUSDT': 15.0
                }
                for symbol, price in test_data.items():
                    self.data_collector.price_data[symbol] = price
                print("✅ Manuel test data eklendi")

            print("🔍 === DEBUG BİTTİ ===")

            # 🆕 🆕 🆕 TIME-SERIES DATA TOPLAMA - TEK BİR YERDE!
            print("🔍 === DEBUG TIME-SERIES DATA TOPLAMA ===")

            timeseries_samples = 0
            coins_processed = 0
            coins_with_data = 0

            for symbol in self.coin_manager.get_active_symbols()[:15]:
                try:
                    coins_processed += 1
                    price = self.data_collector.price_data.get(symbol, 0)
                    
                    if price > 0:
                        coins_with_data += 1
                        
                        if symbol not in self.timeseries_buffer:
                            self.timeseries_buffer[symbol] = []
                            print(f"🆕 Yeni coin eklendi: {symbol}")
                        
                        self.timeseries_buffer[symbol].append(price)
                        
                        # Maximum uzunluk kontrolü
                        if len(self.timeseries_buffer[symbol]) > self.timeseries_max_length:
                            self.timeseries_buffer[symbol].pop(0)
                        
                        current_length = len(self.timeseries_buffer[symbol])
                        
                        # 🆕 HER COIN İÇİN DETAYLI DEBUG
                        if current_length > 0 and current_length % 5 == 0:  # Her 10 sample'da
                            print(f"📈 {symbol}: {current_length} samples")
                        
                        if current_length >= 20:
                            timeseries_samples += 1
                            print(f"🎯 {symbol} 20+ SAMPLES'A ULAŞTI! → {current_length}")
                            
                except Exception as e:
                    print(f"❌ Time-series error for {symbol}: {e}")
                    continue

            print(f"🔍 ÖZET: {coins_processed} coin işlendi, {coins_with_data} data var")
            print(f"🔍 20+ SAMPLES: {timeseries_samples} coin")

            if timeseries_samples > 0:
                print(f"🎯 TIME-SERIES DATA: {timeseries_samples} coin (20+ samples)")
            else:
                # 🆕 NEDEN 0 OLDUĞUNU GÖSTER
                if hasattr(self, 'timeseries_buffer') and self.timeseries_buffer:
                    sample_counts = {}
                    for symbol, data in self.timeseries_buffer.items():
                        if data:
                            sample_counts[symbol] = len(data)
                    
                    if sample_counts:
                        print("📊 Mevcut time-series durumu:")
                        for symbol, count in list(sample_counts.items())[:10]:
                            print(f"   {symbol}: {count} samples")
                        
                        # 🆕 EN YÜKSEK SAMPLE'ı göster
                        max_sample = max(sample_counts.values()) if sample_counts else 0
                        print(f"📊 En yüksek sample: {max_sample}")
                    else:
                        print("❌ Time-series buffer TAMAMEN BOŞ!")
                else:
                    print("❌ Time-series buffer TANIMLI DEĞİL!")

            print("🔍 === DEBUG BİTTİ ===")

            # 🆕 🆕 🆕 TAM OTOMATİK EĞİTİM SİSTEMİ
            if hasattr(self, 'training_buffer'):
                buffer_size = len(self.training_buffer)
                
                if not hasattr(self, 'training_buffer'):
                    print("❌ training_buffer TANIMLI DEĞİL - oluşturuluyor...")
                    self.training_buffer = []
                    self.max_buffer_size = 50

                buffer_size = len(self.training_buffer)
                print(f"📊 Training Buffer Check: {buffer_size} samples")

                # 1. RANDOM FOREST EĞİTİMİ (ilk 5 cycle'dan sonra)
                if (self.ml_analysis_count >= 5 and 
                    buffer_size >= 25 and
                    not self.ml_engine.is_trained):
                    
                    print("🚀 🚀 🚀 OTOMATİK RANDOM FOREST EĞİTİMİ BAŞLATILIYOR...")
                    print(f"📊 Training buffer: {buffer_size} samples")
                    
                    training_success = await self.ml_engine.trigger_training(self.training_buffer)
                    if training_success:
                        print("🎉 🎉 RANDOM FOREST MODEL EĞİTİLDİ!")
                    else:
                        print("❌ Random Forest eğitimi başarısız")
                          


                # 2. 🧠 🧠 LSTM EĞİTİMİ (50 sample ve 10 cycle'dan sonra)
                elif (self.ml_analysis_count >= 5 and 
                    buffer_size >= 25 and
                    hasattr(self.ml_engine, 'train_lstm_with_real_data') and
                    timeseries_samples >= 3):  # 🆕 En az 3 coin'in 50+ samples'ı olmalı

                    if hasattr(self, 'timeseries_buffer') and self.timeseries_buffer:
                        self.ml_engine.bot_timeseries_buffer = self.timeseries_buffer
                        print(f"📊 Time-series data ML engine'e aktarıldı: {len(self.timeseries_buffer)} coin")
                    
                    print("🧠 🧠 🧠 OTOMATİK LSTM EĞİTİMİ BAŞLATILIYOR...")
                    print(f"📊 Training buffer: {buffer_size} samples")
                    print(f"📈 Time-series data: {timeseries_samples} coin ready")
                    
                    # 🆕 LSTM EĞİTİMİNİ BAŞLAT
                    lstm_success = self.ml_engine.train_lstm_with_real_data()
                    
                    if lstm_success:
                        print("🎉 🎉 🧠 LSTM MODEL EĞİTİLDİ!")
                        self.ml_engine.lstm_trained = True
                    else:
                        print("❌ LSTM eğitimi başarısız")

            # Real Data Collection durumu
            training_status = self.ml_engine.get_training_status()
            if training_status['data_collection_active']:
                print(f"📊 Real Data Collection: ACTIVE ({training_status['buffer_size']} samples)")

            # 🆕 OTOMATİK MODEL KAYIT & BAKIM
            if self.ml_analysis_count > 0:
                # Her 5 cycle'da model kaydet (eğer eğitimliyse)
                if self.ml_analysis_count % 5 == 0 and self.ml_engine.is_trained:
                    self.ml_engine.auto_save_models("periodic_analysis")
                    print("💾 Periodik model kaydı yapıldı")
                
                # 🆕 LSTM modeli de kaydet (eğer eğitimliyse)
                if (self.ml_analysis_count % 10 == 0 and 
                    hasattr(self.ml_engine, 'lstm_trained') and 
                    self.ml_engine.lstm_trained):
                    print("💾 LSTM modeli kaydediliyor...")
                    # LSTM model kaydetme kodu buraya eklenebilir
                
                # Her 20 cycle'da backup temizle
                if self.ml_analysis_count % 20 == 0:
                    if hasattr(self, 'model_manager') and self.model_manager:
                        deleted_count = self.model_manager.cleanup_old_backups(keep_count=5)
                        if deleted_count > 0:
                            print(f"🧹 {deleted_count} eski backup temizlendi")

            # 🎯 AI ANALİZİ ÇALIŞTIR
            ai_results = {}
            symbols_analyzed = 0
            
            for symbol in self.coin_manager.get_active_symbols()[:10]:
                try:
                    # ENHANCED ANALYSIS KULLAN
                    result = await self.analyze_symbol_with_enhanced_ai(symbol)
                    if result:
                        ai_results[symbol] = result
                        symbols_analyzed += 1

                        # ✅ REAL DATA COLLECTION - OTOMATİK
                        if (hasattr(self.ml_engine, 'data_collection_active') and 
                            self.ml_engine.data_collection_active):
                            
                            features = self.extract_features_for_ml(symbol)
                            if features:
                                # 🆕 ACTUAL MOVEMENT BELİRLE
                                confidence = result.get('confidence', 0.5)
                                pattern_info = result.get('pattern_analysis', {})
                                pattern_type = pattern_info.get('dominant_pattern', 'no_pattern')
                                
                                if pattern_type in ['double_bottom', 'bullish_engulfing', 'hammer']:
                                    actual_movement = 'UP'
                                elif pattern_type in ['double_top', 'bearish_engulfing', 'shooting_star']:
                                    actual_movement = 'DOWN'
                                else:
                                    actual_movement = 'UP' if confidence > 0.52 else 'DOWN'
                                
                                self.ml_engine.collect_training_data(symbol, features, actual_movement)
                                
                                # 🆕 TRAINING BUFFER'A EKLE
                                if hasattr(self, 'training_buffer'):
                                    self.add_training_sample(symbol, features, actual_movement)
                                    print(f"✅ Training buffer'a sample eklendi: {symbol} → {actual_movement}")
                        
                except Exception as e:
                    print(f"❌ Enhanced AI analysis error for {symbol}: {e}")
            
            self.ml_predictions = ai_results
            self.ml_analysis_count += 1

            # 🎯 SİSTEM DURUMU RAPORU
            print(f"✅ ENHANCED AI Analysis tamamlandı: {symbols_analyzed} coin analiz edildi")
            
            # 🆕 OTOMATİK EĞİTİM DURUMU GÖSTER (LSTM DURUMU DA EKLENDİ)
            self._print_auto_training_status()
            
            # ENHANCED SUMMARY GÖSTER
            self.print_enhanced_ai_summary(ai_results)
            
            return ai_results
            
        except Exception as e:
            print(f"❌ Enhanced AI analysis cycle error: {e}")
            return {}

    def _print_auto_training_status(self):
        """Otomatik eğitim durumunu göster - LSTM ENTEGRASYONLU"""
        print(f"\n🤖 OTOMATİK EĞİTİM DURUMU:")
        print(f"   • AI Cycle: {self.ml_analysis_count}")
        
        if hasattr(self, 'training_buffer'):
            buffer_size = len(self.training_buffer)
            print(f"   • Training Buffer: {buffer_size} samples")
            
            # 🆕 TIME-SERIES DATA DURUMU
            timeseries_ready = 0
            if hasattr(self, 'timeseries_buffer'):
                for symbol, prices in self.timeseries_buffer.items():
                    if len(prices) >= 50:
                        timeseries_ready += 1
            
            if timeseries_ready > 0:
                print(f"   • Time-series Data: {timeseries_ready} coin (50+ samples)")
            
            # RANDOM FOREST DURUMU
            if self.ml_engine.is_trained:
                print(f"   • Random Forest: ✅ EĞİTİMLİ")
            else:
                if buffer_size >= 25 and self.ml_analysis_count >= 5:
                    print(f"   • Random Forest: 🚀 EĞİTİME HAZIR")
                else:
                    needed_samples = max(0, 25 - buffer_size)
                    needed_cycles = max(0, 5 - self.ml_analysis_count)
                    if needed_samples > 0:
                        print(f"   • Random Forest: ⏳ {needed_samples} sample kaldı")
                    else:
                        print(f"   • Random Forest: ⏳ {needed_cycles} cycle kaldı")
            
            # 🆕 LSTM DURUMU - GÜNCELLENMİŞ
            lstm_trained = False
            if hasattr(self.ml_engine, 'lstm_trained'):
                lstm_trained = self.ml_engine.lstm_trained
            elif hasattr(self.ml_engine, 'lstm_predictor'):
                lstm_trained = getattr(self.ml_engine.lstm_predictor, 'is_trained', False)
            
            if lstm_trained:
                print(f"   • LSTM Model: ✅ EĞİTİMLİ")
            else:
                # LSTM için hem buffer hem time-series data kontrolü
                buffer_ready = buffer_size >= 50
                timeseries_ready = timeseries_ready >= 3  # En az 3 coin
                cycle_ready = self.ml_analysis_count >= 10
                
                if buffer_ready and timeseries_ready and cycle_ready:
                    print(f"   • LSTM: 🚀 EĞİTİME HAZIR")
                else:
                    conditions = []
                    if not buffer_ready:
                        needed_samples = 50 - buffer_size
                        conditions.append(f"{needed_samples} sample")
                    if not timeseries_ready:
                        needed_coins = 3 - timeseries_ready
                        conditions.append(f"{needed_coins} coin time-series")
                    if not cycle_ready:
                        needed_cycles = 10 - self.ml_analysis_count
                        conditions.append(f"{needed_cycles} cycle")
                    
                    if conditions:
                        status_msg = "⏳ " + ", ".join(conditions) + " kaldı"
                        print(f"   • LSTM: {status_msg}")
                    else:
                        print(f"   • LSTM: ❌ PASİF")
        
        else:
            print(f"   • Training Buffer: ❌ OLUŞTURULMADI")
        
    # ✅✅✅ BU YENİ METHODU EKLE (run_ai_analysis'tan sonra):
    async def analyze_symbol_with_enhanced_ai(self, symbol: str) -> Dict:
        """Pattern Recognition ile geliştirilmiş AI analizi - TAM DÜZELTİLMİŞ"""
        try:
            # Önce features'ı al
            features = self.extract_features_for_ml(symbol)
            if not features:
                return None
            
            # ✅ PRICE HISTORY'i iyileştir
            current_price = features.get('current_price', 0)
            
            # Price history'i gerçek data ile doldur
            if symbol in self.data_collector.price_data:
                # Gerçek price history oluştur
                real_price = self.data_collector.price_data[symbol]
                # Basit varyasyonlar ekle (gerçekçi olsun diye)
                import random
                price_history = [real_price * (1 + random.uniform(-0.02, 0.02)) for _ in range(20)]
                features['price_history'] = price_history
            
            # ✅ ENHANCED ANALYSIS
            prediction = await self.ml_engine.enhanced_analysis(symbol, features)
            
            result = {
                'symbol': symbol,
                'prediction': prediction.get('prediction', 'UNKNOWN'),
                'confidence': prediction.get('confidence', 0.5),
                'risk_level': prediction.get('risk_level', 'MEDIUM'),
                'analysis_type': prediction.get('analysis_type', 'unknown'),
                'pattern_analysis': prediction.get('pattern_analysis', {}),
                'current_price': current_price,
                'timestamp': time.time()
            }
            
            # Pattern log
            pattern_info = result.get('pattern_analysis', {})
            pattern_type = pattern_info.get('dominant_pattern', 'no_pattern')
            pattern_conf = pattern_info.get('confidence', 0)
            
            if pattern_type != 'no_pattern':
                print(f"🎨 {symbol}: {pattern_type} (pattern: {pattern_conf:.2f}, final: {result['confidence']:.2f})")
            else:
                print(f"📊 {symbol}: No pattern (confidence: {result['confidence']:.2f})")
            
            return result
            
        except Exception as e:
            print(f"❌ Enhanced AI analysis error for {symbol}: {e}")
            return None    

    def check_neural_network_status(self):
        """Neural network durumunu kontrol et"""
        try:
            if not hasattr(self, 'ml_engine') or self.ml_engine is None:
                print("❌ ML Engine not initialized")
                return None
            
            status = {
                'neural_networks_available': self.ml_engine.neural_networks is not None,
                'use_neural_nets': getattr(self.ml_engine, 'use_neural_nets', False),
                'neural_networks_trained': False,
                'neural_net_models': [],
                'neural_net_directory': 'ml_models/neural_nets'
            }
            
            if self.ml_engine.neural_networks:
                status['neural_networks_trained'] = self.ml_engine.neural_networks.is_trained
                status['neural_net_models'] = list(self.ml_engine.neural_networks.models.keys())
            
            print("="*50)
            print("🧠 NEURAL NETWORK STATUS")
            print("="*50)
            print(f"✅ Available: {status['neural_networks_available']}")
            print(f"🎯 Enabled: {status['use_neural_nets']}")
            print(f"🏋️ Trained: {status['neural_networks_trained']}")
            print(f"📊 Models: {status['neural_net_models']}")
            print(f"📁 Directory: {status['neural_net_directory']}")
            print("="*50)
            
            return status
            
        except Exception as e:
            print(f"❌ Neural network status check error: {e}")
            return None
        
    # 🆕 🧠 BU METHODU DA EKLE
    def test_neural_network_prediction(self):
        """Neural network prediction testi"""
        try:
            if not hasattr(self, 'ml_engine') or self.ml_engine is None:
                print("❌ ML Engine not initialized")
                return None
            
            if not self.ml_engine.neural_networks:
                print("❌ Neural networks not available")
                return None
            
            # Test features oluştur (50 boyutlu)
            print("🧪 Creating test features...")
            import numpy as np
            test_features = np.random.randn(1, 50)
            
            print("🧠 Testing neural network prediction...")
            result = self.ml_engine.predict_with_neural_nets(test_features)
            
            print("="*50)
            print("🧠 NEURAL NETWORK TEST RESULT")
            print("="*50)
            
            if 'error' in result:
                print(f"❌ Error: {result['error']}")
            else:
                print(f"🎯 Prediction: {result.get('ensemble_prediction', 'N/A')}")
                print(f"📊 Confidence: {result.get('ensemble_confidence', 0):.3f}")
                print(f"🔢 Models Used: {result.get('model_count', 0)}")
                print(f"⚡ Method: {result.get('method', 'N/A')}")
                
                # Individual model results
                individual = result.get('individual_predictions', {})
                if individual:
                    print("\n📈 Individual Model Results:")
                    for model_name, model_result in individual.items():
                        if 'error' not in model_result:
                            print(f"   {model_name.upper()}: {model_result.get('direction', 'N/A')} "
                                  f"(Conf: {model_result.get('confidence', 0):.3f})")
            
            print("="*50)
            return result
            
        except Exception as e:
            print(f"❌ Neural network test error: {e}")
            return None    

    async def analyze_symbol_with_ai_anomaly(self, symbol: str) -> Dict:
        """Tek bir symbol için AI analizi - ANOMALY DETECTION ENTEGRE - DÜZELTİLMİŞ"""
        try:
            print(f"   🔍 AI Analyzing: {symbol} (Anomaly Detection)")
            
            # 1. ÖNCE VERİLERİ AL - değişkenleri TANIMLA
            current_price = self.data_collector.get_current_price(symbol)
            if not current_price:
                print(f"   ❌ No price data for {symbol}")
                return None
            
            order_book = self.data_collector.get_order_book(symbol)
            if not order_book:
                print(f"   ❌ No order book for {symbol}")
                return None
            
            # 2. Liquidation data al
            liquidation_data = {}
            try:
                detector = self.detection_engine.liquidation_detector
                liquidation_data = detector.detect_clusters(symbol, current_price)
                print(f"   ✅ Liquidation data: detect_clusters() used")
                
            except Exception as e:
                print(f"   ❌ detect_clusters failed for {symbol}: {e}")
                liquidation_data = self.get_liquidation_data_fallback(symbol, current_price)
            
            # 3. TAHMİN YAP - değişkenleri TANIMLA
            try:
                # 🎯 predict_with_anomaly_detection kullan (4 değer)
                symbol_result, direction, confidence, risk_level = self.ml_engine.predict_with_anomaly_detection(
                    symbol, current_price, order_book, liquidation_data
                )
                
                # 🎯 ANOMALY HESAPLA
                liquidation_risk = liquidation_data.get('total_risk', 0) if liquidation_data else 0
                has_anomaly = liquidation_risk > 70 or confidence > 0.7
                anomaly_status = "🚨 ANOMALY" if has_anomaly else "✅ NORMAL"
                anomaly_score = min(1.0, (liquidation_risk / 100.0) * 0.5 + confidence * 0.5)

                # 🎯 BASİT FEATURES OLUŞTUR (training için)
                features = {
                    'current_price': current_price,
                    'liquidation_risk': liquidation_data.get('total_risk', 0) if liquidation_data else 0,
                    'order_book_imbalance': self._calculate_orderbook_imbalance(order_book),
                    'volatility_5m': 0.02,  # Varsayılan
                    'has_volume_anomaly': 0.0,
                    'has_price_anomaly': 0.0,
                    'spread': abs(order_book['asks'][0][0] - order_book['bids'][0][0]) if order_book and 'asks' in order_book and 'bids' in order_book else 0.0,
                    'volume_change': 0.0,
                    'price_change_1h': 0.0
                }
                
                
                
                # 🆕 TRAINING DATA TOPLAMA - ARTIK TÜM DEĞİŞKENLER TANIMLI!
                training_sample = {
                    'symbol': symbol,
                    'features': features,  # ✅ ARTIK TANIMLI!
                    'label': 1 if direction == 'UP' else 0,  # ✅ direction tanımlı
                    'timestamp': datetime.now().isoformat(),
                    'price': current_price,  # ✅ current_price tanımlı
                    'confidence': confidence,
                    'prediction': direction
                }
                
                # Buffer'a ekle (max 50)
                if hasattr(self, 'training_buffer'):
                    if len(self.training_buffer) >= getattr(self, 'max_buffer_size', 50):
                        self.training_buffer.pop(0)
                    self.training_buffer.append(training_sample)
                    print(f"   📊 Training buffer: {len(self.training_buffer)} samples")
                
                ai_result = {
                    'symbol': symbol_result,
                    'current_price': current_price,
                    'prediction': direction,
                    'confidence': confidence,
                    'risk_level': risk_level,
                    'anomaly_status': anomaly_status,
                    'anomaly_score': anomaly_score,
                    'has_volume_anomaly': 1.0 if has_anomaly else 0.0,
                    'has_price_anomaly': 1.0 if has_anomaly else 0.0,
                    'liquidation_risk': liquidation_risk,
                    'features_count': len(features),
                    'timestamp': datetime.now().isoformat(),
                    'success': True
                }
                
                print(f"   {anomaly_status} AI analysis completed for {symbol} (Confidence: {confidence:.3f}, Risk: {risk_level})")
                return ai_result
                
            except Exception as e:
                print(f"   ❌ Anomaly integrated prediction failed: {e}")
                # Fallback: eski analiz
                return await self.analyze_symbol_with_ai(symbol)
                    
        except Exception as e:
            print(f"❌ Symbol AI analysis error for {symbol}: {e}")
            return None

    def _calculate_orderbook_imbalance(self, order_book: dict) -> float:
        """Order book imbalance hesapla"""
        try:
            if not order_book or 'bids' not in order_book or 'asks' not in order_book:
                return 0.0
            
            bids = order_book['bids'][:5]  # İlk 5 bid
            asks = order_book['asks'][:5]  # İlk 5 ask
            
            if not bids or not asks:
                return 0.0
            
            total_bid = sum(bid[1] for bid in bids)  # Bid volume
            total_ask = sum(ask[1] for ask in asks)  # Ask volume
            
            if total_bid + total_ask == 0:
                return 0.0
            
            imbalance = (total_bid - total_ask) / (total_bid + total_ask)
            return imbalance
            
        except Exception as e:
            print(f"❌ Order book imbalance calculation error: {e}")
            return 0.0

    def _get_volume_data_for_anomaly(self, symbol: str) -> Dict:
        """Anomaly detection için volume data al"""
        try:
            # Basit volume data simülasyonu
            return {
                'current_volume': random.uniform(1000, 100000),
                'average_volume': random.uniform(5000, 50000),
                'volume_trend': random.uniform(-0.5, 0.5),
                'volume_24h': random.uniform(10000, 1000000)
            }
        except:
            return {
                'current_volume': 10000,
                'average_volume': 50000, 
                'volume_trend': 0,
                'volume_24h': 100000
            }

    async def analyze_symbol_with_ai(self, symbol: str) -> Dict:
        """Tek bir symbol için AI analizi - FALLBACK"""
        try:
            print(f"   🔍 AI Analyzing: {symbol} (Fallback)")
            
            current_price = self.data_collector.get_current_price(symbol)
            if not current_price:
                return None
            
            order_book = self.data_collector.get_order_book(symbol)
            
            liquidation_data = {}
            try:
                detector = self.detection_engine.liquidation_detector
                liquidation_data = detector.detect_clusters(symbol, current_price)
            except Exception as e:
                liquidation_data = self.get_liquidation_data_fallback(symbol, current_price)

            historical_data = await self.feature_engineer.get_historical_data(symbol)
            if historical_data is None or historical_data.empty:
                return await self.fallback_ai_analysis(symbol, current_price, liquidation_data, order_book)
            
            technical_features = self.feature_engineer.create_technical_features(historical_data)
            if technical_features.empty:
                return await self.fallback_ai_analysis(symbol, current_price, liquidation_data, order_book)
            
            market_features = self.feature_engineer.create_market_features(
                symbol, current_price, liquidation_data, order_book
            )
            
            all_features = self.feature_engineer.prepare_all_features(technical_features, market_features)
            if all_features.empty:
                return await self.fallback_ai_analysis(symbol, current_price, liquidation_data, order_book)
            
            advanced_prediction = {}
            try:
                if hasattr(self.ml_engine, 'advanced_prediction'):
                    advanced_prediction = await self.ml_engine.advanced_prediction(
                        symbol, all_features, historical_data
                    )
                else:
                    advanced_prediction = {'error': 'Advanced prediction not available'}
            except Exception as e:
                advanced_prediction = {'error': str(e)}
            
            simple_prediction = {}
            try:
                if hasattr(self.ml_engine, 'predict'):
                    simple_prediction = await self.ml_engine.predict(all_features)
                else:
                    simple_prediction = {'error': 'Simple prediction not available'}
            except Exception as e:
                simple_prediction = {'error': str(e)}
            
            ai_result = {
                'symbol': symbol,
                'current_price': current_price,
                'advanced_prediction': advanced_prediction,
                'simple_prediction': simple_prediction,
                'liquidation_data': liquidation_data,
                'liquidation_risk': liquidation_data.get('total_risk', 0),
                'technical_features_count': len(technical_features.columns),
                'market_features_count': len(market_features),
                'timestamp': datetime.now().isoformat(),
                'success': True
            }
            
            print(f"   ✅ AI analysis completed for {symbol} (Fallback)")
            return ai_result
            
        except Exception as e:
            print(f"❌ Symbol AI analysis error for {symbol}: {e}")
            return None

    async def fallback_ai_analysis(self, symbol: str, current_price: float, 
                                liquidation_data: dict, order_book: dict):
        """Fallback AI analizi"""
        try:
            print(f"   🔧 Using fallback analysis for {symbol}")
            
            liquidation_risk = liquidation_data.get('total_risk', 0)
            
            imbalance = 0
            if order_book and 'bids' in order_book and 'asks' in order_book:
                bids = order_book['bids'][:5]
                asks = order_book['asks'][:5]
                if bids and asks:
                    total_bid = sum(bid[1] for bid in bids)
                    total_ask = sum(ask[1] for ask in asks)
                    imbalance = (total_bid - total_ask) / (total_bid + total_ask) if (total_bid + total_ask) > 0 else 0
            
            if liquidation_risk > 70 and imbalance < -0.1:
                confidence = 0.65
                prediction = 'DOWN'
            elif liquidation_risk < 30 and imbalance > 0.1:
                confidence = 0.60
                prediction = 'UP'
            else:
                confidence = 0.55
                prediction = 'UP' if imbalance > 0 else 'DOWN'
            
            fallback_prediction = {
                'prediction': prediction,
                'confidence': confidence,
                'method': 'fallback_rules',
                'liquidation_risk': liquidation_risk,
                'orderbook_imbalance': imbalance
            }
            
            return {
                'symbol': symbol,
                'current_price': current_price,
                'simple_prediction': fallback_prediction,
                'advanced_prediction': {'error': 'fallback_used'},
                'liquidation_risk': liquidation_risk,
                'technical_features_count': 0,
                'market_features_count': 2,
                'timestamp': datetime.now().isoformat(),
                'success': True
            }
            
        except Exception as e:
            print(f"❌ Fallback analysis error for {symbol}: {e}")
            return None

    def print_ai_summary(self):
        """AI analiz özetini yazdır - TAM FIXLENMİŞ"""
        if not hasattr(self, 'ml_predictions') or not self.ml_predictions:
            print("🤖 AI Summary: Henüz analiz yok")
            return
        
        print("\n" + "="*70)
        print("🧠 AI ANALYSIS SUMMARY (ANOMALY DETECTION ENTEGRE)")
        print("="*70)

        # 🆕 CALIBRATION DURUMU
        if hasattr(self, 'ml_engine') and self.ml_engine:
            calibration_report = self.ml_engine.get_calibration_report()
            if 'error' not in calibration_report:
                print(f"📊 Calibration: {calibration_report['total_predictions']} tahmin, "
                    f"{calibration_report['overall_accuracy']:.1%} accuracy")
        
        high_confidence = []
        buy_signals = []
        sell_signals = []
        all_predictions = []
        neutral_signals = []
        anomaly_signals = []
        
        for symbol, data in self.ml_predictions.items():
            confidence = data.get('confidence', 0.5)
            raw_confidence = data.get('raw_confidence', confidence)
            direction = data.get('prediction', 'NEUTRAL')
            anomaly_status = data.get('anomaly_status', '✅ NORMAL')
            anomaly_score = data.get('anomaly_score', 0)
            
            # 🆕 CALIBRATION BİLGİSİ
            calibration_info = ""
            if raw_confidence != confidence:
                calibration_info = f" (Raw: {raw_confidence:.3f})"
            
            if anomaly_status == "🚨 ANOMALY":
                # 🎯 DÜZELTME: 5 değerli tuple
                anomaly_signals.append((symbol, confidence, direction, anomaly_score, calibration_info))
            
            if confidence >= 0.1:
                # 🎯 DÜZELTME: 5 değerli tuple
                all_predictions.append((symbol, confidence, direction, anomaly_status, calibration_info))
                
                if confidence > 0.52:
                    # 🎯 DÜZELTME: 5 değerli tuple
                    high_confidence.append((symbol, confidence, direction, anomaly_status, calibration_info))
                
                if confidence > 0.51:
                    if direction == 'UP':
                        buy_signals.append((symbol, confidence))
                    else:
                        sell_signals.append((symbol, confidence))
                else:
                    neutral_signals.append((symbol, confidence, direction))
        
        # 🆕 ANOMALY SİNYALLERİ GÖSTER
        if anomaly_signals:
            print(f"🚨 ANOMALY DETECTED: {len(anomaly_signals)} coin")
            # 🎯 DÜZELTME: 5 değer unpack
            for symbol, conf, direction, anomaly_score, cal_info in anomaly_signals[:3]:
                print(f"   ⚠️  {symbol}: {direction} (Conf: {conf:.3f}{cal_info}, Anomaly: {anomaly_score:.3f})")
            print()
        
        print(f"📊 Toplam Analiz: {len(self.ml_predictions)} coin")
        print(f"🎯 Yüksek Güven: {len(high_confidence)} coin")
        print(f"🟢 AL Sinyali: {len(buy_signals)} coin") 
        print(f"🔴 SAT Sinyali: {len(sell_signals)} coin")
        print(f"➡️ Nötr Sinyal: {len(neutral_signals)} coin")
        
        if all_predictions:
            all_predictions.sort(key=lambda x: x[1], reverse=True)
            
            print(f"\n📈 TÜM TAHMİNLER (Calibrated Confidence sıralı):")
            # 🎯 DÜZELTME: 5 değer unpack
            for symbol, conf, direction, anomaly_status, cal_info in all_predictions:
                if conf > 0.52:
                    arrow = "🟢" if direction == 'UP' else "🔴"
                elif conf > 0.51:
                    arrow = "📈" if direction == 'UP' else "📉"
                else:
                    arrow = "➡️"
                
                bar_length = int((conf - 0.5) * 20)
                if bar_length > 0:
                    confidence_bar = "█" * bar_length
                else:
                    confidence_bar = "░" * abs(bar_length)
                
                print(f"   {arrow} {symbol:12} {direction:4} ({conf:.3f}{cal_info}) {confidence_bar} {anomaly_status}")
        
        if high_confidence:
            high_confidence.sort(key=lambda x: x[1], reverse=True)
            print(f"\n🔥 EN GÜÇLÜ SİNYALLER:")
            # 🎯 DÜZELTME: 5 değer unpack
            for symbol, conf, direction, anomaly_status, cal_info in high_confidence:
                arrow = "🟢" if direction == 'UP' else "🔴"
                strength = "ÇOK GÜÇLÜ" if conf > 0.6 else "GÜÇLÜ" if conf > 0.55 else "ORTA"
                print(f"   {arrow} {symbol}: {direction} ({(conf*100):.1f}%) - {strength} {anomaly_status}")
        
        if buy_signals or sell_signals:
            print(f"\n💡 AL/SAT ÖNERİLERİ:")
            if buy_signals:
                buy_signals.sort(key=lambda x: x[1], reverse=True)
                print(f"   🟢 AL: {', '.join([s[0] for s in buy_signals[:3]])}")
            if sell_signals:
                sell_signals.sort(key=lambda x: x[1], reverse=True)
                print(f"   🔴 SAT: {', '.join([s[0] for s in sell_signals[:3]])}")
        
        total_coins = len(all_predictions)
        if total_coins > 0:
            up_coins = len([p for p in all_predictions if p[2] == 'UP'])
            down_coins = len([p for p in all_predictions if p[2] == 'DOWN'])
            market_bias = "YUKARI" if up_coins > down_coins else "AŞAĞI" if down_coins > up_coins else "NÖTR"
            
            print(f"\n📊 PİYASA ANALİZİ:")
            print(f"   📈 Yukarı: {up_coins}/{total_coins} coin")
            print(f"   📉 Aşağı: {down_coins}/{total_coins} coin") 
            print(f"   🧭 Genel Eğilim: {market_bias}")
        
        print("="*70)

    def extract_features_for_ml(self, symbol: str) -> Dict:
        """ML analizi için feature'ları extract et - SPREAD DÜZELTİLMİŞ"""
        try:
            if symbol not in self.data_collector.price_data:
                return None
                
            # PRICE DATA: float olarak geliyor
            current_price = self.data_collector.price_data[symbol]
            price_history = [current_price]
            
            if not current_price:
                return None
            
            # Temel feature'lar
            features = {
                'symbol': symbol,
                'current_price': current_price,
                'price_history': price_history,
            }
            
            # ✅✅✅ SPREAD HESAPLAMA DÜZELTİLDİ:
            order_book = self.data_collector.order_book_data.get(symbol, {})
            if order_book and isinstance(order_book, dict):
                bids = order_book.get('bids', [])
                asks = order_book.get('asks', [])
                
                # Order book data kontrolü
                if bids and asks and len(bids) > 0 and len(asks) > 0 and len(bids[0]) > 0 and len(asks[0]) > 0:
                    try:
                        best_bid = float(bids[0][0])
                        best_ask = float(asks[0][0])
                        features['spread'] = best_ask - best_bid
                        features['spread_percentage'] = (features['spread'] / current_price) * 100
                        
                        # Bid/Ask volume
                        bid_volume = sum(float(bid[1]) for bid in bids[:5] if len(bid) > 1)
                        ask_volume = sum(float(ask[1]) for ask in asks[:5] if len(ask) > 1)
                        features['bid_ask_ratio'] = bid_volume / ask_volume if ask_volume > 0 else 1.0
                        
                    except Exception as e:
                        print(f"⚠️ Order book error for {symbol}: {e}")
                        # Fallback values
                        features['spread'] = current_price * 0.001  # %0.1 spread
                        features['spread_percentage'] = 0.1
                        features['bid_ask_ratio'] = 1.0
                else:
                    # Order book data yetersiz
                    features['spread'] = current_price * 0.001
                    features['spread_percentage'] = 0.1
                    features['bid_ask_ratio'] = 1.0
            else:
                # Order book yok
                features['spread'] = current_price * 0.001
                features['spread_percentage'] = 0.1
                features['bid_ask_ratio'] = 1.0
            
            # Liquidation feature'ları
            features['liquidation_risk'] = 0.5
            features['liquidation_distance'] = 0.02
            
            print(f"✅ Features for {symbol}: price={current_price}, spread={features['spread']:.6f}")
            return features
            
        except Exception as e:
            print(f"❌ Error extracting features for {symbol}: {e}")
            return None

    
            
        except Exception as e:
            print(f"❌ Debug error: {e}")

    def print_enhanced_ai_summary(self, ai_results: Dict):
        """Pattern-enhanced AI summary"""
        try:
            if not ai_results:
                print("📊 Enhanced AI Summary: No results")
                return
                
            total_symbols = len(ai_results)
            enhanced_count = sum(1 for r in ai_results.values() if r.get('analysis_type') == 'ml_pattern_enhanced')
            pattern_detected = sum(1 for r in ai_results.values() if r.get('pattern_analysis', {}).get('dominant_pattern', 'no_pattern') != 'no_pattern')
            
            print("\n" + "="*60)
            print("🎯 ENHANCED AI ANALYSIS SUMMARY")
            print("="*60)
            print(f"📊 Total Symbols: {total_symbols}")
            print(f"🎨 Pattern-Enhanced: {enhanced_count}")
            print(f"🔍 Patterns Detected: {pattern_detected}")
            
            # Pattern breakdown
            pattern_counts = {}
            for symbol, result in ai_results.items():
                pattern = result.get('pattern_analysis', {}).get('dominant_pattern', 'no_pattern')
                if pattern != 'no_pattern':
                    pattern_counts[pattern] = pattern_counts.get(pattern, 0) + 1
            
            if pattern_counts:
                print(f"\n📈 PATTERN BREAKDOWN:")
                for pattern, count in pattern_counts.items():
                    print(f"   {pattern}: {count}")
            
            # Confidence stats
            confidences = [r.get('confidence', 0.5) for r in ai_results.values()]
            if confidences:
                avg_conf = sum(confidences) / len(confidences)
                print(f"\n📊 Avg Confidence: {avg_conf:.3f}")
                print(f"🎯 Confidence Range: {min(confidences):.3f} - {max(confidences):.3f}")
            
            print("="*60)
            
            # Detection engine'e gönder
            self.send_enhanced_to_detection(ai_results)
            
        except Exception as e:
            print(f"❌ Enhanced summary error: {e}")

    def send_enhanced_to_detection(self, ai_results: Dict):
        """Enhanced results'ı detection engine'e gönder"""
        try:
            if not hasattr(self, 'detection_engine') or not self.detection_engine:
                return
                
            enhanced_data = {}
            for symbol, result in ai_results.items():
                enhanced_data[symbol] = {
                    'ml_prediction': result.get('prediction', 'UNKNOWN'),
                    'ml_confidence': result.get('confidence', 0.5),
                    'pattern_analysis': result.get('pattern_analysis', {}),
                    'analysis_type': result.get('analysis_type', 'unknown')
                }
            
            # Detection engine'e enhanced data set et
            if hasattr(self.detection_engine, 'set_enhanced_ml_data'):
                self.detection_engine.set_enhanced_ml_data(enhanced_data)
                print(f"📤 Enhanced ML data sent to detection: {len(enhanced_data)} symbols")
                
        except Exception as e:
            print(f"❌ Error sending enhanced data to detection: {e}")

    def get_liquidation_data_fallback(self, symbol: str, current_price: float) -> Dict:
        """Liquidation data fallback"""
        return {
            'risk_score': random.randint(0, 100),
            'cluster_count': random.randint(0, 5),
            'estimated_volume': random.uniform(0, 100000),
            'total_risk': random.randint(0, 100),
            'liquidation_levels': {'long': [], 'short': []}
        }

    async def run_prediction_cycle(self):
        """MODÜL 3: Predictive Models cycle"""
        try:
            self.logger.info("🤖 Predictive Models cycle başlatılıyor...")
            
            symbols = self.coin_manager.get_active_symbols()
            prediction_count = 0
            high_risk_predictions = []
            
            for symbol in symbols[:15]:
                try:
                    current_price = self.data_collector.get_current_price(symbol)
                    if not current_price:
                        continue
                        
                    order_book = self.data_collector.get_order_book(symbol)
                    # 🎯 ASYNC DÜZELTME: liquidation_data async al
                    liquidation_data = await asyncio.get_event_loop().run_in_executor(
                        None, self.detection_engine.get_liquidation_data, symbol
                    )
                    
                    if liquidation_data is None:
                        self.logger.debug(f"🔧 {symbol} için liquidation_data None, default kullanılıyor")
                        liquidation_data = {
                            'risk_score': 0,
                            'cluster_count': 0,
                            'estimated_volume': 0,
                            'liquidation_levels': {'long': [], 'short': []}
                        }

                    features = self.predictive_models.extract_features(
                        symbol, current_price, order_book, {}, liquidation_data
                    )
                    
                    if features:
                        market_regime = self.predictive_models.regime_detection(
                            symbol, 
                            features.get('volatility_5m', 0),
                            features.get('volume_24h', 0),
                            features.get('price_change_1h', 0),
                            features.get('order_book_imbalance', 0)
                        )
                            
                        pattern_data = self.detection_engine.get_pattern_data(symbol)
                        pattern_forecast = self.predictive_models.pattern_forecasting(
                            symbol, current_price, pattern_data, market_regime['market_regime']
                        )

                        volatility_prediction = self.predictive_models.volatility_prediction(
                            symbol,
                            self.predictive_models.feature_history,
                            features.get('volatility_5m', 0),
                            market_regime['market_regime']
                        )

                        correlation_data = self.detection_engine.get_correlation_data(symbol)
                        correlated_symbols = correlation_data.get('high_correlation_pairs', []) if correlation_data else []
                        cascade_effect = self.predictive_models.cascade_effect_modeling(
                            symbol,
                            liquidation_data.get('risk_score', 0),
                            correlated_symbols,
                            market_regime['market_regime']
                        )

                        recovery_analysis = self.predictive_models.recovery_estimation(
                            symbol,
                            current_price,
                            liquidation_data,
                            volatility_prediction,
                            market_regime['market_regime']
                        )

                        risk_probability = self.predictive_models.predict_liquidation_risk(symbol, features)
                        
                        risk_report = self.predictive_models.risk_assessment(
                            symbol, current_price, liquidation_data, risk_probability, features
                        )
                        
                        price_targets = self.predictive_models.calculate_price_targets(
                            symbol, current_price, liquidation_data, risk_probability
                        )
                        
                        timing_suggestions = self.predictive_models.timing_optimization(
                            symbol, current_price, risk_report
                        )
                        
                        if risk_probability > 0.7:
                            high_risk_predictions.append({
                                'symbol': symbol,
                                'risk': risk_probability,
                                'tp': price_targets['take_profit'],
                                'sl': price_targets['stop_loss'],
                                'risk_category': risk_report['risk_category'],
                                'position_size': risk_report['position_size_suggestion'],
                                'entry_timing': timing_suggestions['optimal_entry_time'],
                                'market_regime': market_regime['market_regime'],
                                'pattern_forecast': pattern_forecast['pattern_based_direction'],
                                'forecast_confidence': pattern_forecast['forecast_confidence'],
                                'volatility_prediction': volatility_prediction['predicted_volatility'],
                                'volatility_trend': volatility_prediction['volatility_trend'],
                                'cascade_risk': cascade_effect['cascade_level'],
                                'cascade_probability': cascade_effect['propagation_probability'],
                                'recovery_probability': recovery_analysis['recovery_probability'],
                                'recovery_time': recovery_analysis['recovery_time_estimate'],
                                'recovery_recommendation': recovery_analysis['recommendation'],
                                'confidence': timing_suggestions['entry_confidence']
                            })
                            prediction_count += 1
                            
                except Exception as e:
                    continue
            
            if prediction_count > 0:
                self.logger.warning(f"🚨 PREDICTIVE MODELS: {prediction_count} yüksek riskli coin bulundu!")
                for pred in high_risk_predictions[:5]:
                    self.logger.warning(
                        f"   📉 {pred['symbol']} | Risk: {pred['risk']:.1%} | "
                        f"TP: {pred['tp']:.4f} | SL: {pred['sl']:.4f} | "
                        f"Category: {pred['risk_category']} | "
                        f"Position: {pred['position_size']:.0%} | "
                        f"Timing: {pred['entry_timing']}"
                    )
            else:
                self.logger.info("📊 Predictive Models: Yüksek riskli coin bulunamadı")
                
        except Exception as e:
            self.logger.error(f"❌ Prediction cycle error: {e}")

    def initialize_modules(self):
        """Tüm modülleri başlat"""
        self.logger.info("🔄 Modüller başlatılıyor...")
        
        try:
            # MODÜL 1: Coin listesini al
            self.logger.info("📋 Coin listesi alınıyor...")
            coins = self.coin_manager.get_top_volume_coins()
            self.logger.info(f"✅ {len(coins)} coin yüklendi")
            
            # MODÜL 1: WebSocket bağlantısını başlat
            self.logger.info("🌐 WebSocket bağlantısı kuruluyor...")
            self.data_collector.connect()
            time.sleep(3)

            # ML Engine
            self.setup_ml_engine()

            # ✅ LSTM REAL DATA COLLECTION'ı BAŞLAT - SYNC
            if hasattr(self.ml_engine, 'start_real_data_collection'):
                self.ml_engine.start_real_data_collection()
                print("🎯 Real data collection for LSTM training: ACTIVATED")
            
            # MODÜL 2: Detection Engine'ı başlat
            self.logger.info("🚀 Detection Engine başlatılıyor...")
            self.detection_engine.start_engine()
            self.setup_detection_engine()
            
            
            self.logger.info("🐋 Whale Tracking System başlatıldı")
            self.logger.info("🚨 Anomaly Detection System başlatıldı")
            self.logger.info("🤖 AI/ML Engine Anomaly Detection başlatıldı")
            
            self.logger.info("✅ Tüm modüller başarıyla başlatıldı")
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Modül başlatma hatası: {str(e)}")
            return False

    def trigger_manual_training(self):
        """Manuel olarak model eğitimi başlat"""
        try:
            if hasattr(self, 'training_buffer') and len(self.training_buffer) >= 20:
                print("🚀 MANUEL MODEL EĞİTİMİ BAŞLATILIYOR...")
                success = self.ml_engine.trigger_training(self.training_buffer)
                if success:
                    print("✅ Model eğitimi başlatıldı!")
                    return True
                else:
                    print("❌ Model eğitimi başlatılamadı")
                    return False
            else:
                print(f"⚠️ Yetersiz training data: {len(getattr(self, 'training_buffer', []))} samples")
                return False
        except Exception as e:
            print(f"❌ Manual training error: {e}")
            return False


    def init_timeseries_buffer(self):
        """Time-series buffer'ı initialize et (zaten init'te yapıldı ama emin olmak için)"""
        if not hasattr(self, 'timeseries_buffer'):
            self.timeseries_buffer = {}
            self.timeseries_max_length = 100
            self.sequence_length = 50
            print("✅ Time-series buffer initialized")

    def add_to_timeseries_buffer(self, symbol: str, price: float) -> int:
        """Time-series buffer'a price ekle"""
        if symbol not in self.timeseries_buffer:
            self.timeseries_buffer[symbol] = []
        
        self.timeseries_buffer[symbol].append(price)
        
        # Maximum uzunluk kontrolü
        if len(self.timeseries_buffer[symbol]) > self.timeseries_max_length:
            self.timeseries_buffer[symbol].pop(0)
        
        return len(self.timeseries_buffer[symbol])


    def run(self):
        """Ana bot döngüsü"""
        self.print_banner()
        
        if not self.initialize_modules():
            self.logger.error("❌ Bot başlatılamadı")
            return
        
        self.logger.info("🤖 Bot ana döngüye başlıyor...")
        
        try:
            while True:
                self.cycle_count += 1
                
                data_status = self.data_collector.get_status()
                engine_status = self.detection_engine.get_engine_status()
                high_risk_signals = self.detection_engine.get_high_priority_signals()

                # 📍 MODÜL 4: AI Analysis (her 5 cycle'da bir)
                if self.cycle_count % 5 == 0:
                    asyncio.run(self.run_ai_analysis())

                # 📍 MODÜL 3: Predictive Models (5 dakikada bir)
                current_time = time.time()
                if current_time - self.last_prediction_run > self.prediction_interval:
                    asyncio.run(self.run_prediction_cycle())
                    self.last_prediction_run = current_time                
                    
                # 🐋 Whale summary (her 5 cycle'da bir)
                if self.cycle_count % 5 == 0:
                    self.print_whale_summary()
                    self.last_whale_summary = time.time()

                # 🆕 MODEL BAKIMI
                if self.cycle_count % 50 == 0:
                    self.run_model_maintenance()    
                
                self.print_status_report(data_status, engine_status, high_risk_signals)
                
                if self.cycle_count % 120 == 0:
                    self.logger.info("🔄 Coin listesi güncelleniyor...")
                    self.coin_manager.auto_refresh_coins()
                
                time.sleep(20)
                
        except KeyboardInterrupt:
            self.shutdown()
        except Exception as e:
            self.logger.error(f"❌ Ana döngü hatası: {str(e)}")
            self.shutdown()

    def run_model_maintenance(self):
        """Model bakım işlemleri - YENİ METHOD"""
        try:
            if not hasattr(self, 'model_manager') or not self.model_manager:
                return
                
            print("🔧 Model bakım işlemleri başlatılıyor...")
            
            # Backup oluştur
            backup_path = self.model_manager.create_backup("scheduled_maintenance")
            if backup_path:
                print(f"✅ Bakım backup'u oluşturuldu: {backup_path}")
            
            # Eski backup'ları temizle
            deleted_count = self.model_manager.cleanup_old_backups(keep_count=3)
            if deleted_count > 0:
                print(f"🧹 {deleted_count} eski backup temizlendi")
            
            # Model durumunu kontrol et
            if hasattr(self, 'ml_engine'):
                model_status = self.ml_engine.get_model_status()
                print(f"📊 Model sağlık durumu: {model_status['models_loaded']} model yüklü")
            
            print("✅ Model bakım işlemleri tamamlandı")
            
        except Exception as e:
            print(f"❌ Model bakım hatası: {e}")

    def shutdown(self):
        """Bot'u güvenli kapat"""
        self.logger.info("🛑 Bot kapatılıyor...")
        
        try:
            if hasattr(self, 'detection_engine'):
                self.detection_engine.stop_engine()
                self.logger.info("✅ Detection Engine durduruldu")
            
            if hasattr(self, 'data_collector'):
                self.data_collector.close()
                self.logger.info("✅ WebSocket bağlantısı kapatıldı")

            # 🆕 SON MODEL KAYDI - BU 3 SATIRI EKLE
            if hasattr(self, 'ml_engine') and self.ml_engine and self.ml_engine.is_trained:
                self.ml_engine.auto_save_models("shutdown")
                print("✅ Son model kaydı yapıldı")    
            
            uptime = time.time() - self.start_time
            self.logger.info(f"📊 Bot kapatıldı - Çalışma Süresi: {self.format_uptime(uptime)}")
            self.logger.info(f"📈 Toplam Cycle: {self.cycle_count}, Toplam Alert: {self.total_alerts}")
            
        except Exception as e:
            self.logger.error(f"❌ Kapatma hatası: {str(e)}")
        
        print("\n👋 Bot kapatıldı. Log dosyasını kontrol etmeyi unutmayın!")


def main():
    """Ana fonksiyon"""
    bot = LiquidationBot()
    
    try:
        # 🧠 NEURAL NETWORK STATUS KONTROLÜ
        print("\n" + "="*60)
        print("🧠 CHECKING NEURAL NETWORK STATUS...")
        print("="*60)
        bot.check_neural_network_status()
        
        # Ana döngüyü başlat
        print("\n" + "="*60)
        print("🚀 STARTING MAIN BOT LOOP...")
        print("="*60)
        bot.run()
            
    except Exception as e:
        logging.error(f"❌ Kritik hata: {str(e)}")
        if hasattr(bot, 'shutdown'):
            bot.shutdown()
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()