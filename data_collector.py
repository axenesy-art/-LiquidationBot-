# data_collector.py - TAM VE EKSİKSİZ VERSİYON
import websocket
import json
import threading
import time
import logging
from typing import Dict, List, Optional, Callable
from datetime import datetime
import requests

class DataCollector:
    """
    MODÜL 1: DATA COLLECTOR
    - Real-time WebSocket price data
    - Order book depth data
    - Multi-symbol monitoring
    """
    
    def __init__(self, coin_manager):
        self.coin_manager = coin_manager
        self.detection_engine = None  # 🆕 Detection engine referansı
        
        # Data storage
        self.price_data: Dict[str, float] = {}
        self.order_book_data: Dict[str, Dict] = {}
        self.connection_status: Dict[str, bool] = {}
        
        # WebSocket management
        self.ws_connections: Dict[str, websocket.WebSocketApp] = {}
        self.reconnect_attempts: Dict[str, int] = {}
        self.max_reconnect_attempts = 3
        
        # Threading
        self._lock = threading.RLock()
        self.is_running = False
        
        # Setup logging
        self._setup_logging()
        self.logger.info("🚀 DataCollector initialized")

    def _setup_logging(self):
        """Logging konfigürasyonu"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler('data_collector.log', encoding='utf-8')
            ]
        )
        self.logger = logging.getLogger('DataCollector')

    def set_detection_engine(self, detection_engine):
        """🆕 Detection engine'ı bağla"""
        self.detection_engine = detection_engine
        self.logger.info("✅ Detection Engine bağlandı")

    # 🆕 YENİ METHOD: get_current_price - Bu method eksikti!
    def get_current_price(self, symbol: str) -> Optional[float]:
        """Symbol'ün current price'ını getir"""
        with self._lock:
            return self.price_data.get(symbol)

    # 🆕 YENİ METHOD: get_order_book - Bu method eksikti!
    def get_order_book(self, symbol: str) -> Optional[Dict]:
        """Symbol'ün order book verisini getir"""
        with self._lock:
            return self.order_book_data.get(symbol)

    def get_all_prices(self) -> Dict[str, float]:
        """Tüm price data'yı getir"""
        with self._lock:
            return self.price_data.copy()

    def get_all_order_books(self) -> Dict[str, Dict]:
        """Tüm order book data'yı getir"""
        with self._lock:
            return self.order_book_data.copy()

    def _get_websocket_url(self, symbol: str, data_type: str = 'ticker') -> str:
        """WebSocket URL oluştur"""
        base_url = "wss://fstream.binance.com/ws/"
        
        if data_type == 'ticker':
            return f"{base_url}{symbol.lower()}@ticker"
        elif data_type == 'depth':
            return f"{base_url}{symbol.lower()}@depth20@100ms"
        else:
            return f"{base_url}{symbol.lower()}@ticker"

    def _on_message(self, ws, message):
        """WebSocket message handler"""
        try:
            data = json.loads(message)
            
            # Stream type'ını belirle
            stream_type = self._get_stream_type(data)
            symbol = self._get_symbol_from_stream(data)
            
            if stream_type == 'ticker' and 'c' in data:
                # Price update
                current_price = float(data['c'])
                
                with self._lock:
                    self.price_data[symbol] = current_price
                
                # 🆕 Detection engine'a price update bildir
                if self.detection_engine:
                    try:
                        # Price update'ı detection engine'a ilet
                        pass  # Gerekirse burada işlem yapılabilir
                    except Exception as e:
                        self.logger.error(f"❌ Price update to detection engine error: {e}")
                
            elif stream_type == 'depth':
                # Order book update
                with self._lock:
                    self.order_book_data[symbol] = {
                        'bids': data.get('bids', []),
                        'asks': data.get('asks', []),
                        'lastUpdateId': data.get('lastUpdateId', 0),
                        'timestamp': time.time()
                    }
                
                # 🆕 Detection engine'a order book update bildir
                if self.detection_engine:
                    try:
                        self.detection_engine.update_order_book(
                            symbol, 
                            data.get('bids', []), 
                            data.get('asks', [])
                        )
                    except Exception as e:
                        self.logger.error(f"❌ Order book update to detection engine error: {e}")
                        
        except Exception as e:
            self.logger.error(f"❌ WebSocket message processing error: {e}")

    def _on_error(self, ws, error):
        """WebSocket error handler"""
        symbol = self._get_symbol_from_ws(ws)
        self.logger.error(f"❌ WebSocket error for {symbol}: {error}")
        
        # Reconnection logic
        self._handle_reconnection(symbol)

    def _on_close(self, ws, close_status_code, close_msg):
        """WebSocket close handler"""
        symbol = self._get_symbol_from_ws(ws)
        self.logger.warning(f"🔌 WebSocket closed for {symbol}: {close_status_code} - {close_msg}")
        
        with self._lock:
            self.connection_status[symbol] = False

    def _on_open(self, ws):
        """WebSocket open handler"""
        symbol = self._get_symbol_from_ws(ws)
        self.logger.info(f"✅ WebSocket connected for {symbol}")
        
        with self._lock:
            self.connection_status[symbol] = True
            self.reconnect_attempts[symbol] = 0

    def _get_stream_type(self, data: Dict) -> str:
        """Stream type'ını belirle"""
        if 'e' in data:
            if data['e'] == '24hrTicker':
                return 'ticker'
            elif data['e'] == 'depthUpdate':
                return 'depth'
        return 'unknown'

    def _get_symbol_from_stream(self, data: Dict) -> str:
        """Stream'den symbol'ü çıkar"""
        if 's' in data:
            return data['s']
        return 'UNKNOWN'

    def _get_symbol_from_ws(self, ws) -> str:
        """WebSocket'ten symbol'ü bul"""
        for symbol, ws_conn in self.ws_connections.items():
            if ws_conn == ws:
                return symbol
        return 'UNKNOWN'

    def _handle_reconnection(self, symbol: str):
        """Reconnection logic"""
        with self._lock:
            current_attempts = self.reconnect_attempts.get(symbol, 0) + 1
            self.reconnect_attempts[symbol] = current_attempts
            
            if current_attempts <= self.max_reconnect_attempts:
                self.logger.info(f"🔄 Reconnecting {symbol} (attempt {current_attempts}/{self.max_reconnect_attempts})")
                time.sleep(2 ** current_attempts)  # Exponential backoff
                self._create_websocket_connection(symbol)
            else:
                self.logger.error(f"❌ Max reconnection attempts reached for {symbol}")

    def _create_websocket_connection(self, symbol: str):
        """WebSocket connection oluştur"""
        try:
            # Ticker stream
            ticker_url = self._get_websocket_url(symbol, 'ticker')
            ws_ticker = websocket.WebSocketApp(
                ticker_url,
                on_message=self._on_message,
                on_error=self._on_error,
                on_close=self._on_close,
                on_open=self._on_open
            )
            
            # Depth stream
            depth_url = self._get_websocket_url(symbol, 'depth')
            ws_depth = websocket.WebSocketApp(
                depth_url,
                on_message=self._on_message,
                on_error=self._on_error,
                on_close=self._on_close,
                on_open=self._on_open
            )
            
            # Connection'ları başlat
            def run_ticker():
                ws_ticker.run_forever()
            
            def run_depth():
                ws_depth.run_forever()
            
            # Thread'leri başlat
            threading.Thread(target=run_ticker, daemon=True, name=f"WS_Ticker_{symbol}").start()
            threading.Thread(target=run_depth, daemon=True, name=f"WS_Depth_{symbol}").start()
            
            # Connection'ları kaydet
            with self._lock:
                self.ws_connections[f"{symbol}_ticker"] = ws_ticker
                self.ws_connections[f"{symbol}_depth"] = ws_depth
                self.connection_status[symbol] = True
            
            self.logger.info(f"🌐 WebSocket connections created for {symbol}")
            
        except Exception as e:
            self.logger.error(f"❌ WebSocket connection error for {symbol}: {e}")

    def connect(self):
        """Tüm symbol'ler için WebSocket bağlantılarını başlat"""
        self.is_running = True
        
        symbols = self.coin_manager.get_active_symbols()
        self.logger.info(f"🔗 Connecting to {len(symbols)} symbols...")
        
        for symbol in symbols:
            self._create_websocket_connection(symbol)
            time.sleep(0.1)  # Rate limiting
        
        self.logger.info("✅ All WebSocket connections initiated")

    def disconnect_symbol(self, symbol: str):
        """Belirli bir symbol'ün bağlantısını kes"""
        with self._lock:
            ticker_key = f"{symbol}_ticker"
            depth_key = f"{symbol}_depth"
            
            if ticker_key in self.ws_connections:
                self.ws_connections[ticker_key].close()
                del self.ws_connections[ticker_key]
            
            if depth_key in self.ws_connections:
                self.ws_connections[depth_key].close()
                del self.ws_connections[depth_key]
            
            if symbol in self.connection_status:
                del self.connection_status[symbol]
            
            self.logger.info(f"🔌 Disconnected {symbol}")

    def close(self):
        """Tüm bağlantıları kapat"""
        self.is_running = False
        
        with self._lock:
            for ws_key, ws_conn in list(self.ws_connections.items()):
                try:
                    ws_conn.close()
                except Exception as e:
                    self.logger.error(f"❌ WebSocket close error for {ws_key}: {e}")
            
            self.ws_connections.clear()
            self.connection_status.clear()
        
        self.logger.info("🔌 All WebSocket connections closed")

    def get_status(self) -> Dict:
        """DataCollector durumunu getir"""
        with self._lock:
            connected_symbols = [sym for sym, status in self.connection_status.items() if status]
            
            return {
                'active_symbols': connected_symbols,
                'total_connections': len(connected_symbols),
                'websocket_status': f"{len(connected_symbols)}/{len(self.connection_status)} connected",
                'last_update': datetime.now().strftime('%H:%M:%S'),
                'price_data_count': len(self.price_data),
                'order_book_data_count': len(self.order_book_data),
                'detection_engine_connected': self.detection_engine is not None,
                'connection_status': self.connection_status.copy()
            }

    def add_symbol(self, symbol: str):
        """Yeni symbol ekle"""
        if symbol not in self.connection_status:
            self._create_websocket_connection(symbol)
            self.logger.info(f"➕ Symbol eklendi: {symbol}")

    def remove_symbol(self, symbol: str):
        """Symbol kaldır"""
        self.disconnect_symbol(symbol)
        self.logger.info(f"➖ Symbol kaldırıldı: {symbol}")

    def is_symbol_connected(self, symbol: str) -> bool:
        """Symbol'ün bağlı olup olmadığını kontrol et"""
        with self._lock:
            return self.connection_status.get(symbol, False)

    def get_connection_health(self) -> Dict:
        """Bağlantı sağlık durumunu getir"""
        with self._lock:
            total = len(self.connection_status)
            connected = sum(1 for status in self.connection_status.values() if status)
            
            return {
                'total_symbols': total,
                'connected_symbols': connected,
                'connection_rate': f"{(connected/total)*100:.1f}%" if total > 0 else "0%",
                'health_status': 'HEALTHY' if connected == total else 'DEGRADED' if connected > total/2 else 'CRITICAL'
            }

# Singleton instance
_data_collector_instance = None

def get_data_collector(coin_manager) -> DataCollector:
    """Singleton DataCollector instance'ı getir"""
    global _data_collector_instance
    if _data_collector_instance is None:
        _data_collector_instance = DataCollector(coin_manager)
    return _data_collector_instance

if __name__ == "__main__":
    # Test the data collector
    from coin_manager import CoinManager
    
    cm = CoinManager(top_coins_limit=5)  # Test için 5 coin
    dc = DataCollector(cm)
    
    print("🎯 DATA COLLECTOR TEST:")
    
    # Connect to symbols
    dc.connect()
    
    # Wait for data
    time.sleep(5)
    
    # Check status
    status = dc.get_status()
    print(f"📊 Status: {status}")
    
    # Get prices
    prices = dc.get_all_prices()
    print(f"💰 Prices: {len(prices)} symbols")
    for symbol, price in list(prices.items())[:3]:
        print(f"   {symbol}: {price}")
    
    # Test get_current_price method
    if prices:
        test_symbol = list(prices.keys())[0]
        current_price = dc.get_current_price(test_symbol)
        print(f"🔍 get_current_price('{test_symbol}'): {current_price}")
    
    # Close connections
    dc.close()