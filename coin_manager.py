# coin_manager.py - TAM VE EKSİKSİZ VERSİYON
import requests
import time
import logging
from typing import List, Dict, Optional
from datetime import datetime, timedelta
import threading

class CoinManager:
    """
    MODÜL 1: COIN YÖNETİCİSİ
    - Binance Futures'tan Top 50 coin'i al
    - 1 saatte bir otomatik güncelleme
    - Stable coin'leri filtrele
    """
    
    def __init__(self, top_coins_limit: int = 50, refresh_interval: int = 3600):
        self.top_coins_limit = top_coins_limit
        self.refresh_interval = refresh_interval  # 1 saat
        self.coins_data: List[Dict] = []
        self.last_refresh: Optional[float] = None
        self._lock = threading.RLock()
        
        # Setup logging
        self._setup_logging()
        self.logger.info(f"🚀 CoinManager initialized - Top {top_coins_limit} coins")
        
        # İlk coin listesini al
        self.refresh_top_coins()

    def _setup_logging(self):
        """Logging konfigürasyonu"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler('coin_manager.log', encoding='utf-8')
            ]
        )
        self.logger = logging.getLogger('CoinManager')

    def get_binance_futures_symbols(self) -> List[Dict]:
        """Binance Futures symbol listesini al"""
        try:
            url = "https://fapi.binance.com/fapi/v1/exchangeInfo"
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            symbols = data['symbols']
            
            # Sadece USDT perpetual futures filtrele
            usdt_perp_symbols = [
                symbol for symbol in symbols 
                if symbol['quoteAsset'] == 'USDT' 
                and symbol['contractType'] == 'PERPETUAL'
                and symbol['status'] == 'TRADING'
            ]
            
            self.logger.info(f"📊 Binance'ten {len(usdt_perp_symbols)} USDT perpetual symbol alındı")
            return usdt_perp_symbols
            
        except Exception as e:
            self.logger.error(f"❌ Binance symbol listesi alma hatası: {e}")
            return []

    def get_24h_volume_data(self) -> List[Dict]:
        """24 saatlik volume data'sını al"""
        try:
            url = "https://fapi.binance.com/fapi/v1/ticker/24hr"
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            
            volume_data = response.json()
            self.logger.info(f"📈 24h volume data alındı: {len(volume_data)} symbol")
            return volume_data
            
        except Exception as e:
            self.logger.error(f"❌ 24h volume data alma hatası: {e}")
            return []

    def filter_stable_coins(self, symbols: List[Dict]) -> List[Dict]:
        """Stable coin'leri filtrele"""
        stable_coin_keywords = [
            'BUSD', 'USDC', 'DAI', 'TUSD', 'USDP', 'UST', 'FEI', 
            'FRAX', 'GUSD', 'LUSD', 'SUSD', 'USDN', 'VAI', 'CUSD'
        ]
        
        filtered_symbols = [
            symbol for symbol in symbols 
            if not any(stable in symbol['symbol'] for stable in stable_coin_keywords)
        ]
        
        self.logger.info(f"🔄 Stable coin filtresi: {len(symbols)} -> {len(filtered_symbols)}")
        return filtered_symbols

    def calculate_volume_score(self, symbol_data: Dict, volume_data: Dict) -> float:
        """Volume score hesapla"""
        try:
            symbol = symbol_data['symbol']
            
            # Volume data'dan symbol'ü bul
            volume_info = next(
                (item for item in volume_data if item['symbol'] == symbol), 
                None
            )
            
            if not volume_info:
                return 0.0
            
            # Volume değerini al (quoteVolume daha iyi bir metriktir)
            quote_volume = float(volume_info.get('quoteVolume', 0))
            count = float(volume_info.get('count', 0))
            
            # Volume score hesapla (volume * trade count factor)
            volume_score = quote_volume * (1 + min(count / 10000, 1.0))
            
            return volume_score
            
        except Exception as e:
            self.logger.error(f"❌ Volume score hesaplama hatası {symbol_data['symbol']}: {e}")
            return 0.0

    def refresh_top_coins(self) -> bool:
        """Top coin listesini güncelle"""
        try:
            with self._lock:
                self.logger.info("🔄 Top coin listesi güncelleniyor...")
                
                # Binance'ten symbol listesini al
                symbols = self.get_binance_futures_symbols()
                if not symbols:
                    self.logger.error("❌ Symbol listesi alınamadı")
                    return False
                
                # Stable coin'leri filtrele
                filtered_symbols = self.filter_stable_coins(symbols)
                
                # Volume data'sını al
                volume_data = self.get_24h_volume_data()
                if not volume_data:
                    self.logger.error("❌ Volume data alınamadı")
                    return False
                
                # Her symbol için volume score hesapla
                scored_symbols = []
                for symbol in filtered_symbols:
                    volume_score = self.calculate_volume_score(symbol, volume_data)
                    if volume_score > 0:  # Sadece volume'u olan symbol'leri al
                        scored_symbols.append({
                            'symbol': symbol['symbol'],
                            'baseAsset': symbol['baseAsset'],
                            'volume_score': volume_score,
                            'volume_data': next(
                                (item for item in volume_data if item['symbol'] == symbol['symbol']), 
                                {}
                            )
                        })
                
                # Volume score'a göre sırala ve limit uygula
                scored_symbols.sort(key=lambda x: x['volume_score'], reverse=True)
                top_coins = scored_symbols[:self.top_coins_limit]
                
                # Coin listesini güncelle
                self.coins_data = top_coins
                self.last_refresh = time.time()
                
                self.logger.info(f"✅ Top {len(top_coins)} coin güncellendi")
                self.logger.info(f"📊 İlk 5 coin: {[coin['symbol'] for coin in top_coins[:5]]}")
                
                return True
                
        except Exception as e:
            self.logger.error(f"❌ Coin listesi güncelleme hatası: {e}")
            return False

    def get_top_volume_coins(self) -> List[Dict]:
        """Top volume coin'lerini getir"""
        with self._lock:
            # Eğer liste boşsa veya 1 saatten eskiyse güncelle
            if (not self.coins_data or 
                not self.last_refresh or 
                time.time() - self.last_refresh > self.refresh_interval):
                
                self.logger.info("📋 Coin listesi güncel değil, yenileniyor...")
                self.refresh_top_coins()
            
            return self.coins_data.copy()

    # 🆕 YENİ METHOD: get_active_symbols - Bu method eksikti!
    def get_active_symbols(self) -> List[str]:
        """Aktif symbol listesini getir (detection_engine için)"""
        try:
            coins = self.get_top_volume_coins()
            symbols = [coin['symbol'] for coin in coins]
            
            self.logger.debug(f"🔍 {len(symbols)} aktif symbol getirildi")
            return symbols
            
        except Exception as e:
            self.logger.error(f"❌ Aktif symbol listesi alma hatası: {e}")
            return []

    def get_coin_info(self, symbol: str) -> Optional[Dict]:
        """Belirli bir symbol için coin bilgisi getir"""
        with self._lock:
            for coin in self.coins_data:
                if coin['symbol'] == symbol:
                    return coin.copy()
            return None

    def auto_refresh_coins(self):
        """Otomatik coin güncelleme (main loop'tan çağırılacak)"""
        try:
            current_time = time.time()
            
            if (not self.last_refresh or 
                current_time - self.last_refresh >= self.refresh_interval):
                
                self.logger.info("🔄 Oto-refresh: Coin listesi güncelleniyor...")
                success = self.refresh_top_coins()
                
                if success:
                    self.logger.info("✅ Oto-refresh başarılı")
                else:
                    self.logger.error("❌ Oto-refresh başarısız")
                    
        except Exception as e:
            self.logger.error(f"❌ Oto-refresh hatası: {e}")

    def get_status(self) -> Dict:
        """CoinManager durumunu getir"""
        with self._lock:
            return {
                'total_coins': len(self.coins_data),
                'last_refresh': datetime.fromtimestamp(self.last_refresh).strftime('%H:%M:%S') if self.last_refresh else 'Never',
                'refresh_interval': self.refresh_interval,
                'top_5_coins': [coin['symbol'] for coin in self.coins_data[:5]] if self.coins_data else [],
                'next_refresh_in': max(0, self.refresh_interval - (time.time() - self.last_refresh)) if self.last_refresh else 0
            }

    def force_refresh(self) -> bool:
        """Zorunlu refresh"""
        self.logger.info("🔧 Zorunlu refresh başlatılıyor...")
        return self.refresh_top_coins()

# Singleton instance
_coin_manager_instance = None

def get_coin_manager(top_coins_limit: int = 50, refresh_interval: int = 3600) -> CoinManager:
    """Singleton CoinManager instance'ı getir"""
    global _coin_manager_instance
    if _coin_manager_instance is None:
        _coin_manager_instance = CoinManager(top_coins_limit, refresh_interval)
    return _coin_manager_instance

if __name__ == "__main__":
    # Test the coin manager
    cm = CoinManager(top_coins_limit=10)  # Test için 10 coin
    coins = cm.get_top_volume_coins()
    
    print("🎯 COIN MANAGER TEST:")
    print(f"Top {len(coins)} coins:")
    for i, coin in enumerate(coins, 1):
        print(f"{i:2d}. {coin['symbol']} - Volume Score: {coin['volume_score']:,.0f}")
    
    # Test get_active_symbols
    active_symbols = cm.get_active_symbols()
    print(f"\n🔍 Active Symbols: {len(active_symbols)} symbols")
    print(f"First 5: {active_symbols[:5]}")