# config.py - GÜNCEL VE TAM VERSİYON
import os
from typing import Dict, Any

# 🔧 TEMEL AYARLAR
BINANCE_FUTURES_URL = "https://fapi.binance.com"
TOP_COINS_LIMIT = 50
REFRESH_INTERVAL = 3600  # 1 saat

class APIConfig:
    # 🔑 API KEY'LER (Public için gerek yok)
    BYBIT_API_KEY = ""
    BYBIT_API_SECRET = ""
    BINANCE_API_KEY = ""  
    BINANCE_API_SECRET = ""
    OKX_API_KEY = ""
    OKX_API_SECRET = ""
    OKX_PASSPHRASE = ""
    
    # API ENDPOINT'leri - PUBLIC
    ENDPOINTS = {
        'binance': {
            'ticker': 'https://fapi.binance.com/fapi/v1/ticker/24hr',
            'force_orders': 'https://fapi.binance.com/fapi/v1/forceOrders',
            'price': 'https://fapi.binance.com/fapi/v1/ticker/price',
            'exchange_info': 'https://fapi.binance.com/fapi/v1/exchangeInfo'
        }
    }
    
    @classmethod
    def check_api_keys(cls):
        print("🔑 PUBLIC ENDPOINTS KULLANILIYOR - API KEY GEREKMEZ")

# 🔧 WEBSOCKET AYARLARI
WEBSOCKET_CONFIG = {
    'binance': 'wss://fstream.binance.com/stream?streams=',  # ✅ BÖYLE OLMALI
    'reconnect_delay': 5,
    'timeout': 10
}

# 🔧 DETECTION AYARLARI
DETECTION_CONFIG = {
    'volatility_threshold': 0.02,  # %2
    'cluster_range': 0.05,  # %5
    'high_risk_threshold': 0.015,  # %1.5
    'scan_interval': 30  # saniye
}

# 🔧 LOGGING AYARLARI
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'file': 'liquidation_bot.log'
}

def get_config_summary() -> Dict[str, Any]:
    """Config özetini getir"""
    return {
        'exchange': 'Binance Futures',
        'coin_limit': TOP_COINS_LIMIT,
        'refresh_interval': REFRESH_INTERVAL,
        'websocket_url': WEBSOCKET_CONFIG['binance'],
        'detection_settings': DETECTION_CONFIG
    }

if __name__ == "__main__":
    # Config test
    summary = get_config_summary()
    print("🔧 CONFIG ÖZETİ:")
    for key, value in summary.items():
        print(f"   {key}: {value}")