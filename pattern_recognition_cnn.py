# pattern_recognition_cnn.py
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import pandas as pd
from typing import Dict, List, Optional
import logging

class PatternRecognitionCNN:
    """
    Advanced CNN for financial pattern recognition
    Head & Shoulders, Triangles, Double Tops/Bottoms, etc.
    """
    
    def __init__(self, config: Dict = None):
        self.logger = logging.getLogger(__name__)
        self.config = config or {}
        self.model = None
        self.pattern_classes = [
            'head_shoulders', 'inverse_head_shoulders',
            'double_top', 'double_bottom', 
            'triangle_ascending', 'triangle_descending',
            'rectangle', 'no_pattern'
        ]
        self.is_trained = False
        
    def build_model(self, sequence_length: int = 50, features: int = 5):
        """Build CNN model for pattern recognition"""
        try:
            self.model = models.Sequential([
                # Convolutional layers for pattern detection
                layers.Conv1D(32, 5, activation='relu', input_shape=(sequence_length, features)),
                layers.MaxPooling1D(2),
                layers.Conv1D(64, 5, activation='relu'),
                layers.MaxPooling1D(2),
                layers.Conv1D(128, 3, activation='relu'),
                layers.GlobalAveragePooling1D(),
                
                # Dense layers for classification
                layers.Dense(128, activation='relu'),
                layers.Dropout(0.3),
                layers.Dense(64, activation='relu'),
                layers.Dropout(0.2),
                layers.Dense(len(self.pattern_classes), activation='softmax')
            ])
            
            self.model.compile(
                optimizer='adam',
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
            
            self.logger.info("✅ CNN model built successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Error building CNN model: {e}")
            return False

    def detect_head_shoulders(self, prices: List[float]) -> Dict:
        """Detect Head and Shoulders pattern - TIME_SYMMETRY EKLENDİ"""
        if len(prices) < 10:
            return {'detected': False, 'confidence': 0.0, 'pattern': 'head_shoulders'}
        
        try:
            # Find peaks in the price data
            peaks = []
            for i in range(1, len(prices)-1):
                if prices[i] > prices[i-1] and prices[i] > prices[i+1]:
                    peaks.append((i, prices[i]))
            
            if len(peaks) < 3:
                return {'detected': False, 'confidence': 0.0, 'pattern': 'head_shoulders'}
            
            # Sort peaks by price (highest first)
            peaks.sort(key=lambda x: x[1], reverse=True)
            
            # The highest peak should be the head
            head_idx, head_price = peaks[0]
            
            # Find shoulders (peaks on either side of head)
            left_shoulders = [p for p in peaks if p[0] < head_idx]
            right_shoulders = [p for p in peaks if p[0] > head_idx]
            
            if not left_shoulders or not right_shoulders:
                return {'detected': False, 'confidence': 0.0, 'pattern': 'head_shoulders'}
            
            # Get the highest shoulders on each side
            left_shoulder = max(left_shoulders, key=lambda x: x[1])
            right_shoulder = max(right_shoulders, key=lambda x: x[1])
            
            # Head should be significantly higher than shoulders
            head_to_shoulder_ratio = head_price / ((left_shoulder[1] + right_shoulder[1]) / 2)
            
            # ✅✅✅ TIME_SYMMETRY HESAPLA:
            left_distance = head_idx - left_shoulder[0]
            right_distance = right_shoulder[0] - head_idx
            time_symmetry = 1.0 - (abs(left_distance - right_distance) / max(left_distance, right_distance, 1))
            
            # ✅✅✅ GELİŞMİŞ CONFIDENCE HESAPLA:
            if (head_to_shoulder_ratio > 1.02 and  # Head en az %2 daha yüksek
                time_symmetry > 0.6):  # Zaman simetrisi en az %60
                
                confidence = min(0.95, 
                            (head_to_shoulder_ratio - 1.0) * 15 +  # Head yüksekliği katkısı
                            time_symmetry * 0.4)  # Zaman simetrisi katkısı
                
                return {
                    'detected': True, 
                    'confidence': confidence, 
                    'pattern': 'head_shoulders',
                    'head_price': head_price,
                    'left_shoulder': left_shoulder[1],
                    'right_shoulder': right_shoulder[1],
                    'time_symmetry': time_symmetry  # Debug için
                }
            
            return {'detected': False, 'confidence': 0.0, 'pattern': 'head_shoulders'}
            
        except Exception as e:
            self.logger.error(f"❌ Error detecting head & shoulders: {e}")
            return {'detected': False, 'confidence': 0.0, 'pattern': 'head_shoulders'}

    def detect_inverse_head_shoulders(self, prices: List[float]) -> Dict:
        """Detect Inverse Head and Shoulders pattern"""
        if len(prices) < 10:
            return {'detected': False, 'confidence': 0.0, 'pattern': 'inverse_head_shoulders'}
        
        try:
            # Invert prices for detection (troughs become peaks)
            inverted_prices = [-p for p in prices]
            
            # Use same logic as head_shoulders but on inverted data
            peaks = []
            for i in range(1, len(inverted_prices)-1):
                if inverted_prices[i] > inverted_prices[i-1] and inverted_prices[i] > inverted_prices[i+1]:
                    peaks.append((i, -inverted_prices[i]))  # Convert back to original prices
            
            if len(peaks) < 3:
                return {'detected': False, 'confidence': 0.0, 'pattern': 'inverse_head_shoulders'}
            
            # Sort by price (lowest first for inverse)
            peaks.sort(key=lambda x: x[1])
            
            # The lowest trough should be the head
            head_idx, head_price = peaks[0]
            
            # Find shoulders (troughs on either side of head)
            left_shoulders = [p for p in peaks if p[0] < head_idx]
            right_shoulders = [p for p in peaks if p[0] > head_idx]
            
            if not left_shoulders or not right_shoulders:
                return {'detected': False, 'confidence': 0.0, 'pattern': 'inverse_head_shoulders'}
            
            # Get the lowest shoulders on each side
            left_shoulder = min(left_shoulders, key=lambda x: x[1])
            right_shoulder = min(right_shoulders, key=lambda x: x[1])
            
            # Head should be significantly lower than shoulders
            shoulder_to_head_ratio = ((left_shoulder[1] + right_shoulder[1]) / 2) / head_price
            
            if shoulder_to_head_ratio > 1.02:  # Shoulders at least 2% higher than head
                confidence = min(0.95, (shoulder_to_head_ratio - 1.0) * 10)
                return {
                    'detected': True, 
                    'confidence': confidence, 
                    'pattern': 'inverse_head_shoulders',
                    'head_price': head_price,
                    'left_shoulder': left_shoulder[1],
                    'right_shoulder': right_shoulder[1]
                }
            
            return {'detected': False, 'confidence': 0.0, 'pattern': 'inverse_head_shoulders'}
            
        except Exception as e:
            self.logger.error(f"❌ Error detecting inverse head & shoulders: {e}")
            return {'detected': False, 'confidence': 0.0, 'pattern': 'inverse_head_shoulders'}

    def detect_double_top(self, prices: List[float]) -> Dict:
        """Detect Double Top pattern"""
        if len(prices) < 8:
            return {'detected': False, 'confidence': 0.0, 'pattern': 'double_top'}
        
        try:
            # Find peaks
            peaks = []
            for i in range(1, len(prices)-1):
                if prices[i] > prices[i-1] and prices[i] > prices[i+1]:
                    peaks.append((i, prices[i]))
            
            if len(peaks) < 2:
                return {'detected': False, 'confidence': 0.0, 'pattern': 'double_top'}
            
            # Get the two highest peaks
            peaks.sort(key=lambda x: x[1], reverse=True)
            top_peaks = peaks[:2]
            top_peaks.sort(key=lambda x: x[0])  # Sort by index
            
            peak1_idx, peak1_price = top_peaks[0]
            peak2_idx, peak2_price = top_peaks[1]
            
            # Check if peaks are similar in height and separated
            price_similarity = min(peak1_price, peak2_price) / max(peak1_price, peak2_price)
            distance = abs(peak2_idx - peak1_idx)
            
            # ✅ CONFIDENCE HESAPLAMASINI DEĞİŞTİR:
            if (price_similarity > 0.99 and  # Peak'ler benzer yükseklikte
                distance >= 3 and distance <= 15 and  # Makul mesafe
                peak2_idx > peak1_idx):  # Zaman sırası doğru
                
                # Trough bul
                trough = min(prices[peak1_idx:peak2_idx]) if peak2_idx > peak1_idx else min(prices[peak2_idx:peak1_idx])
                peak_to_trough_ratio = ((peak1_price + peak2_price) / 2) / trough
                
                # Confidence hesapla
                confidence = min(0.9, price_similarity * 0.6 + (min(distance, 10) / 10) * 0.4)
                return {
                    'detected': True, 
                    'confidence': confidence, 
                    'pattern': 'double_top',
                    'peak1_price': peak1_price,
                    'peak2_price': peak2_price,
                    'trough_price': trough
                }
            
            return {'detected': False, 'confidence': 0.0, 'pattern': 'double_top'}
            
        except Exception as e:
            self.logger.error(f"❌ Error detecting double top: {e}")
            return {'detected': False, 'confidence': 0.0, 'pattern': 'double_top'}

    def detect_double_bottom(self, prices: List[float]) -> Dict:
        """Detect Double Bottom pattern"""
        if len(prices) < 8:
            return {'detected': False, 'confidence': 0.0, 'pattern': 'double_bottom'}
        
        try:
            # Find troughs
            troughs = []
            for i in range(1, len(prices)-1):
                if prices[i] < prices[i-1] and prices[i] < prices[i+1]:
                    troughs.append((i, prices[i]))
            
            if len(troughs) < 2:
                return {'detected': False, 'confidence': 0.0, 'pattern': 'double_bottom'}
            
            # Get the two lowest troughs
            troughs.sort(key=lambda x: x[1])
            bottom_troughs = troughs[:2]
            bottom_troughs.sort(key=lambda x: x[0])  # Sort by index
            
            trough1_idx, trough1_price = bottom_troughs[0]
            trough2_idx, trough2_price = bottom_troughs[1]
            
            # Check if troughs are similar in depth and separated
            price_similarity = min(trough1_price, trough2_price) / max(trough1_price, trough2_price)
            distance = abs(trough2_idx - trough1_idx)
            
            # ✅ CONFIDENCE HESAPLAMASINI DEĞİŞTİR:
            if (price_similarity > 0.99 and  # Trough'lar benzer derinlikte
                distance >= 3 and distance <= 15 and  # Makul mesafe
                trough2_idx > trough1_idx):  # Zaman sırası
                
                # Peak bul
                peak = max(prices[trough1_idx:trough2_idx]) if trough2_idx > trough1_idx else max(prices[trough2_idx:trough1_idx])
                trough_to_peak_ratio = peak / ((trough1_price + trough2_price) / 2)
                
                # Confidence hesapla
                confidence = min(0.9, 
                            price_similarity * 0.6 +  # Price benzerliği
                            (min(distance, 10) / 10) * 0.3 +  # Mesafe
                            (min(trough_to_peak_ratio - 1.0, 0.1)) * 5)  # Peak yüksekliği
                
                return {
                    'detected': True, 
                    'confidence': confidence, 
                    'pattern': 'double_bottom',
                    'trough1_price': trough1_price,
                    'trough2_price': trough2_price,
                    'peak_price': peak
                }
            
            return {'detected': False, 'confidence': 0.0, 'pattern': 'double_bottom'}
            
        except Exception as e:
            self.logger.error(f"❌ Error detecting double bottom: {e}")
            return {'detected': False, 'confidence': 0.0, 'pattern': 'double_bottom'}

    def detect_triangle_pattern(self, prices: List[float]) -> Dict:
        """Detect Triangle patterns (ascending/descending/symmetrical)"""
        if len(prices) < 10:
            return {'detected': False, 'confidence': 0.0, 'pattern': 'triangle'}
        
        try:
            # Calculate rolling highs and lows
            window = min(5, len(prices) // 4)
            highs = [max(prices[i:i+window]) for i in range(len(prices)-window)]
            lows = [min(prices[i:i+window]) for i in range(len(prices)-window)]
            
            # Fit trendlines to highs and lows
            x = np.arange(len(highs))
            high_slope, _ = np.polyfit(x, highs, 1)
            low_slope, _ = np.polyfit(x, lows, 1)
            
            # Determine triangle type based on slopes
            if high_slope < -0.001 and low_slope > 0.001:
                # Descending triangle - descending highs, horizontal lows
                confidence = min(0.75, abs(high_slope) * 200)  # ← DEĞİŞTİ
                return {
                    'detected': True, 
                    'confidence': confidence, 
                    'pattern': 'triangle_descending',
                    'high_slope': high_slope,
                    'low_slope': low_slope
                }
            elif high_slope > 0.001 and low_slope < -0.001:
                # Ascending triangle - ascending lows, horizontal highs  
                confidence = min(0.75, abs(low_slope) * 200)  # ← DEĞİŞTİ
                return {
                    'detected': True, 
                    'confidence': confidence, 
                    'pattern': 'triangle_ascending',
                    'high_slope': high_slope,
                    'low_slope': low_slope
                }
            elif abs(high_slope) > 0.001 and abs(low_slope) > 0.001 and high_slope * low_slope < 0:
                # Symmetrical triangle - converging trendlines
                convergence_rate = (abs(high_slope) + abs(low_slope)) / 2
                confidence = min(0.7, convergence_rate * 150)  # ← DEĞİŞTİ
                return {
                    'detected': True, 
                    'confidence': confidence, 
                    'pattern': 'triangle_symmetrical',
                    'high_slope': high_slope,
                    'low_slope': low_slope
                }
            
            return {'detected': False, 'confidence': 0.0, 'pattern': 'triangle'}
            
        except Exception as e:
            self.logger.error(f"❌ Error detecting triangle pattern: {e}")
            return {'detected': False, 'confidence': 0.0, 'pattern': 'triangle'}

    def analyze_patterns(self, symbol_data: Dict) -> Dict:
        """Analyze patterns for a symbol"""
        try:
            if 'price_history' not in symbol_data or len(symbol_data['price_history']) < 20:
                return {'patterns': [], 'dominant_pattern': 'no_pattern', 'confidence': 0.0}
            
            prices = symbol_data['price_history'][-50:]  # Last 50 periods
            patterns_detected = []
            
            # Technical pattern detection
            patterns_to_check = [
                self.detect_head_shoulders,
                self.detect_inverse_head_shoulders, 
                self.detect_double_top,
                self.detect_double_bottom,
                self.detect_triangle_pattern
            ]
            
            for pattern_func in patterns_to_check:
                result = pattern_func(prices)
                if result['detected']:
                    patterns_detected.append(result)
            
            if patterns_detected:
                # Find pattern with highest confidence
                best_pattern = max(patterns_detected, key=lambda x: x['confidence'])
                return {
                    'patterns': patterns_detected,
                    'dominant_pattern': best_pattern['pattern'],
                    'confidence': best_pattern['confidence'],
                    'pattern_count': len(patterns_detected),
                    'all_patterns': [p['pattern'] for p in patterns_detected]
                }
            else:
                return {
                    'patterns': [],
                    'dominant_pattern': 'no_pattern',
                    'confidence': 0.0,
                    'pattern_count': 0,
                    'all_patterns': []
                }
                
        except Exception as e:
            self.logger.error(f"❌ Error analyzing patterns for {symbol_data.get('symbol', 'unknown')}: {e}")
            return {
                'patterns': [],
                'dominant_pattern': 'no_pattern', 
                'confidence': 0.0,
                'pattern_count': 0,
                'all_patterns': []
            }

    def enhance_predictions(self, ml_predictions: Dict, pattern_analysis: Dict) -> Dict:
        """Enhance ML predictions with pattern analysis - DÜZELTİLMİŞ"""
        try:
            enhanced_prediction = ml_predictions.copy()
            
            # Pattern-based confidence adjustment
            pattern_confidence = pattern_analysis.get('confidence', 0.0)
            pattern_type = pattern_analysis.get('dominant_pattern', 'no_pattern')
            original_confidence = enhanced_prediction.get('confidence', 0.5)
            
            # ✅✅✅ BASE CONFIDENCE'I YÜKSELT:
            if original_confidence == 0.5:  # Eğer ML confidence sabitse
                # Pattern confidence'ı base yap
                base_confidence = pattern_confidence if pattern_confidence > 0.3 else 0.5
                enhanced_prediction['confidence'] = base_confidence
                original_confidence = base_confidence
            
            # Adjust prediction based on pattern
            if pattern_confidence > 0.3:  # Minimum threshold
                adjustment_factor = 0.0
                adjustment_note = ""
                
                if pattern_type in ['head_shoulders', 'double_top', 'triangle_descending']:
                    # Bearish patterns - reduce UP confidence, increase DOWN confidence
                    if enhanced_prediction.get('prediction', '') == 'UP':
                        adjustment_factor = -0.4 * pattern_confidence  # Daha güçlü adjustment
                        adjustment_note = f"Bearish pattern: {pattern_type}"
                    elif enhanced_prediction.get('prediction', '') == 'DOWN':
                        adjustment_factor = 0.3 * pattern_confidence
                        adjustment_note = f"Confirming bearish pattern: {pattern_type}"
                        
                elif pattern_type in ['inverse_head_shoulders', 'double_bottom', 'triangle_ascending']:
                    # Bullish patterns - increase UP confidence, reduce DOWN confidence
                    if enhanced_prediction.get('prediction', '') == 'UP':
                        adjustment_factor = 0.3 * pattern_confidence  # Daha güçlü adjustment
                        adjustment_note = f"Confirming bullish pattern: {pattern_type}"
                    elif enhanced_prediction.get('prediction', '') == 'DOWN':
                        adjustment_factor = -0.4 * pattern_confidence
                        adjustment_note = f"Bullish pattern: {pattern_type}"
                
                # Apply confidence adjustment
                if adjustment_factor != 0:
                    new_confidence = original_confidence + adjustment_factor  # ✅ ÇARPMA YERİNE TOPLAMA!
                    # Keep confidence within reasonable bounds
                    enhanced_prediction['confidence'] = max(0.3, min(0.8, new_confidence))
                    enhanced_prediction['pattern_adjustment'] = adjustment_note
                    enhanced_prediction['original_confidence'] = original_confidence
            
            enhanced_prediction['pattern_analysis'] = pattern_analysis
            return enhanced_prediction
            
        except Exception as e:
            self.logger.error(f"❌ Error enhancing predictions: {e}")
            return ml_predictions

    def analyze_symbol(self, symbol: str, price_data: List[float], 
                      additional_features: Dict = None) -> Dict:
        """Complete pattern analysis for a symbol"""
        try:
            symbol_data = {
                'symbol': symbol,
                'price_history': price_data,
                'features': additional_features or {}
            }
            
            # Pattern detection
            pattern_result = self.analyze_patterns(symbol_data)
            
            # CNN prediction (if model is trained)
            cnn_prediction = None
            if self.is_trained and self.model is not None:
                cnn_prediction = self.cnn_predict(symbol_data)
                pattern_result['cnn_prediction'] = cnn_prediction
            
            return {
                'symbol': symbol,
                'pattern_analysis': pattern_result,
                'timestamp': pd.Timestamp.now(),
                'price_data_points': len(price_data)
            }
            
        except Exception as e:
            self.logger.error(f"❌ Error in pattern analysis for {symbol}: {e}")
            return {
                'symbol': symbol,
                'pattern_analysis': {
                    'patterns': [], 
                    'dominant_pattern': 'no_pattern', 
                    'confidence': 0.0,
                    'pattern_count': 0,
                    'all_patterns': []
                },
                'error': str(e)
            }

    def cnn_predict(self, symbol_data: Dict) -> Dict:
        """CNN-based pattern prediction (placeholder for trained model)"""
        # This would use the trained CNN model for pattern classification
        # Currently returns mock data since model needs training
        return {
            'predicted_pattern': 'no_pattern',
            'cnn_confidence': 0.0,
            'pattern_probabilities': {pattern: 0.0 for pattern in self.pattern_classes},
            'status': 'model_not_trained'
        }

    def quick_test(self):
        """Quick test of pattern detection"""
        try:
            # Test data - simulated price patterns
            test_head_shoulders = [100, 102, 105, 103, 108, 106, 104, 107, 105, 103, 101]
            test_double_top = [100, 105, 102, 106, 103, 106, 104, 102, 100]
            test_double_bottom = [100, 95, 98, 94, 97, 94, 96, 98, 102]
            
            print("🧪 Testing Pattern Recognition CNN...")
            print("=" * 50)
            
            # Test Head & Shoulders
            hs_result = self.detect_head_shoulders(test_head_shoulders)
            print(f"🔍 Head & Shoulders: {hs_result['detected']} (conf: {hs_result['confidence']:.2f})")
            
            # Test Double Top
            dt_result = self.detect_double_top(test_double_top)
            print(f"🔍 Double Top: {dt_result['detected']} (conf: {dt_result['confidence']:.2f})")
            
            # Test Double Bottom
            db_result = self.detect_double_bottom(test_double_bottom)
            print(f"🔍 Double Bottom: {db_result['detected']} (conf: {db_result['confidence']:.2f})")
            
            # Test full analysis
            analysis = self.analyze_patterns({'price_history': test_head_shoulders})
            print(f"📊 Full Analysis: {analysis['dominant_pattern']} (conf: {analysis['confidence']:.2f})")
            
            print("=" * 50)
            print("✅ Pattern Recognition CNN test completed!")
            return True
            
        except Exception as e:
            print(f"❌ Test failed: {e}")
            return False

# Quick test if run directly
if __name__ == "__main__":
    cnn = PatternRecognitionCNN()
    cnn.quick_test()