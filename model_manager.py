# model_manager.py - YENİ DOSYA
import os
import json
import joblib
import shutil
from datetime import datetime
from typing import Dict, List, Optional

class ModelManager:
    """Model yönetim utility - YENİ SINIF"""
    
    def __init__(self, model_dir: str = "ml_models"):
        self.model_dir = model_dir
        self._ensure_directories()
    
    def _ensure_directories(self):
        """Dizinleri oluştur"""
        try:
            directories = [
                self.model_dir,
                f"{self.model_dir}/backups",
                f"{self.model_dir}/archives", 
                f"{self.model_dir}/exports",
                f"{self.model_dir}/random_forest",
                f"{self.model_dir}/lstm",
                f"{self.model_dir}/scalers",
                f"{self.model_dir}/metadata"
            ]
            
            for directory in directories:
                os.makedirs(directory, exist_ok=True)
                
            print(f"✅ Model Manager dizinleri oluşturuldu: {self.model_dir}")
        except Exception as e:
            print(f"❌ Dizin oluşturma hatası: {e}")
    
    def create_backup(self, backup_name: str = None) -> Optional[str]:
        """Model yedeği oluştur"""
        try:
            if backup_name is None:
                backup_name = f"backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            backup_path = f"{self.model_dir}/backups/{backup_name}"
            
            # Eski backup varsa sil
            if os.path.exists(backup_path):
                shutil.rmtree(backup_path)
            
            # Yeni backup oluştur
            os.makedirs(backup_path, exist_ok=True)
            
            # Model dosyalarını kopyala
            model_files = [
                f"{self.model_dir}/random_forest/model.pkl",
                f"{self.model_dir}/scalers/ensemble_scaler.pkl",
                f"{self.model_dir}/metadata/training_info.json"
            ]
            
            copied_files = 0
            for src_file in model_files:
                if os.path.exists(src_file):
                    filename = os.path.basename(src_file)
                    dst_file = f"{backup_path}/{filename}"
                    shutil.copy2(src_file, dst_file)
                    copied_files += 1
            
            # LSTM modelini kontrol et
            lstm_model = f"{self.model_dir}/lstm/lstm_model.h5"
            if os.path.exists(lstm_model):
                shutil.copy2(lstm_model, f"{backup_path}/lstm_model.h5")
                copied_files += 1
            
            print(f"✅ Backup oluşturuldu: {backup_path} ({copied_files} dosya)")
            return backup_path
            
        except Exception as e:
            print(f"❌ Backup oluşturma hatası: {e}")
            return None
    
    def list_backups(self) -> List[Dict]:
        """Mevcut yedekleri listele"""
        try:
            backups = []
            backup_dir = f"{self.model_dir}/backups"
            
            if os.path.exists(backup_dir):
                for item in os.listdir(backup_dir):
                    item_path = os.path.join(backup_dir, item)
                    if os.path.isdir(item_path):
                        stats = os.stat(item_path)
                        backups.append({
                            'name': item,
                            'path': item_path,
                            'created': datetime.fromtimestamp(stats.st_ctime),
                            'size': self._get_folder_size(item_path)
                        })
            
            return sorted(backups, key=lambda x: x['created'], reverse=True)
            
        except Exception as e:
            print(f"❌ Backup listeleme hatası: {e}")
            return []
    
    def restore_backup(self, backup_name: str) -> bool:
        """Yedekten geri yükle"""
        try:
            backup_path = f"{self.model_dir}/backups/{backup_name}"
            
            if not os.path.exists(backup_path):
                print(f"❌ Backup bulunamadı: {backup_name}")
                return False
            
            # Mevcut modelleri archive'a taşı
            archive_name = f"archive_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            archive_path = f"{self.model_dir}/archives/{archive_name}"
            
            # Archive dizinini oluştur
            os.makedirs(archive_path, exist_ok=True)
            
            # Mevcut dosyaları archive'a taşı
            current_files = [
                f"{self.model_dir}/random_forest/model.pkl",
                f"{self.model_dir}/scalers/ensemble_scaler.pkl",
                f"{self.model_dir}/lstm/lstm_model.h5",
                f"{self.model_dir}/metadata/training_info.json"
            ]
            
            for src_file in current_files:
                if os.path.exists(src_file):
                    filename = os.path.basename(src_file)
                    dst_file = f"{archive_path}/{filename}"
                    shutil.move(src_file, dst_file)
            
            # Backup'tan geri yükle
            for filename in os.listdir(backup_path):
                src_file = os.path.join(backup_path, filename)
                if filename == "model.pkl":
                    dst_file = f"{self.model_dir}/random_forest/model.pkl"
                elif filename == "ensemble_scaler.pkl":
                    dst_file = f"{self.model_dir}/scalers/ensemble_scaler.pkl"
                elif filename == "lstm_model.h5":
                    dst_file = f"{self.model_dir}/lstm/lstm_model.h5"
                elif filename == "training_info.json":
                    dst_file = f"{self.model_dir}/metadata/training_info.json"
                else:
                    continue
                
                shutil.copy2(src_file, dst_file)
            
            print(f"✅ Backup geri yüklendi: {backup_name}")
            print(f"📁 Eski modeller arşivlendi: {archive_name}")
            return True
            
        except Exception as e:
            print(f"❌ Backup geri yükleme hatası: {e}")
            return False
    
    def _get_folder_size(self, folder_path: str) -> int:
        """Klasör boyutunu hesapla"""
        total_size = 0
        try:
            for dirpath, dirnames, filenames in os.walk(folder_path):
                for filename in filenames:
                    filepath = os.path.join(dirpath, filename)
                    if os.path.exists(filepath):
                        total_size += os.path.getsize(filepath)
        except:
            total_size = 0
        return total_size
    
    def cleanup_old_backups(self, keep_count: int = 10) -> int:
        """Eski yedekleri temizle"""
        try:
            backups = self.list_backups()
            deleted_count = 0
            
            if len(backups) > keep_count:
                for backup in backups[keep_count:]:
                    try:
                        shutil.rmtree(backup['path'])
                        deleted_count += 1
                        print(f"🗑️ Eski backup silindi: {backup['name']}")
                    except Exception as e:
                        print(f"⚠️ Backup silme hatası {backup['name']}: {e}")
            
            if deleted_count > 0:
                print(f"✅ {deleted_count} eski backup temizlendi")
            
            return deleted_count
            
        except Exception as e:
            print(f"❌ Backup temizleme hatası: {e}")
            return 0
    
    def get_storage_info(self) -> Dict:
        """Depolama bilgilerini getir"""
        try:
            total_size = 0
            file_count = 0
            
            for root, dirs, files in os.walk(self.model_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    if os.path.exists(file_path):
                        total_size += os.path.getsize(file_path)
                        file_count += 1
            
            return {
                'total_size_bytes': total_size,
                'total_size_mb': total_size / (1024 * 1024),
                'file_count': file_count,
                'model_dir': self.model_dir
            }
            
        except Exception as e:
            print(f"❌ Storage info hatası: {e}")
            return {'error': str(e)}