#!/usr/bin/env python
# coding: utf-8
"""
Stable utility functions for training pipeline
MODIFIED FOR 62-CHANNEL KOREA DATASET (20→62 ONLY)
@author: Ravikiran Mane (refactored for 62 channels)
"""
import numpy as np
import torch
import os
import time
import xlwt
import csv
import random
from typing import Dict, List


# ==================== Utility Functions ====================
class Utils:
    """Utility functions for training"""
    
    @staticmethod
    def set_random(seed: int):
        """Set all random seeds"""
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    @staticmethod
    def count_parameters(model) -> int:
        """Count trainable parameters"""
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    @staticmethod
    def dict_to_csv(file_path: str, dict_to_write: Dict):
        """Write dictionary to CSV"""
        with open(file_path, 'w') as csv_file:
            writer = csv.writer(csv_file)
            for key, value in dict_to_write.items():
                writer.writerow([key, value])
    
    @staticmethod
    def excel_add_data(worksheet, start_cell: List[int], data, is_np_data: bool = False):
        """Add data to Excel worksheet"""
        if type(data) is not list:
            data = [[data]]
        elif type(data[0]) is not list:
            data = [data]
        
        row_start, col_start = start_cell
        for i, row in enumerate(data):
            for j, col in enumerate(row):
                if is_np_data:
                    worksheet.write(row_start + i, col_start + j, col.item())
                else:
                    worksheet.write(row_start + i, col_start + j, col)
        return worksheet


# ==================== Path Manager ====================
class PathManager:
    """Manage all paths for the pipeline"""
    
    def __init__(self, dataset_id: int, network: str, master_path: str):
        self.dataset_id = dataset_id
        self.network = network
        self.master_path = master_path
        self.toolbox_path = os.path.dirname(master_path)
        
        self.datasets = ['bci42a', 'korea']
        self.dataset_name = self.datasets[dataset_id]
        
        self._setup_paths()
    
    def _setup_paths(self):
        """Setup all necessary paths"""
        # ========== FIXED: Use _62ch suffix ==========
        if 'FBCNet' in self.network:
            mode_in_fol = 'multiviewPython_62ch'
        else:
            mode_in_fol = 'rawPython_62ch'
        # ============================================
        
        self.in_data_path = os.path.join(
            self.toolbox_path, 'data', self.dataset_name, mode_in_fol
        )
        self.in_label_path = os.path.join(self.in_data_path, 'dataLabels.csv')
        
        # Output paths
        self.base_out_path = os.path.join(
            self.toolbox_path, 'output', self.dataset_name, 'ses2Test'
        )
        
        # Network initialization path with _62ch suffix
        self.net_init_path = os.path.join(
            self.master_path, 'netInitModels', 
            f'{self.network}_{self.dataset_id}_62ch.pth'
        )
        self.net_init_exists = os.path.isfile(self.net_init_path)
    
    def create_output_folder(self) -> str:
        """Create unique output folder"""
        random_folder = str(time.strftime("%Y-%m-%d--%H-%M", time.localtime())) + \
                       '-' + str(random.randint(1, 1000))
        out_path = os.path.join(self.base_out_path, random_folder, '')
        os.makedirs(out_path, exist_ok=True)
        return out_path


# ==================== Model Configurator ====================
class ModelConfigurator:
    """Configure model parameters based on dataset"""
    
    @staticmethod
    def get_model_arguments(dataset_id: int) -> Dict:
        """Get model architecture arguments"""
        if dataset_id == 1:  # Korea
            return {
                'nChan': 62,  # ← CHANGED FROM 20 TO 62
                'nTime': 1000, 
                'dropoutP': 0.5,
                'nBands': 9, 
                'm': 32, 
                'temporalLayer': 'LogVarLayer',
                'nClass': 2, 
                'doWeightNorm': True
            }
        elif dataset_id == 0:  # BCI-IV-2a
            return {
                'nChan': 22, 
                'nTime': 1000, 
                'dropoutP': 0.5,
                'nBands': 9, 
                'm': 32, 
                'temporalLayer': 'LogVarLayer',
                'nClass': 4, 
                'doWeightNorm': True
            }
        else:
            raise ValueError(f"Unknown dataset_id: {dataset_id}")
    
    @staticmethod
    def get_train_arguments(dataset_id: int) -> Dict:
        """Get training arguments"""
        classes = [0, 1, 2, 3] if dataset_id == 0 else [0, 1]
        
        return {
            'stopCondi': {
                'c': {
                    'Or': {
                        'c1': {'MaxEpoch': {'maxEpochs': 1500, 'varName': 'epoch'}},
                        'c2': {'NoDecrease': {'numEpochs': 200, 'varName': 'valInacc'}}
                    }
                }
            },
            'classes': classes,
            'sampler': 'RandomSampler',
            'loadBestModel': True,
            'bestVarToCheck': 'valInacc',
            'continueAfterEarlystop': True,
            'lr': 1e-3
        }


# ==================== FBCSP Trainer ====================
from scipy.signal import butter, lfilter
from sklearn.svm import SVC
from mne.decoding import CSP


class FBCSPTrainer:
    """Filter Bank Common Spatial Pattern trainer"""
    
    def __init__(self, freq_bands=None, fs=250):
        self.freq_bands = freq_bands or [
            (4, 8), (8, 12), (12, 16), (16, 20), (20, 24),
            (24, 28), (28, 32), (32, 36), (36, 40)
        ]
        self.fs = fs
    
    @staticmethod
    def butter_bandpass(lowcut, highcut, fs, order=4):
        """Design Butterworth bandpass filter"""
        nyq = 0.5 * fs
        low = lowcut / nyq
        high = highcut / nyq
        b, a = butter(order, [low, high], btype='band')
        return b, a
    
    def bandpass_filter(self, data, lowcut, highcut, order=4):
        """Apply bandpass filter"""
        b, a = self.butter_bandpass(lowcut, highcut, self.fs, order)
        return lfilter(b, a, data, axis=-1)
    
    def extract_fbcsp_features(self, data, labels, csp_list=None):
        """Extract FBCSP features"""
        features_all = []
        
        if csp_list is None:
            csp_list = []
            fit_mode = True
        else:
            fit_mode = False
        
        for i, (low, high) in enumerate(self.freq_bands):
            # Bandpass filter
            data_filt = np.array([
                self.bandpass_filter(trial, low, high) for trial in data
            ])
            
            # CSP
            if fit_mode:
                csp = CSP(n_components=8, log=True, norm_trace=False)
                features = csp.fit_transform(data_filt, labels)
                csp_list.append(csp)
            else:
                features = csp_list[i].transform(data_filt)
            
            features_all.append(features)
        
        # Concatenate across bands
        features = np.concatenate(features_all, axis=1)
        
        if fit_mode:
            return features, csp_list
        return features
    
    def train(self, train_data, test_data):
        """Train FBCSP + SVM"""
        # Collect data
        train_X = np.array([d['data'] for d in train_data], dtype=np.float64)
        train_y = np.array([d['label'] for d in train_data])
        test_X = np.array([d['data'] for d in test_data], dtype=np.float64)
        test_y = np.array([d['label'] for d in test_data])
        
        # Extract FBCSP features
        train_features, csp_list = self.extract_fbcsp_features(train_X, train_y)
        test_features = self.extract_fbcsp_features(test_X, test_y, csp_list)
        
        # Train SVM
        svm = SVC(kernel='linear')
        svm.fit(train_features, train_y)
        
        # Evaluate
        train_acc = svm.score(train_features, train_y)
        test_acc = svm.score(test_features, test_y)
        
        return {
            'train_accuracy': train_acc,
            'test_accuracy': test_acc,
            'model': svm,
            'csp_list': csp_list
        }