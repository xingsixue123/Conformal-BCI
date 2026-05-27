#!/usr/bin/env python
# coding: utf-8
"""
Speedup version of ho_train_korea_62.py - ALL 20 CONFIGURATIONS
================================================================
Train model ONCE per split strategy group, then apply 4 CP methods as post-processing.
~4x faster! (5 training runs instead of 20)

Optimization: Within each split strategy group (e.g., within_session1), the 4 CP methods
(THR, RAPS, RAPS_OPTI, CHOW) share the exact same trained base model. Only the conformal
prediction post-processing differs. So we train ONCE and apply CP 4 times.

Output: Same directory structure and log format as ho_train_korea_62.py
  korea_erd_62ch/
    within_session1/       thr.log, raps.log, raps_opti.log, chow.log
    within_session2/       thr.log, raps.log, raps_opti.log, chow.log
    cross_session_calib1/  thr.log, raps.log, raps_opti.log, chow.log
    cross_session_calib2/  thr.log, raps.log, raps_opti.log, chow.log
    cross_session_calibmix/ thr.log, raps.log, raps_opti.log, chow.log

Usage: nohup python -W ignore ho_train_korea_62.py 1 deepConvNet 1 &
"""
import numpy as np
import torch
import sys
import os
import time
import copy
import math
import traceback
from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple, Any

# Import stable utilities
masterPath = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(masterPath, 'centralRepo'))
from training_utils_62 import Utils, PathManager, ModelConfigurator, FBCSPTrainer
# ConformalPredictor (use cp_utils which is the default implementation)
from cp_utils import ConformalPredictor

# Import base modules
from eegDataset import eegDataset
from baseModel import baseModel
import networks
import transforms
from saveData_62_channel import fetchData_62ch

project_root = os.path.dirname(masterPath)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

base_log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'outputs', 'logs', 'deepconvnet', 'korea_erd_62ch')


# ==================== CP Method Configuration ====================
# Maps policy names to actual ConformalPredictor constructor parameters.
METHOD_CONFIGS = {
    'THR': {
        'method': 'THR',
        'use_ltt': False,
        'optimize_params': False,
        'gate_method': 'selective',
    },
    'RAPS': {
        'method': 'RAPS',
        'use_ltt': True,
        'optimize_params': False,
        'gate_method': 'selective',
    },
    'RAPS_OPTI': {
        'method': 'RAPS',
        'use_ltt': True,
        'optimize_params': True,
        'gate_method': 'selective',
    },
    'CHOW': {
        'method': 'THR',
        'use_ltt': False,
        'optimize_params': False,
        'gate_method': 'chow',
    },
}

METHOD_TO_FILENAME = {
    'THR': 'thr.log',
    'RAPS': 'raps.log',
    'RAPS_OPTI': 'raps_opti.log',
    'CHOW': 'chow.log',
}

CP_METHODS = ['THR', 'RAPS', 'RAPS_OPTI', 'CHOW']
# CP_METHODS = ['RAPS_OPTI', 'CHOW']

# Split strategy groups: (folder_name, split_strategy, cross_session_calib_selection)
SPLIT_GROUPS = [
    ('within_session1',        'within_session1', 'session1_calib'),
    ('within_session2',        'within_session2', 'session1_calib'),
    ('cross_session_calib1',   'cross_session',   'session1_calib'),
    ('cross_session_calib2',   'cross_session',   'session2_calib'),
    ('cross_session_calibmix', 'cross_session',   'mixed_calib'),
]


# ==================== Configuration ====================
@dataclass
class TrainingConfig:
    """Configuration for training pipeline"""
    # Dataset
    dataset_id: int = 0
    network: str = 'FBCNet'
    n_gpu: int = 0
    sub_to_run: Optional[List[int]] = None
    selective_subs: bool = False
    
    # Data loading
    preload_data: bool = False
    
    # Training parameters
    batch_size: int = 16
    rand_seed: int = 42
    train_data_to_use: float = 1.0
    
    # Model initialization
    load_net_init_state: bool = True
    
    # Cross-validation
    cv: str = 'trainTest'
    k_fold: int = 1
    data_type: str = 'raw'
    
    # Transform
    transform_arguments: Optional[Dict] = None
    
    # Train/test split strategy
    split_strategy: str = 'within_session1'
    
    # For cross_session only
    train_session: str = '0'
    test_session: str = '1'
    
    # Cross-session calibration selection
    cross_session_calib_selection: str = 'session1_calib'
    
    # For within_session splits
    within_session_split_ratio: float = 0.75   # train_pool = 75% of session; test = 25%
    custom_train_idx: Optional[List[int]] = None
    custom_test_idx: Optional[List[int]] = None

    # Data split ratios — CROSS-SESSION uses these (keep at 0.25: Pool1/Pool2 = 25%)
    validation_ratio: float = 0.25
    calibration_ratio: float = 0.25
    # WITHIN-SESSION only: 1/6 of the 75% train_pool -> 25 (OpenBMI) trials each
    within_validation_ratio: float = 1.0 / 6
    within_calibration_ratio: float = 1.0 / 6
    valid_is_test: bool = False
    
    # Conformal prediction settings
    use_conformal: bool = True
    conformal_method: str = 'THR'
    conformal_alpha: float = 0.1
    use_ltt: bool = False
    conformal_f_beta: float = 0.5
    conformal_optimize_params: bool = False
    
    gate_method: str = 'selective'
    reject_cost: float = 0.3
    misclassification_cost: float = 1.0


# ==================== Data Splitter ====================
# Chronological splits: trial file order = recording order (verified for OpenBMI).
# Test/calib are always temporally-causal: calibration trials precede test trials.
class DataSplitter:
    """Handle different data splitting strategies (chronological, deterministic)."""

    @staticmethod
    def split_cross_session(data, train_session: str = '0', test_session: str = '1',
                           calib_ratio: float = 0.25):
        """Cross-session split. Reserved calibration is the chronological PREFIX of the test session;
        test is the chronological suffix. Train session indices stay in file (= recording) order.
        """
        if len(data.labels[0]) <= 4:
            raise ValueError("Data doesn't contain session information")

        idx_train = [i for i, x in enumerate(data.labels) if x[4] == train_session]
        idx_test_all = [i for i, x in enumerate(data.labels) if x[4] == test_session]

        if len(idx_train) == 0:
            raise ValueError(f"No data found for training session '{train_session}'")
        if len(idx_test_all) == 0:
            raise ValueError(f"No data found for testing session '{test_session}'")

        n_test_calib = int(len(idx_test_all) * calib_ratio)
        idx_test_calib = idx_test_all[:n_test_calib]
        idx_test = idx_test_all[n_test_calib:]

        train_session_name = "session1" if train_session == '0' else "session2"
        test_session_name = "session1" if test_session == '0' else "session2"

        print(f"  Train session ({train_session_name}): {len(idx_train)} samples (chronological)")
        print(f"  Test session ({test_session_name}): {len(idx_test_calib)} reserved calib (head) + {len(idx_test)} test (tail)")

        return idx_train, idx_test, idx_test_calib

    @staticmethod
    def split_within_session(data, session: str, train_ratio: float = 0.5):
        """Within-session split: chronological prefix is the train pool, suffix is test."""
        if len(data.labels[0]) <= 4:
            raise ValueError("Data doesn't contain session information")

        session_idx = [i for i, x in enumerate(data.labels) if x[4] == session]

        if len(session_idx) == 0:
            raise ValueError(f"No data found for session '{session}'")

        split_point = int(len(session_idx) * train_ratio)
        idx_train = session_idx[:split_point]
        idx_test = session_idx[split_point:]

        session_name = "session1" if session == '0' else "session2"
        print(f"Within-{session_name} chronological split: {len(idx_train)} train pool (head), {len(idx_test)} test (tail)")

        return idx_train, idx_test
    
    @staticmethod
    def split_custom(train_idx: List[int], test_idx: List[int]):
        """Custom train/test split"""
        if train_idx is None or test_idx is None:
            raise ValueError("Custom split requires both train_idx and test_idx")
        return train_idx, test_idx
    
    @staticmethod
    def create_train_val_calib_split(train_data, val_ratio: float = 0.2, 
                                      calib_ratio: float = 0.0):
        """Create train/val/calib split from training data"""
        n_total = len(train_data)
        
        if calib_ratio > 0:
            # round() not int(): 1/6 as a float is 0.16666..., so int(150*1/6)=24
            # (want 25). Take val/calib by round(), train = remainder.
            # Exact for 0.25 / 0.5 ratios (no cross-session change).
            val_size = round(n_total * val_ratio)
            calib_size = round(n_total * calib_ratio)
            train_size = n_total - val_size - calib_size

            train_idx = list(range(0, train_size))
            val_idx = list(range(train_size, train_size + val_size))
            calib_idx = list(range(train_size + val_size, n_total))
            
            val_data = copy.deepcopy(train_data)
            calib_data = copy.deepcopy(train_data)
            
            train_data.createPartialDataset(train_idx)
            val_data.createPartialDataset(val_idx)
            calib_data.createPartialDataset(calib_idx)
            
            return train_data, val_data, calib_data
        else:
            split_point = math.ceil(n_total * (1 - val_ratio))
            
            val_data = copy.deepcopy(train_data)
            val_data.createPartialDataset(list(range(split_point, n_total)))
            train_data.createPartialDataset(list(range(0, split_point)))
            
            return train_data, val_data, None


# ==================== Subject Trainer ====================
class SubjectTrainer:
    """Train model once per subject, then apply multiple CP methods"""
    
    def __init__(self, config: TrainingConfig, paths: PathManager):
        self.config = config
        self.paths = paths
        self.utils = Utils()
    
    def prepare_subject_data(self, data, subject: str):
        """Extract and split data for a subject.
        EXACT LOGIC from ho_train_korea_62.py SubjectTrainer.prepare_subject_data
        """
        # Extract subject data
        sub_idx = [i for i, x in enumerate(data.labels) if x[3] in subject]
        sub_data = copy.deepcopy(data)
        sub_data.createPartialDataset(sub_idx, loadNonLoadedData=True)
        
        print(f"\nSubject {subject}: {len(sub_data.labels)} total samples")
        
        # Split train/test based on strategy (chronological, deterministic)
        if self.config.split_strategy == 'cross_session':
            idx_train, idx_test, idx_test_calib = DataSplitter.split_cross_session(
                sub_data,
                self.config.train_session,
                self.config.test_session,
                self.config.calibration_ratio,
            )

            train_session_name = "session1" if self.config.train_session == '0' else "session2"
            test_session_name = "session1" if self.config.test_session == '0' else "session2"
            print(f"Cross-session: Train on {train_session_name}, test on {test_session_name}")
            print(f"  Calibration selection: {self.config.cross_session_calib_selection}")

        elif self.config.split_strategy == 'within_session1':
            idx_train, idx_test = DataSplitter.split_within_session(
                sub_data, session='0',
                train_ratio=self.config.within_session_split_ratio,
            )
            idx_test_calib = None

        elif self.config.split_strategy == 'within_session2':
            idx_train, idx_test = DataSplitter.split_within_session(
                sub_data, session='1',
                train_ratio=self.config.within_session_split_ratio,
            )
            idx_test_calib = None
            
        elif self.config.split_strategy == 'custom':
            idx_train, idx_test = DataSplitter.split_custom(
                self.config.custom_train_idx, self.config.custom_test_idx
            )
            idx_test_calib = None
            
        else:
            raise ValueError(f"Unknown split strategy: {self.config.split_strategy}")
        
        # Create train and test datasets
        train_data = copy.deepcopy(sub_data)
        test_data = copy.deepcopy(sub_data)
        train_data.createPartialDataset(idx_train)
        test_data.createPartialDataset(idx_test)
        
        # Create reserved test_calib dataset
        if idx_test_calib is not None:
            test_calib_data = copy.deepcopy(sub_data)
            test_calib_data.createPartialDataset(idx_test_calib)
        else:
            test_calib_data = None
        
        # Subsample training data if needed
        if self.config.train_data_to_use < 1.0:
            n_train_use = math.ceil(len(train_data) * self.config.train_data_to_use)
            train_data.createPartialDataset(list(range(n_train_use)))
            print(f"  Using {self.config.train_data_to_use:.0%} of train data: {n_train_use} samples")
        
        # Create train/val/calib split
        if self.config.split_strategy == 'cross_session' and self.config.use_conformal:
            val_data, calib_data = self._create_cross_session_splits(
                train_data, test_calib_data
            )
        else:
            if self.config.valid_is_test:
                val_data = copy.deepcopy(test_data)
                if self.config.use_conformal:
                    calib_ratio_adjusted = self.config.calibration_ratio / (1 - self.config.validation_ratio)
                    train_data, calib_data = self._split_train_calib(train_data, calib_ratio_adjusted)
                else:
                    calib_data = None
            else:
                # within-session uses its own (decoupled) ratios; custom keeps the originals
                if self.config.split_strategy in ('within_session1', 'within_session2'):
                    val_r   = self.config.within_validation_ratio
                    calib_r = self.config.within_calibration_ratio
                else:
                    val_r   = self.config.validation_ratio
                    calib_r = self.config.calibration_ratio
                if self.config.use_conformal:
                    train_data, val_data, calib_data = DataSplitter.create_train_val_calib_split(
                        train_data, val_r, calib_r
                    )
                else:
                    train_data, val_data, calib_data = DataSplitter.create_train_val_calib_split(
                        train_data, val_r, 0.0
                    )
        
        # Print final split sizes
        calib_size = len(calib_data) if calib_data is not None else 0
        print(f"  Final: {len(train_data)} train, {len(val_data)} val, "
              f"{calib_size} calib, {len(test_data)} test")
        
        # Prepare REST data indices for matched baseline computation
        baseline_indices = self._get_baseline_indices(
            train_data, val_data, calib_data, idx_train
        )
        
        return train_data, val_data, calib_data, test_data, baseline_indices
    
    def _get_baseline_indices(self, train_data, val_data, calib_data, original_train_idx):
        """Get indices for REST baseline computation (train+val+calib)
        EXACT COPY from ho_train_korea_62.py
        """
        if self.config.split_strategy == 'cross_session':
            if self.config.cross_session_calib_selection == 'session1_calib':
                n_train = len(train_data)
                n_val = len(val_data)
                n_calib = len(calib_data) if calib_data is not None else 0
                baseline_indices = original_train_idx[:n_train + n_val + n_calib]
                
            elif self.config.cross_session_calib_selection == 'session2_calib':
                n_train = len(train_data)
                n_val = len(val_data)
                baseline_indices = original_train_idx[:n_train + n_val]
                
            elif self.config.cross_session_calib_selection == 'mixed_calib':
                n_train = len(train_data)
                n_val = len(val_data)
                baseline_indices = original_train_idx[:n_train + n_val]
                
        else:
            # Within-session: use all of train+val+calib
            n_train = len(train_data)
            n_val = len(val_data)
            n_calib = len(calib_data) if calib_data is not None else 0
            baseline_indices = original_train_idx[:n_train + n_val + n_calib]
        
        print(f"  REST baseline will use {len(baseline_indices)} indices from full dataset")
        
        return baseline_indices
    
    def _create_cross_session_splits(self, train_data, test_calib_data):
        """Chronological val/calib splits for cross-session.

        train_data on entry holds all session1 trials in recording order.
        Layout (n = len(train_data)):
            train:                  [0                                 : n*(1 - val_r - calib_r))
            val:                    [n*(1 - val_r - calib_r)            : n*(1 - calib_r))
            reserved-calib pool s1: [n*(1 - calib_r)                    : n)

        train + val are identical across all 3 calib_selection variants, so the
        base model is comparable. Calibration:
          - session1_calib  -> the s1 tail pool
          - session2_calib  -> test_calib_data (s2 chronological head)
          - mixed_calib     -> last half of the s1 tail pool + first half of the s2 head pool
                               (deterministic; both halves abut the test boundary)
        """
        calib_selection = self.config.cross_session_calib_selection

        n = len(train_data)
        val_ratio = self.config.validation_ratio
        calib_ratio = self.config.calibration_ratio

        train_size = int(n * (1 - val_ratio - calib_ratio))
        val_size = int(n * val_ratio)

        val_data = copy.deepcopy(train_data)
        calib_session1_pool = copy.deepcopy(train_data)
        calib_session1_pool.createPartialDataset(list(range(train_size + val_size, n)))
        val_data.createPartialDataset(list(range(train_size, train_size + val_size)))
        train_data.createPartialDataset(list(range(train_size)))

        print(f"  Cross-session chronological layout: train={len(train_data)} (s1 head), "
              f"val={len(val_data)} (s1 mid), reserved-calib-s1={len(calib_session1_pool)} (s1 tail), "
              f"reserved-calib-s2={len(test_calib_data)} (s2 head)")

        if calib_selection == 'session1_calib':
            calib_data = calib_session1_pool
            print(f"  Using session1 calibration: {len(calib_data)} samples (s1 tail)")

        elif calib_selection == 'session2_calib':
            calib_data = test_calib_data
            print(f"  Using session2 calibration: {len(calib_data)} samples (s2 head)")

        elif calib_selection == 'mixed_calib':
            n_s1 = len(calib_session1_pool)
            n_s2 = len(test_calib_data)
            n_pick_s1 = n_s1 // 2
            n_pick_s2 = n_s2 // 2

            # Deterministic chronological halves abutting the test boundary:
            # last n_pick_s1 of s1 pool (most recent before deployment),
            # first n_pick_s2 of s2 pool (start of deployment session).
            s1_idx = list(range(n_s1 - n_pick_s1, n_s1))
            s2_idx = list(range(n_pick_s2))

            calib_s1_subset = copy.deepcopy(calib_session1_pool)
            calib_s1_subset.createPartialDataset(s1_idx)
            calib_s2_subset = copy.deepcopy(test_calib_data)
            calib_s2_subset.createPartialDataset(s2_idx)

            from torch.utils.data import ConcatDataset
            calib_data = ConcatDataset([calib_s1_subset, calib_s2_subset])

            print(f"  Using mixed calibration (chronological): {n_pick_s1} from s1 tail "
                  f"+ {n_pick_s2} from s2 head = {len(calib_data)} total")

        else:
            raise ValueError(f"Unknown cross_session_calib_selection: {calib_selection}")

        return val_data, calib_data
    
    def _split_train_calib(self, train_data, calib_ratio):
        """Helper to split train into train + calib only.
        EXACT COPY from ho_train_korea_62.py
        """
        n_total = len(train_data)
        train_size = int(n_total * (1 - calib_ratio))
        
        train_idx = list(range(0, train_size))
        calib_idx = list(range(train_size, n_total))
        
        calib_data = copy.deepcopy(train_data)
        train_data.createPartialDataset(train_idx)
        calib_data.createPartialDataset(calib_idx)
        
        return train_data, calib_data
    
    def train_base_model_once(self, model, train_data, val_data, test_data,
                              network_class, net_init_state, i_sub: int, subject: str):
        """Train base model ONCE (no CP). Returns trained base_model + base results."""
        model_args = ModelConfigurator.get_model_arguments(self.config.dataset_id)
        train_args = ModelConfigurator.get_train_arguments(self.config.dataset_id)
        
        self.utils.set_random(self.config.rand_seed)
        net = network_class(**model_args)
        net.load_state_dict(net_init_state, strict=False)
        
        out_path_sub = os.path.join(self.paths.out_path, f'sub{i_sub}')
        base_model = baseModel(
            net=net, resultsSavePath=out_path_sub,
            batchSize=self.config.batch_size, nGPU=self.config.n_gpu
        )
        base_model.train(train_data, val_data, test_data, **train_args)
        
        # Extract base model results
        base_results = {
            'train': [d['results']['trainBest'] for d in base_model.expDetails],
            'val': [d['results']['valBest'] for d in base_model.expDetails],
            'test': [d['results']['test'] for d in base_model.expDetails]
        }
        
        return base_model, base_results
    
    def apply_single_cp_method(self, base_model, method_name: str, subject: str,
                                baseline_indices: List[int], val_data, calib_data,
                                test_data):
        """Apply a single CP method to the already-trained base model."""
        method_cfg = METHOD_CONFIGS[method_name]
        
        print(f"\nApplying Conformal Prediction...")
        print(f"  Policy: {method_name} (method={method_cfg['method']}, "
              f"gate={method_cfg['gate_method']})")
        
        cp = ConformalPredictor(
            method=method_cfg['method'],
            alpha=self.config.conformal_alpha,
            use_ltt=method_cfg['use_ltt'],
            f_beta=self.config.conformal_f_beta,
            optimize_params=method_cfg['optimize_params'],
            gate_method=method_cfg['gate_method'],
            reject_cost=self.config.reject_cost,
            misclassification_cost=self.config.misclassification_cost
        )
        
        # Read val data (needed for ERD analysis in predict)
        valid_gpu = copy.deepcopy(val_data)
        valid_gpu.device = torch.device(device=device)
        cp.read_val_data(base_model, valid_gpu)
        
        # Read REST data with matched indices
        data_folder = os.path.join(project_root, 'data', 'korea')
        cp.read_rest_data(
            subject=subject,
            data_folder=data_folder,
            baseline_indices=baseline_indices,
            test_indices=None,
            split_strategy=self.config.split_strategy,
            cross_session_calib_selection=self.config.cross_session_calib_selection
        )
        
        # Calibrate
        cp.calibrate(base_model, calib_data)
        
        # Predict with CP
        cp_results = cp.predict(base_model, test_data)
        
        print(f"    Coverage: {cp_results['coverage']:.3f} "
              f"(target: {1.0 - self.config.conformal_alpha:.3f})")
        print(f"    Avg set size: {cp_results['avg_set_size']:.3f}")
        print(f"    F-{self.config.conformal_f_beta}: {cp_results['f_beta']:.3f}")
        
        return cp_results


# ==================== Log File Writer ====================
class LogFileWriter:
    """Write log files with EXACT same ending format as ho_train_korea_62.py.
    
    Replicates the output of:
    - main() header (lines 1305-1326)
    - ResultsSaver.save_results() (lines 508-539)
    - ResultsSaver._print_cp_results() (lines 541-659)
    - main() COMPLETED footer (lines 1332-1334)
    """
    
    def __init__(self, config: TrainingConfig, folder_name: str):
        self.config = config
        self.folder_name = folder_name
        self.f_beta = config.conformal_f_beta
        self.alpha = config.conformal_alpha
    
    def write_log_file(self, log_path: str, method_name: str,
                       subject_names: List[str],
                       all_base_results: List[Dict],
                       cp_results_list: List[Dict]):
        """Write a single log file matching the original format exactly."""
        log_filename = METHOD_TO_FILENAME[method_name]
        method_cfg = METHOD_CONFIGS[method_name]
        
        with open(log_path, 'w') as f:
            # ===== HEADER (matching original main() lines 1305-1326) =====
            self._write_header(f, method_name, method_cfg)
            
            # ===== BASE MODEL RESULTS SUMMARY =====
            # (matching ResultsSaver.save_results lines 523-534)
            self._write_base_model_summary(f, subject_names, all_base_results)
            
            # ===== Transition: save_results line 537 =====
            # print("\n" + "="*60)
            f.write("\n" + "="*60 + "\n")
            
            # ===== CONFORMAL PREDICTION RESULTS =====
            # (matching ResultsSaver._print_cp_results lines 543-659)
            self._write_cp_results(f, cp_results_list)
            
            # ===== Closing: save_results line 539 =====
            # print("="*60)
            f.write("="*60 + "\n")
            
            # ===== COMPLETED footer (matching main() lines 1332-1334) =====
            # print("\n" + "="*60)
            f.write("\n" + "="*60 + "\n")
            # print(f"COMPLETED: {folder_name}/{log_filename}")
            f.write(f"COMPLETED: {self.folder_name}/{log_filename}\n")
            # print("="*60 + "\n")
            f.write("="*60 + "\n\n")
    
    def _write_header(self, f, method_name: str, method_cfg: Dict):
        """Write header matching original main() lines 1305-1326."""
        # print("\n" + "="*60)
        f.write("\n" + "="*60 + "\n")
        # print("62-CHANNEL KOREA DATASET TRAINING")
        f.write("62-CHANNEL KOREA DATASET TRAINING\n")
        # print("="*60)
        f.write("="*60 + "\n")
        # print(f"Dataset ID: ...")
        f.write(f"Dataset ID: {self.config.dataset_id} (1=Korea)\n")
        # print(f"Network: ...")
        f.write(f"Network: {self.config.network}\n")
        # print(f"Channels: 62 (ALL CHANNELS)")
        f.write(f"Channels: 62 (ALL CHANNELS)\n")
        # print(f"Split Strategy: ...")
        f.write(f"Split Strategy: {self.config.split_strategy}\n")
        
        if self.config.split_strategy == 'cross_session':
            f.write(f"  Train Session: session{int(self.config.train_session)+1}\n")
            f.write(f"  Test Session: session{int(self.config.test_session)+1}\n")
            f.write(f"  Calibration Selection: {self.config.cross_session_calib_selection}\n")
        
        # print(f"\nConformal Prediction:")
        f.write(f"\nConformal Prediction:\n")
        f.write(f"  Method: {method_cfg['method']}\n")
        f.write(f"  Alpha: {self.alpha}\n")
        f.write(f"  Gate Method: {method_cfg['gate_method']}\n")
        if method_cfg['optimize_params']:
            f.write(f"  Optimize Params: True\n")
        
        # print(f"\nBase log directory: {base_log_dir}")
        f.write(f"\nBase log directory: {base_log_dir}\n")
        # print("="*60 + "\n")
        f.write("="*60 + "\n\n")
    
    def _write_base_model_summary(self, f, subject_names: List[str],
                                   all_base_results: List[Dict]):
        """Write BASE MODEL RESULTS SUMMARY.
        Matching ResultsSaver.save_results lines 523-534.
        """
        train_accs = [r['train'][0]['acc'] for r in all_base_results]
        val_accs = [r['val'][0]['acc'] for r in all_base_results]
        test_accs = [r['test'][0]['acc'] for r in all_base_results]
        
        # print("\n" + "="*60)
        f.write("\n" + "="*60 + "\n")
        # print("BASE MODEL RESULTS SUMMARY")
        f.write("BASE MODEL RESULTS SUMMARY\n")
        # print("="*60)
        f.write("="*60 + "\n")
        # print(f"\nAverage Accuracies:")
        f.write(f"\nAverage Accuracies:\n")
        f.write(f"  Train: {np.mean(train_accs):.3f} ± {np.std(train_accs):.3f}\n")
        f.write(f"  Val:   {np.mean(val_accs):.3f} ± {np.std(val_accs):.3f}\n")
        f.write(f"  Test:  {np.mean(test_accs):.3f} ± {np.std(test_accs):.3f}\n")
        
        # print(f"\nPer-Subject Base Model Accuracies:")
        f.write(f"\nPer-Subject Base Model Accuracies:\n")
        for i, (sub, tr, va, te) in enumerate(
                zip(subject_names, train_accs, val_accs, test_accs)):
            f.write(f"  {sub}: Train={tr:.3f}, Val={va:.3f}, Test={te:.3f}\n")
    
    def _write_cp_results(self, f, cp_results_list: List[Dict]):
        """Write CONFORMAL PREDICTION RESULTS.
        Matching ResultsSaver._print_cp_results lines 543-659 EXACTLY.
        """
        if len(cp_results_list) == 0:
            return
        
        # --- Lines 543-545: Section header ---
        # print("\n" + "="*60)
        f.write("\n" + "="*60 + "\n")
        # print("CONFORMAL PREDICTION RESULTS")
        f.write("CONFORMAL PREDICTION RESULTS\n")
        # print("="*60)
        f.write("="*60 + "\n")
        
        # --- Collect metrics (lines 547-586) ---
        cp_coverages = [r['coverage'] for r in cp_results_list]
        cp_avg_set_sizes = [r['avg_set_size'] for r in cp_results_list]
        cp_median_set_sizes = [r['median_set_size'] for r in cp_results_list]
        cp_singleton_fractions = [r['singleton_fraction'] for r in cp_results_list]
        cp_test_accs = [r['test_accuracy'] for r in cp_results_list]
        cp_credibility_means = [r.get('credibility_mean', 0) for r in cp_results_list]
        cp_credibility_stds = [r.get('credibility_std', 0) for r in cp_results_list]
        cp_confidence_means = [r.get('confidence_mean', 0) for r in cp_results_list]
        cp_confidence_stds = [r.get('confidence_std', 0) for r in cp_results_list]
        cp_f_betas = [r.get('f_beta', 0) for r in cp_results_list]
        cp_precisions = [r.get('precision', 0) for r in cp_results_list]
        cp_recalls = [r.get('recall', 0) for r in cp_results_list]
        cp_singleton_corrects = [r.get('singleton_correct', 0) for r in cp_results_list]
        cp_singleton_wrongs = [r.get('singleton_wrong', 0) for r in cp_results_list]
        cp_uncertains = [r.get('uncertain', 0) for r in cp_results_list]
        cp_set_size_analyses = [r.get('set_size_analysis', {}) for r in cp_results_list]
        cp_label_analyses = [r.get('label_analysis', {}) for r in cp_results_list]
        cp_set_size_label_analyses = [r.get('set_size_label_analysis', {}) for r in cp_results_list]
        
        n_subjects = len(cp_coverages)
        
        # --- Overall Metrics (lines 589-593) ---
        f.write(f"\n  Overall Metrics (Average across {n_subjects} subjects):\n")
        f.write(f"    Coverage: {np.mean(cp_coverages):.3f} ± {np.std(cp_coverages):.3f} "
                f"(target: {1.0 - self.alpha:.3f})\n")
        f.write(f"    Set Size: {np.mean(cp_avg_set_sizes):.3f} ± {np.std(cp_avg_set_sizes):.3f}\n")
        f.write(f"    Singleton Fraction: {np.mean(cp_singleton_fractions):.3f} ± "
                f"{np.std(cp_singleton_fractions):.3f}\n")
        f.write(f"    Test Accuracy (argmax): {np.mean(cp_test_accs):.3f} ± "
                f"{np.std(cp_test_accs):.3f}\n")
        
        # --- F-beta Score Metrics (lines 595-601) ---
        f.write(f"\n  F-{self.f_beta} Score Metrics:\n")
        f.write(f"    F-{self.f_beta}: {np.mean(cp_f_betas):.3f} ± {np.std(cp_f_betas):.3f}\n")
        f.write(f"    Precision: {np.mean(cp_precisions):.3f} ± {np.std(cp_precisions):.3f}\n")
        f.write(f"    Recall: {np.mean(cp_recalls):.3f} ± {np.std(cp_recalls):.3f}\n")
        f.write(f"    Singleton Correct: {np.mean(cp_singleton_corrects):.1f} ± "
                f"{np.std(cp_singleton_corrects):.1f}\n")
        f.write(f"    Singleton Wrong: {np.mean(cp_singleton_wrongs):.1f} ± "
                f"{np.std(cp_singleton_wrongs):.1f}\n")
        f.write(f"    Uncertain: {np.mean(cp_uncertains):.1f} ± "
                f"{np.std(cp_uncertains):.1f}\n")
        
        # --- Traditional CP Metrics (lines 603-605) ---
        f.write(f"\n  Traditional CP Metrics:\n")
        f.write(f"    Credibility: {np.mean(cp_credibility_means):.3f} ± "
                f"{np.mean(cp_credibility_stds):.3f}\n")
        f.write(f"    Confidence: {np.mean(cp_confidence_means):.3f} ± "
                f"{np.mean(cp_confidence_stds):.3f}\n")
        
        # --- Per-Subject Results table (lines 607-618) ---
        f.write(f"\n  Per-Subject Results:\n")
        f.write(f"    {'Sub':<5} {'Cov':<7} {'AvgSize':<9} {'BaseAcc':<9} "
                f"{'F-' + str(self.f_beta):<8} {'Prec':<7} {'Recall':<8} "
                f"{'Correct':<8} {'Wrong':<7} {'Uncertain':<10}\n")
        f.write(f"    {'-'*85}\n")
        for i, (cov, avg_size, acc, f_beta, prec, rec, s_cor, s_wr, unc) in enumerate(
            zip(cp_coverages, cp_avg_set_sizes, cp_test_accs,
                cp_f_betas, cp_precisions, cp_recalls,
                cp_singleton_corrects, cp_singleton_wrongs, cp_uncertains)):
            f.write(f"    {i:<5} {cov:<7.3f} {avg_size:<9.3f} {acc:<9.3f} "
                    f"{f_beta:<8.3f} {prec:<7.3f} {rec:<8.3f} "
                    f"{s_cor:<8} {s_wr:<7} {unc:<10}\n")
        
        # --- Breakdown by Prediction Set Size (lines 620-631) ---
        f.write(f"\n  Breakdown by Prediction Set Size:\n")
        for i, analysis in enumerate(cp_set_size_analyses):
            f.write(f"  Sub {i}:")
            size_breakdown = []
            for size in sorted(analysis.keys()):
                stats = analysis[size]
                size_breakdown.append(
                    f"Size{size}(n={stats['count']}, {stats['percentage']:.1f}%, "
                    f"cov={stats['coverage']:.3f}, acc={stats['base_accuracy']:.3f}, "
                    f"F={stats.get('f_beta', 0):.3f})"
                )
            f.write("    " + " | ".join(size_breakdown) + "\n")
        
        # --- Breakdown by True Label (lines 633-644) ---
        f.write(f"\n  Breakdown by True Label:\n")
        for i, analysis in enumerate(cp_label_analyses):
            f.write(f"  Sub {i}:")
            label_breakdown = []
            for label in sorted(analysis.keys()):
                stats = analysis[label]
                label_breakdown.append(
                    f"Label{label}(n={stats['count']}, {stats['percentage']:.1f}%, "
                    f"cov={stats['coverage']:.3f}, acc={stats['base_accuracy']:.3f}, "
                    f"F={stats.get('f_beta', 0):.3f})"
                )
            f.write("    " + " | ".join(label_breakdown) + "\n")
        
        # --- Breakdown by Set Size AND True Label (lines 646-657) ---
        f.write(f"\n  Breakdown by Set Size AND True Label:\n")
        for i, analysis in enumerate(cp_set_size_label_analyses):
            f.write(f"  Sub {i}:")
            set_size_label_breakdown = []
            for (size, label), stats in sorted(analysis.items()):
                set_size_label_breakdown.append(
                    f"S{size}L{label}(n={stats['count']}, "
                    f"cov={stats['coverage']:.3f}, "
                    f"acc={stats['base_accuracy']:.3f}, "
                    f"F={stats.get('f_beta', 0):.3f})"
                )
            f.write("    " + " | ".join(set_size_label_breakdown) + "\n")
        
        # --- Closing separator (matching line 659): print("="*60 + "\n") ---
        f.write("="*60 + "\n\n")


# ==================== Main Trainer ====================
class SpeedupMainTrainer:
    """Main training orchestrator.
    Loads data ONCE, then processes 5 split strategy groups.
    Within each group: train once per subject, apply 4 CP methods.
    """
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.paths = PathManager(config.dataset_id, config.network, masterPath)
        self.utils = Utils()
    
    def setup(self):
        """Setup: load data, network, init state (ONCE for all groups)."""
        self.transform = self._setup_transforms()
        
        print('Loading data...')
        self.data = eegDataset(
            dataPath=self.paths.in_data_path,
            dataLabelsPath=self.paths.in_label_path,
            preloadData=self.config.preload_data,
            transform=self.transform
        )
        print(f'Data loading finished')
        print(f'Data path used: {self.paths.in_data_path}')
        
        self.network_class = self._load_network()
        self.net_init_state = self._load_net_init_state()
    
    def _setup_transforms(self):
        """Setup data transforms"""
        if self.config.transform_arguments is None:
            return None
        
        if len(self.config.transform_arguments) > 1:
            return transforms.Compose([
                transforms.__dict__[key](**value)
                for key, value in self.config.transform_arguments.items()
            ])
        else:
            key = list(self.config.transform_arguments.keys())[0]
            return transforms.__dict__[key](**self.config.transform_arguments[key])
    
    def _load_network(self):
        """Load network class"""
        if self.config.network in networks.__dict__.keys():
            return networks.__dict__[self.config.network]
        raise AssertionError(f'Network {self.config.network} not found')
    
    def _load_net_init_state(self):
        """Load or create network initialization state"""
        if not self.config.load_net_init_state:
            return None
        
        if self.paths.net_init_exists:
            return torch.load(self.paths.net_init_path)
        
        model_args = ModelConfigurator.get_model_arguments(self.config.dataset_id)
        self.utils.set_random(self.config.rand_seed)
        net = self.network_class(**model_args)
        net_init_state = net.to('cpu').state_dict()
        torch.save(net_init_state, self.paths.net_init_path)
        return net_init_state
    
    def get_subjects(self) -> Tuple[List[str], List[int]]:
        """Get list of subjects to process"""
        all_subs = sorted(set([d[3] for d in self.data.labels]))
        
        print(f"Subjects in data: {all_subs}")
        
        if self.config.selective_subs and self.config.sub_to_run:
            subs_to_run = self.config.sub_to_run
        elif self.config.sub_to_run:
            subs_to_run = list(range(self.config.sub_to_run[0], 
                                    self.config.sub_to_run[1]))
        else:
            subs_to_run = list(range(len(all_subs)))
        
        return all_subs, subs_to_run
    
    def run_all_groups(self):
        """Run all 5 split strategy groups, writing 20 log files total."""
        self.setup()
        all_subs, subs_to_run = self.get_subjects()
        
        for folder_name, split_strategy, calib_selection in SPLIT_GROUPS:
            print("\n" + "="*80)
            print(f"SPLIT GROUP: {folder_name}")
            print(f"  Strategy: {split_strategy}, Calib: {calib_selection}")
            print("="*80 + "\n")
            
            # Configure for this group
            group_config = copy.copy(self.config)
            group_config.split_strategy = split_strategy
            group_config.cross_session_calib_selection = calib_selection
            
            try:
                self._run_single_group(
                    folder_name, group_config, all_subs, subs_to_run
                )
            except Exception as e:
                print(f"\nERROR in group {folder_name}: {e}")
                traceback.print_exc()
                continue
            
            print(f"\nCOMPLETED group: {folder_name}")
        
        print("\n" + "="*80)
        print("ALL 20 CONFIGURATIONS COMPLETED!")
        print("="*80)
    
    def _run_single_group(self, folder_name: str, group_config: TrainingConfig,
                          all_subs: List[str], subs_to_run: List[int]):
        """Run a single split group: train once per subject, apply 4 CP methods.
        Then write 4 log files with summaries.
        """
        # Create output folder for this group's model files
        self.paths.out_path = self.paths.create_output_folder()
        print(f'Model outputs will be saved in: {self.paths.out_path}')
        
        config_dict = {k: v for k, v in group_config.__dict__.items()}
        self.utils.dict_to_csv(
            os.path.join(self.paths.out_path, 'config.csv'), config_dict
        )
        
        subject_trainer = SubjectTrainer(group_config, self.paths)
        
        # Accumulators for all subjects
        subject_names = []
        all_base_results = []
        all_cp_results = {method: [] for method in CP_METHODS}
        
        for i_sub, sub in enumerate(all_subs):
            if i_sub not in subs_to_run:
                continue
            
            print(f"\n{'='*60}")
            print(f"Training subject {sub} (index {i_sub})...")
            print(f"{'='*60}")
            start = time.time()
            
            # Prepare data (EXACT same logic as original)
            train_data, val_data, calib_data, test_data, baseline_indices = \
                subject_trainer.prepare_subject_data(self.data, sub)
            
            # STEP 1: Train base model ONCE
            base_model, base_results = subject_trainer.train_base_model_once(
                self, train_data, val_data, test_data,
                self.network_class, self.net_init_state, i_sub, sub
            )
            
            # STEP 2: Apply 4 CP methods (no retraining!)
            for method_name in CP_METHODS:
                cp_results = subject_trainer.apply_single_cp_method(
                    base_model, method_name, sub, baseline_indices,
                    val_data, calib_data, test_data
                )
                all_cp_results[method_name].append(cp_results)
            
            subject_names.append(sub)
            all_base_results.append(base_results)
            
            print(f"\nTime taken: {time.time() - start:.2f}s")
        
        # Write 4 log files for this group
        log_dir = os.path.join(base_log_dir, folder_name)
        os.makedirs(log_dir, exist_ok=True)
        
        log_writer = LogFileWriter(group_config, folder_name)
        
        print(f"\nWriting log files to {log_dir}/")
        for method_name in CP_METHODS:
            log_filename = METHOD_TO_FILENAME[method_name]
            log_path = os.path.join(log_dir, log_filename)
            
            log_writer.write_log_file(
                log_path, method_name,
                subject_names, all_base_results,
                all_cp_results[method_name]
            )
            print(f"  Written: {folder_name}/{log_filename}")


# ==================== Main Entry Point ====================
def main(dataset_id=None, network=None, n_gpu=None, sub_to_run=None):
    """Main entry point - runs all 20 configurations optimized into 5 groups."""
    import warnings
    warnings.filterwarnings('ignore')
    
    config = TrainingConfig()
    config.dataset_id = dataset_id if dataset_id is not None else 1
    config.network = network if network is not None else 'FBCNet'
    config.n_gpu = n_gpu if n_gpu is not None else 0
    config.sub_to_run = sub_to_run
    
    print("\n" + "="*80)
    print("SPEEDUP: ho_train_korea_62 - ALL 20 CONFIGURATIONS")
    print("="*80)
    print(f"Strategy: Train model ONCE per split group, apply 4 CP methods")
    print(f"Expected speedup: ~4x faster! (5 training runs instead of 20)")
    print(f"\nSplit groups: {[g[0] for g in SPLIT_GROUPS]}")
    print(f"CP methods: {CP_METHODS}")
    print(f"\nOutput directory: {base_log_dir}")
    print("="*80 + "\n")
    
    trainer = SpeedupMainTrainer(config)
    trainer.run_all_groups()


if __name__ == '__main__':
    arguments = sys.argv[1:]
    
    dataset_id = int(arguments[0]) if len(arguments) > 0 else 1
    network = str(arguments[1]) if len(arguments) > 1 else None
    n_gpu = int(arguments[2]) if len(arguments) > 2 else None
    sub_to_run = [int(s) for s in arguments[3].split(',')] if len(arguments) > 3 else None
    
    main(dataset_id, network, n_gpu, sub_to_run)
