import torch
import numpy as np
import torch.nn.functional as F
import copy
import os
import sys

masterPath = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, masterPath)
# REST data loader (used for ERD/baseline computations)
try:
    from codes.process_rest_data.load_rest_data_example import load_rest_data, split_rest_by_session
except Exception:
    # Import failure will only surface at runtime if REST functionality is used
    load_rest_data = None
    split_rest_by_session = None


# ==================== Conformal Prediction Wrapper ====================
class ConformalPredictor:
    """
    Wrapper for conformal prediction with Chow's gating option
    """
    
    def __init__(self, method: str = 'APS', alpha: float = 0.1, use_ltt: bool = False, 
                 f_beta: float = 0.5, optimize_params: bool = True,
                 gate_method: str = 'selective',  # 'selective' or 'chow'
                 reject_cost: float = 0.5,  # Cost of rejection for Chow
                 misclassification_cost: float = 1.0):  # Cost of misclassification
        """
        Initialize conformal predictor
        
        Args:
            method: CP method ('APS', 'RAPS', 'THR', 'softmax')
            alpha: Significance level (1-alpha = desired coverage)
            use_ltt: If True, use Learn-then-Test approach
            f_beta: Beta parameter for F-score (0.5=safety, 1.0=balanced, 2.0=utility)
            optimize_params: If True, optimize alpha and reg_lambda using F-score
            gate_method: Gating strategy - 'selective' (set-based) or 'chow' (risk-based)
            reject_cost: Cost of rejection (for Chow's rule)
            misclassification_cost: Cost of misclassification (for Chow's rule)
        """
        self.method = method
        self.alpha = alpha
        self.use_ltt = use_ltt
        self.f_beta = f_beta
        self.optimize_params = optimize_params
        self.q_hat = None
        self.confidence_threshold = None
        self.n_classes = None
        self.calib_scores = None
        self.val_data = None
        self.rest_data = None
        
        # Gating parameters
        self.gate_method = gate_method
        self.reject_cost = reject_cost
        self.misclassification_cost = misclassification_cost
        
        # RAPS parameters
        self.reg_lambda = 0.01 if method == 'RAPS' or method == 'RAPS-UW' else None
        self.optimal_reg_lambda = None
        self.optimal_alpha = None
        
    def read_val_data(self, model, val_data):
        """Read and store validation set data"""
        print(f"Reading validation set ({len(val_data)} samples)...")
        softmax_scores, true_labels = self._get_softmax_scores(model, val_data)
        val_cpu = copy.deepcopy(val_data)
        val_cpu.device = torch.device(device="cpu")
        self.val_data = {
            'x': val_cpu,
            'softmax_scores': softmax_scores,
            'true_labels': true_labels
        }
        print(f"  Validation set stored: {softmax_scores.shape}")
 
    def read_rest_data(self, subject='001', 
                      data_folder=os.path.join(masterPath, 'data', 'korea'),
                      baseline_indices=None,
                      test_indices=None,
                      split_strategy='within_session1',
                      cross_session_calib_selection=None):
        """
        Read and store REST data for ERD computation with matched indices

        Args:
            subject: Subject ID (e.g., '001')
            data_folder: Path to Korea data folder
            baseline_indices: Indices for REST baseline computation (train+val+calib)
            test_indices: Indices for test set (to determine test session if cross-session)
            split_strategy: 'within_session1', 'within_session2', or 'cross_session'
            cross_session_calib_selection: 'session1_calib', 'session2_calib', or 'mixed_calib'
        """
        if load_rest_data is None or split_rest_by_session is None:
            return  # zombie branch: self.rest_data is never read in this file

        print(f"Reading REST data for subject {subject} (strategy: {split_strategy})...")
        if cross_session_calib_selection:
            print(f"  Calibration selection: {cross_session_calib_selection}")

        # Load all REST data
        rest_data = load_rest_data(data_folder, subject)
        rest_session1, rest_session2 = split_rest_by_session(rest_data)

        print(f"  Total REST data: session1={len(rest_session1)}, session2={len(rest_session2)}")

        # Determine which session(s) to use for baseline based on strategy
        if split_strategy == 'within_session1':
            if baseline_indices is not None:
                baseline_rest = [rest_session1[i] for i in range(len(rest_session1)) if i in baseline_indices]
            else:
                baseline_rest = rest_session1
            test_session_rest = rest_session1
            print(f"  Within-session1: Using {len(baseline_rest)} REST samples for baseline")

        elif split_strategy == 'within_session2':
            if baseline_indices is not None:
                session2_start = len(rest_session1)
                baseline_rest = [rest_session2[i - session2_start] for i in baseline_indices if i >= session2_start]
            else:
                baseline_rest = rest_session2
            test_session_rest = rest_session2
            print(f"  Within-session2: Using {len(baseline_rest)} REST samples for baseline")

        elif split_strategy == 'cross_session':
            if cross_session_calib_selection == 'session1_calib':
                if baseline_indices is not None:
                    baseline_rest = [rest_session1[i] for i in range(len(rest_session1)) if i in baseline_indices]
                else:
                    baseline_rest = rest_session1
                print(f"  Cross-session (session1_calib): Using {len(baseline_rest)} REST samples from session1")

            elif cross_session_calib_selection == 'session2_calib':
                if baseline_indices is not None:
                    baseline_rest = [rest_session2[i] for i in range(len(rest_session2)) if i in baseline_indices]
                else:
                    baseline_rest = rest_session2
                print(f"  Cross-session (session2_calib): Using {len(baseline_rest)} REST samples from session2")

            elif cross_session_calib_selection == 'mixed_calib':
                # Deterministic chronological halves to mirror the calibration-data
                # selection in _create_cross_session_splits: last half of session1
                # baseline (most recent before deployment) + first half of session2
                # baseline (start of deployment session).
                if baseline_indices is not None:
                    session1_baseline = [rest_session1[i] for i in range(len(rest_session1)) if i in baseline_indices]
                    session2_baseline = [rest_session2[i] for i in range(len(rest_session2)) if i in baseline_indices]
                else:
                    session1_baseline = rest_session1
                    session2_baseline = rest_session2

                n_select_s1 = len(session1_baseline) // 2
                n_select_s2 = len(session2_baseline) // 2

                baseline_rest = (
                    session1_baseline[-n_select_s1:]
                    + session2_baseline[:n_select_s2]
                )
                print(f"  Cross-session (mixed_calib, chronological): Using last {n_select_s1} (s1) + first {n_select_s2} (s2) = {len(baseline_rest)} REST samples")

            else:
                raise ValueError(f"Unknown cross_session_calib_selection: {cross_session_calib_selection}")

            test_session_rest = rest_session2
            print(f"  Test session: session2 with {len(test_session_rest)} REST samples")

        else:
            raise ValueError(f"Unknown split_strategy: {split_strategy}")

        # Store REST data
        self.rest_data = {
            'baseline': baseline_rest,
            'test_session': test_session_rest,
            'session1': rest_session1,
            'session2': rest_session2,
            'split_strategy': split_strategy
        }

        print(f"  REST data stored: baseline={len(baseline_rest)}, test_session={len(test_session_rest)}")
 
    def _get_softmax_scores(self, model, data):
        """Get softmax scores from model for given data"""
        import torch.nn.functional as F
        
        model.net.eval()
        softmax_scores = []
        true_labels = []
        
        with torch.no_grad():
            for i in range(len(data)):
                sample = data[i]
                x = torch.FloatTensor(sample['data']).unsqueeze(0).unsqueeze(0)
                
                if torch.cuda.is_available():
                    x = x.cuda()
                
                logits = model.net(x)
                probs = F.softmax(logits, dim=1).cpu().numpy()
                softmax_scores.append(probs[0])
                true_labels.append(sample['label'])
        
        softmax_scores = np.array(softmax_scores)
        true_labels = np.array(true_labels)
        
        return softmax_scores, true_labels
    
    def _compute_nonconformity_scores(self, softmax_scores, true_labels, reg_lambda=None):
        """Compute non-conformity scores based on the selected method"""
        n_samples = softmax_scores.shape[0]
        scores = np.zeros(n_samples)
        
        if reg_lambda is None:
            reg_lambda = self.reg_lambda if self.reg_lambda is not None else 0.01
        
        if self.method == 'THR':
            for i in range(n_samples):
                scores[i] = 1.0 - softmax_scores[i, true_labels[i]]
                
        elif self.method == 'softmax':
            for i in range(n_samples):
                scores[i] = -softmax_scores[i, true_labels[i]]
                
        elif self.method == 'APS':
            for i in range(n_samples):
                probs = softmax_scores[i]
                true_class = true_labels[i]
                sorted_indices = np.argsort(-probs)
                true_position = np.where(sorted_indices == true_class)[0][0]
                cumsum = np.cumsum(probs[sorted_indices])
                scores[i] = cumsum[true_position]
                
        elif self.method == 'RAPS':
            for i in range(n_samples):
                probs = softmax_scores[i]
                true_class = true_labels[i]
                sorted_indices = np.argsort(-probs)
                true_position = np.where(sorted_indices == true_class)[0][0]
                cumsum = np.cumsum(probs[sorted_indices])
                regularization = reg_lambda * (true_position + 1)
                scores[i] = cumsum[true_position] + regularization
                
        elif self.method == 'APS-UW':
            beta = 0.5
            for i in range(n_samples):
                probs = softmax_scores[i]
                true_class = true_labels[i]
                sorted_indices = np.argsort(-probs)
                true_position = np.where(sorted_indices == true_class)[0][0]
                cumsum = np.cumsum(probs[sorted_indices])
                
                uncertainty = 1.0 - np.max(probs)
                scores[i] = cumsum[true_position] * (1.0 + beta * uncertainty)
                
        elif self.method == 'RAPS-UW':
            beta = 0.5
            for i in range(n_samples):
                probs = softmax_scores[i]
                true_class = true_labels[i]
                sorted_indices = np.argsort(-probs)
                true_position = np.where(sorted_indices == true_class)[0][0]
                cumsum = np.cumsum(probs[sorted_indices])
                regularization = reg_lambda * (true_position + 1)
                
                uncertainty = 1.0 - np.max(probs)
                scores[i] = (cumsum[true_position] + regularization) * (1.0 + beta * uncertainty)
        else:
            raise ValueError(f"Unknown method: {self.method}")
        
        return scores
    
    def _compute_nonconformity_score_for_label(self, softmax_probs, candidate_label, reg_lambda=None):
        """Compute non-conformity score for a candidate label"""
        if reg_lambda is None:
            reg_lambda = self.reg_lambda if self.reg_lambda is not None else 0.01
            
        if self.method == 'THR':
            return 1.0 - softmax_probs[candidate_label]
            
        elif self.method == 'softmax':
            return -softmax_probs[candidate_label]
            
        elif self.method == 'APS':
            sorted_indices = np.argsort(-softmax_probs)
            candidate_position = np.where(sorted_indices == candidate_label)[0][0]
            cumsum = np.cumsum(softmax_probs[sorted_indices])
            return cumsum[candidate_position]
            
        elif self.method == 'RAPS':
            sorted_indices = np.argsort(-softmax_probs)
            candidate_position = np.where(sorted_indices == candidate_label)[0][0]
            cumsum = np.cumsum(softmax_probs[sorted_indices])
            regularization = reg_lambda * (candidate_position + 1)
            return cumsum[candidate_position] + regularization
            
        elif self.method == 'APS-UW':
            beta = 0.5
            sorted_indices = np.argsort(-softmax_probs)
            candidate_position = np.where(sorted_indices == candidate_label)[0][0]
            cumsum = np.cumsum(softmax_probs[sorted_indices])
            uncertainty = 1.0 - np.max(softmax_probs)
            return cumsum[candidate_position] * (1.0 + beta * uncertainty)
            
        elif self.method == 'RAPS-UW':
            beta = 0.5
            sorted_indices = np.argsort(-softmax_probs)
            candidate_position = np.where(sorted_indices == candidate_label)[0][0]
            cumsum = np.cumsum(softmax_probs[sorted_indices])
            regularization = reg_lambda * (candidate_position + 1)
            uncertainty = 1.0 - np.max(softmax_probs)
            return (cumsum[candidate_position] + regularization) * (1.0 + beta * uncertainty)
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def compute_f_beta_score(self, prediction_sets, true_labels, softmax_scores, beta=None):
        """
        Compute F-beta score for conformal prediction
        
        Args:
            prediction_sets: List of prediction sets
            true_labels: Ground truth labels
            softmax_scores: Model softmax outputs
            beta: Weight parameter (None = use self.f_beta)
        
        Returns:
            dict with f_beta, precision, recall, and counts
        """
        if beta is None:
            beta = self.f_beta
            
        predictions = np.argmax(softmax_scores, axis=1)
        
        # Count outcomes
        singleton_correct = 0
        singleton_wrong = 0
        uncertain = 0
        
        for i, pred_set in enumerate(prediction_sets):
            if len(pred_set) == 1:
                if true_labels[i] == pred_set[0]:
                    singleton_correct += 1
                else:
                    singleton_wrong += 1
            else:
                # All non-singletons are uncertain (includes empty sets / abstentions)
                uncertain += 1
        
        # Compute precision and recall
        # Recall denominator includes wrong-decisive trials: a wrong singleton is
        # also a failure to deliver the true label (a false negative), so it counts
        # against recall as well as precision.
        precision = singleton_correct / (singleton_correct + singleton_wrong + 1e-10)
        recall = singleton_correct / (singleton_correct + singleton_wrong + uncertain + 1e-10)
        
        # Compute F-beta
        beta_squared = beta ** 2
        f_beta = ((1 + beta_squared) * precision * recall) / \
                (beta_squared * precision + recall + 1e-10)
        
        return {
            'f_beta': float(f_beta),
            'precision': float(precision),
            'recall': float(recall),
            'beta': float(beta),
            'singleton_correct': int(singleton_correct),
            'singleton_wrong': int(singleton_wrong),
            'uncertain': int(uncertain)
        }
    
    def optimize_reg_lambda(self, softmax_scores, true_labels, 
                        lambda_range=[0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1]):
        """Find optimal reg_lambda for RAPS by minimizing average set size"""
        if self.method not in ['RAPS', 'RAPS-UW']:
            print(f"  Skipping reg_lambda optimization (method={self.method})")
            return None, None
        
        print(f"  Optimizing reg_lambda for {self.method} (minimizing avg set size)...")
        
        n = len(softmax_scores)
        calib_size = n // 2
        
        if calib_size < 5:
            print(f"  Warning: Only {calib_size} calibration samples, using full data instead")
            calib_size = n
            eval_start = 0
        else:
            eval_start = calib_size
        
        calib_softmax = softmax_scores[:calib_size]
        calib_labels = true_labels[:calib_size]
        eval_softmax = softmax_scores[eval_start:]
        eval_labels = true_labels[eval_start:]
        
        best_lambda = self.reg_lambda
        best_avg_size = float('inf')
        results = []
        
        for test_lambda in lambda_range:
            calib_scores = self._compute_nonconformity_scores(
                calib_softmax, calib_labels, reg_lambda=test_lambda
            )
            
            level_adjusted = (1.0 - self.alpha) * (1.0 + 1.0 / calib_size)
            q_level = min(1.0, np.ceil(level_adjusted * calib_size) / calib_size)
            q_hat_temp = np.quantile(calib_scores, q_level)
            
            original_q_hat = self.q_hat
            original_reg_lambda = self.reg_lambda
            self.q_hat = q_hat_temp
            self.reg_lambda = test_lambda
            
            prediction_sets = self._construct_prediction_sets(eval_softmax)
            
            self.q_hat = original_q_hat
            self.reg_lambda = original_reg_lambda
            
            # Compute average set size
            avg_size = np.mean([len(ps) for ps in prediction_sets])
            
            # Also compute coverage for reference
            coverage = np.mean([eval_labels[i] in prediction_sets[i] 
                            for i in range(len(prediction_sets))])
            
            results.append({
                'lambda': test_lambda,
                'avg_set_size': avg_size,
                'coverage': coverage
            })
            
            if avg_size < best_avg_size:
                best_avg_size = avg_size
                best_lambda = test_lambda
        
        print(f"    {'Lambda':<10} {'Avg Size':<12} {'Coverage':<10}")
        print(f"    {'-'*35}")
        for r in results:
            marker = " ⭐" if r['lambda'] == best_lambda else ""
            print(f"    {r['lambda']:<10.5f} {r['avg_set_size']:<12.3f} "
                f"{r['coverage']:<10.3f}{marker}")
        
        print(f"    Optimal reg_lambda: {best_lambda:.5f} (avg size={best_avg_size:.3f})")
        
        return best_lambda, best_avg_size
    
    def optimize_alpha(self, softmax_scores, true_labels, alpha_range=None):
        """Find optimal alpha"""
        if alpha_range is None:
            alpha_range = np.arange(0.01, 0.30, 0.02)
        
        print(f"  Optimizing alpha (F-{self.f_beta} score)...")
        
        n = len(softmax_scores)
        calib_size = n // 2
        
        if calib_size < 5:
            print(f"  Warning: Only {calib_size} calibration samples, using full data instead")
            calib_size = n
            eval_start = 0
        else:
            eval_start = calib_size
        
        calib_softmax = softmax_scores[:calib_size]
        calib_labels = true_labels[:calib_size]
        eval_softmax = softmax_scores[eval_start:]
        eval_labels = true_labels[eval_start:]
        
        best_alpha = self.alpha
        best_f_beta = -1
        results = []
        
        for alpha_test in alpha_range:
            calib_scores = self._compute_nonconformity_scores(
                calib_softmax, calib_labels
            )
            
            level_adjusted = (1.0 - alpha_test) * (1.0 + 1.0 / calib_size)
            q_level = min(1.0, np.ceil(level_adjusted * calib_size) / calib_size)
            q_hat_temp = np.quantile(calib_scores, q_level)
            
            original_q_hat = self.q_hat
            self.q_hat = q_hat_temp
            
            prediction_sets = self._construct_prediction_sets(eval_softmax)
            
            self.q_hat = original_q_hat
            
            scores = self.compute_f_beta_score(
                prediction_sets, eval_labels, eval_softmax, beta=self.f_beta
            )
            
            results.append({
                'alpha': alpha_test,
                'f_beta': scores['f_beta'],
                'precision': scores['precision'],
                'recall': scores['recall']
            })
            
            if scores['f_beta'] > best_f_beta:
                best_f_beta = scores['f_beta']
                best_alpha = alpha_test
        
        print(f"    {'Alpha':<10} {'F-' + str(self.f_beta):<10} {'Precision':<12} {'Recall':<10}")
        print(f"    {'-'*45}")
        for r in results[::2]:
            marker = " ⭐" if abs(r['alpha'] - best_alpha) < 0.01 else ""
            print(f"    {r['alpha']:<10.2f} {r['f_beta']:<10.3f} "
                f"{r['precision']:<12.3f} {r['recall']:<10.3f}{marker}")
        
        print(f"    Optimal alpha: {best_alpha:.3f} (F-{self.f_beta}={best_f_beta:.3f})")
        
        return best_alpha, best_f_beta

    def _optimize_chow_threshold(self, softmax_scores, true_labels):
        """Grid search tau to maximize F-beta for pure Chow predictor."""
        K = softmax_scores.shape[1]
        print(f"  Optimizing Chow threshold tau (F-{self.f_beta} score, K={K})...")
        
        tau_range = np.arange(1.0 / K, 0.96, 0.01)
        best_tau = 1.0 / K
        best_f_beta = -1
        
        preds = np.argmax(softmax_scores, axis=1)
        max_probs = np.max(softmax_scores, axis=1)
        
        for tau in tau_range:
            decisive_mask = max_probs >= tau
            
            n_abs = np.sum(~decisive_mask)
            n_cd = np.sum((preds == true_labels) & decisive_mask)
            n_wd = np.sum((preds != true_labels) & decisive_mask)
            
            precision = n_cd / (n_cd + n_wd + 1e-10)
            # Recall denominator includes wrong-decisive trials (false negatives).
            recall = n_cd / (n_cd + n_wd + n_abs + 1e-10)
            
            beta_squared = self.f_beta ** 2
            f_beta = ((1 + beta_squared) * precision * recall) / \
                    (beta_squared * precision + recall + 1e-10)
            
            if f_beta > best_f_beta:
                best_f_beta = f_beta
                best_tau = float(tau)
                
        self.chow_tau = best_tau
        print(f"    Optimal Chow tau: {best_tau:.3f} (F-{self.f_beta}={best_f_beta:.3f})")
        return best_tau
    
    def calibrate(self, model, val_data):
        """Calibrate conformal predictor"""
        print(f"Calibrating conformal predictor using {len(val_data)} validation samples...")
        print(f"  Gating method: {self.gate_method}")
        
        softmax_scores, true_labels = self._get_softmax_scores(model, val_data)
        self.n_classes = softmax_scores.shape[1]
        
        # --- Pure Chow: optimize tau and return early ---
        if self.gate_method == 'chow':
            self._optimize_chow_threshold(softmax_scores, true_labels)
            return

        # --- Conformal prediction path (selective gating) ---
        if self.optimize_params:
            if self.method in ['RAPS', 'RAPS-UW']:
                # DISJOINT SPLIT: tune lambda on the first half of the
                # calibration set only, so lambda* is independent of the
                # second half from which q_hat is computed (use_ltt branch
                # below). Preserves split-conformal validity.
                n_half = len(softmax_scores) // 2
                optimal_lambda, f_lambda = self.optimize_reg_lambda(
                    softmax_scores[:n_half], true_labels[:n_half]
                )
                if optimal_lambda is not None:
                    self.reg_lambda = optimal_lambda
                    self.optimal_reg_lambda = optimal_lambda
            
            print(f"  Using user-specified alpha={self.alpha:.3f} (target coverage: {1-self.alpha:.1%})")
            print(f"  Note: optimize_params=True only tunes lambda, not alpha")
        
        if self.use_ltt:
            n = len(val_data)
            learn_size = n // 2
            
            learn_softmax = softmax_scores[:learn_size]
            learn_labels = true_labels[:learn_size]
            learn_scores = self._compute_nonconformity_scores(learn_softmax, learn_labels)
            
            test_softmax = softmax_scores[learn_size:]
            test_labels = true_labels[learn_size:]
            test_scores = self._compute_nonconformity_scores(test_softmax, test_labels)
            
            print(f"  LTT: Learning optimal confidence threshold on {learn_size} samples...")
            self.confidence_threshold = self._learn_confidence_threshold(
                learn_softmax, learn_labels, learn_scores
            )
            
            self.calib_scores = test_scores
            n_test = len(test_scores)
            level_adjusted = (1.0 - self.alpha) * (1.0 + 1.0 / n_test)
            q_level = min(1.0, np.ceil(level_adjusted * n_test) / n_test)
            self.q_hat = np.quantile(test_scores, q_level)
            
            print(f"  LTT: Learned confidence threshold: {self.confidence_threshold:.4f}")
            print(f"  Calibration quantile (q_hat) on test split: {self.q_hat:.4f}")
            print(f"  Effective quantile level: {q_level:.4f}")
            
        else:
            calib_scores = self._compute_nonconformity_scores(softmax_scores, true_labels)
            self.calib_scores = calib_scores

            n = len(calib_scores)
            level_adjusted = (1.0 - self.alpha) * (1.0 + 1.0 / n) 
            q_level = min(1.0, np.ceil(level_adjusted * n) / n)
            self.q_hat = np.quantile(calib_scores, q_level)
            
            print(f"  Calibration quantile (q_hat): {self.q_hat:.4f}")
            print(f"  Effective quantile level: {q_level:.4f}")
        
        # Debug block
        print(f"\n  === CALIBRATION DEBUG ===")
        print(f"  Number of calibration samples: {len(self.calib_scores)}")
        print(f"  Calibration scores - min: {np.min(self.calib_scores):.4f}, max: {np.max(self.calib_scores):.4f}")
        print(f"  Calibration scores - mean: {np.mean(self.calib_scores):.4f}, median: {np.median(self.calib_scores):.4f}")
        print(f"  q_hat: {self.q_hat:.4f}")
        
        if self.optimize_params:
            print(f"  Optimized parameters:")
            if self.optimal_alpha is not None:
                print(f"    alpha: {self.optimal_alpha:.3f}")
            if self.optimal_reg_lambda is not None:
                print(f"    reg_lambda: {self.optimal_reg_lambda:.3f}")
        
        for percentile in [0, 25, 50, 75, 90, 95, 99, 100]:
            print(f"    {percentile}th percentile: {np.percentile(self.calib_scores, percentile):.4f}")
        
        test_sets_on_calib = self._construct_prediction_sets(softmax_scores if not self.use_ltt else test_softmax)
        set_size_counts = {}
        for ps in test_sets_on_calib:
            size = len(ps)
            set_size_counts[size] = set_size_counts.get(size, 0) + 1
        
        print(f"  If we apply q_hat to calibration set:")
        for size in sorted(set_size_counts.keys()):
            count = set_size_counts[size]
            print(f"    Size {size}: {count} samples ({count/len(test_sets_on_calib)*100:.1f}%)")
        print(f"  === END DEBUG ===\n")
        
        return self.q_hat
    
    def _learn_confidence_threshold(self, softmax_scores, true_labels, nonconformity_scores):
        """Learn optimal confidence threshold for LTT"""
        from scipy.stats import entropy
        
        max_probs = np.max(softmax_scores, axis=1)
        
        entropies = np.array([entropy(probs) for probs in softmax_scores])
        max_entropy = np.log(self.n_classes)
        normalized_entropies = entropies / max_entropy
        entropy_confidence = 1.0 - normalized_entropies
        
        combined_confidence = 0.7 * max_probs + 0.3 * entropy_confidence
        
        sorted_indices = np.argsort(-combined_confidence)
        
        best_threshold = 0.0
        best_score = -1.0
        
        n_samples = len(softmax_scores)
        predictions = np.argmax(softmax_scores, axis=1)
        
        level_adjusted = (1.0 - self.alpha) * (1.0 + 1.0 / n_samples)
        q_level = min(1.0, np.ceil(level_adjusted * n_samples) / n_samples)
        q_hat_learn = np.quantile(nonconformity_scores, q_level)
        
        for percentile in range(10, 91, 5):
            threshold_idx = int(n_samples * percentile / 100)
            singleton_indices = sorted_indices[:threshold_idx]
            cp_indices = sorted_indices[threshold_idx:]
            
            singleton_correct = np.sum(predictions[singleton_indices] == true_labels[singleton_indices])
            singleton_coverage = singleton_correct / len(singleton_indices) if len(singleton_indices) > 0 else 0
            
            cp_coverage_count = 0
            for idx in cp_indices:
                if nonconformity_scores[idx] <= q_hat_learn:
                    cp_coverage_count += 1
            cp_coverage = cp_coverage_count / len(cp_indices) if len(cp_indices) > 0 else 0
            
            overall_coverage = (singleton_correct + cp_coverage_count) / n_samples
            
            if overall_coverage >= (1 - self.alpha):
                score = percentile / 100.0
                if score > best_score:
                    best_score = score
                    best_threshold = combined_confidence[sorted_indices[threshold_idx-1]] if threshold_idx > 0 else 0.0
        
        if best_threshold == 0.0:
            best_threshold = 0.9
            print(f"  LTT: No valid threshold found, using default {best_threshold:.4f}")
        
        return best_threshold
    
    def _compute_credibility_confidence(self, p_values, indices=None):
        """Compute credibility and confidence from p-values"""
        if indices is not None:
            p_values_subset = p_values[indices]
        else:
            p_values_subset = p_values
        
        credibility = np.max(p_values_subset, axis=1)
        
        p_values_sorted = np.sort(p_values_subset, axis=1)
        second_largest_p = p_values_sorted[:, -2]
        confidence = 1.0 - second_largest_p
        
        return {
            'credibility_mean': float(np.mean(credibility)),
            'credibility_std': float(np.std(credibility)),
            'credibility_min': float(np.min(credibility)),
            'credibility_max': float(np.max(credibility)),
            'confidence_mean': float(np.mean(confidence)),
            'confidence_std': float(np.std(confidence)),
            'confidence_min': float(np.min(confidence)),
            'confidence_max': float(np.max(confidence))
        }
    
    def _compute_p_values(self, test_softmax_scores):
        """Compute p-values for each (test_sample, candidate_label) pair"""
        n_test = test_softmax_scores.shape[0]
        n_calib = len(self.calib_scores)
        p_values = np.zeros((n_test, self.n_classes))
        
        for i in range(n_test):
            for y in range(self.n_classes):
                test_score = self._compute_nonconformity_score_for_label(
                    test_softmax_scores[i], y
                )
                
                count = np.sum(self.calib_scores >= test_score)
                p_values[i, y] = (count + 1) / (n_calib + 1)
        
        return p_values
    
    def _analyze_by_set_size(self, prediction_sets, true_labels, softmax_scores, p_values):
        """Analyze results by prediction set size"""
        predictions = np.argmax(softmax_scores, axis=1)
        size_analysis = {}
        
        for size in sorted(set(len(ps) for ps in prediction_sets)):
            mask = np.array([len(ps) == size for ps in prediction_sets])
            indices = np.where(mask)[0]
            
            coverage = np.mean([true_labels[i] in prediction_sets[i] for i in indices])
            base_acc = np.mean(predictions[indices] == true_labels[indices])
            count = len(indices)
            
            subset_pred_sets = [prediction_sets[i] for i in indices]
            f_scores = self.compute_f_beta_score(
                subset_pred_sets, 
                true_labels[indices], 
                softmax_scores[indices]
            )
            
            cred_conf = self._compute_credibility_confidence(p_values, indices)
            
            size_analysis[size] = {
                'count': count,
                'percentage': float(count / len(prediction_sets) * 100),
                'coverage': float(coverage),
                'base_accuracy': float(base_acc),
                **f_scores,
                **cred_conf
            }
        
        return size_analysis
    
    def _analyze_by_label(self, prediction_sets, true_labels, softmax_scores, p_values):
        """Analyze results by true label"""
        predictions = np.argmax(softmax_scores, axis=1)
        label_analysis = {}
        
        for label in sorted(set(true_labels)):
            mask = (true_labels == label)
            indices = np.where(mask)[0]
            
            coverage = np.mean([true_labels[i] in prediction_sets[i] for i in indices])
            base_acc = np.mean(predictions[indices] == true_labels[indices])
            avg_set_size = np.mean([len(prediction_sets[i]) for i in indices])
            count = len(indices)
            
            subset_pred_sets = [prediction_sets[i] for i in indices]
            f_scores = self.compute_f_beta_score(
                subset_pred_sets, 
                true_labels[indices], 
                softmax_scores[indices]
            )
            
            cred_conf = self._compute_credibility_confidence(p_values, indices)
            
            label_analysis[label] = {
                'count': count,
                'percentage': float(count / len(prediction_sets) * 100),
                'coverage': float(coverage),
                'base_accuracy': float(base_acc),
                'avg_set_size': float(avg_set_size),
                **f_scores,
                **cred_conf
            }
        
        return label_analysis
    
    def _analyze_by_set_size_and_label(self, prediction_sets, true_labels, softmax_scores, p_values):
        """Analyze results by both set size and true label"""
        predictions = np.argmax(softmax_scores, axis=1)
        analysis = {}
        
        for size in sorted(set(len(ps) for ps in prediction_sets)):
            for label in sorted(set(true_labels)):
                mask = np.array([len(prediction_sets[i]) == size and true_labels[i] == label 
                                for i in range(len(prediction_sets))])
                indices = np.where(mask)[0]
                
                if len(indices) == 0:
                    continue
                
                coverage = np.mean([true_labels[i] in prediction_sets[i] for i in indices])
                base_correct = (predictions[indices] == true_labels[indices])
                base_acc_mean = np.mean(base_correct)
                base_acc_std = np.std(base_correct.astype(float))
                
                true_class_probs = np.array([softmax_scores[i, true_labels[i]] for i in indices])
                
                subset_pred_sets = [prediction_sets[i] for i in indices]
                f_scores = self.compute_f_beta_score(
                    subset_pred_sets, 
                    true_labels[indices], 
                    softmax_scores[indices]
                )
                
                cred_conf = self._compute_credibility_confidence(p_values, indices)
                
                analysis[(size, label)] = {
                    'count': len(indices),
                    'coverage': float(coverage),
                    'base_accuracy': float(base_acc_mean),
                    'base_accuracy_std': float(base_acc_std),
                    'true_class_prob_mean': float(np.mean(true_class_probs)),
                    'true_class_prob_std': float(np.std(true_class_probs)),
                    **f_scores,
                    **cred_conf
                }
        
        return analysis
    
    def _construct_prediction_sets(self, test_softmax_scores):
        """
        Construct prediction sets for test samples.
        
        For gate_method='chow': pure selective prediction (no CP).
        For gate_method='selective': standard conformal prediction.
        """
        n_test = test_softmax_scores.shape[0]
        prediction_sets = []
        
        # --- Pure Chow path: no CP involvement ---
        if self.gate_method == 'chow':
            tau = getattr(self, 'chow_tau', 0.5)
            preds = np.argmax(test_softmax_scores, axis=1)
            max_probs = np.max(test_softmax_scores, axis=1)
            for i in range(n_test):
                if max_probs[i] >= tau:
                    prediction_sets.append([int(preds[i])])
                else:
                    prediction_sets.append([])
            return prediction_sets

        # --- Conformal prediction path (selective gating) ---
        
        # Compute confidence scores if using LTT
        if self.use_ltt and self.confidence_threshold is not None:
            from scipy.stats import entropy
            
            max_probs = np.max(test_softmax_scores, axis=1)
            entropies = np.array([entropy(probs) for probs in test_softmax_scores])
            max_entropy = np.log(self.n_classes)
            normalized_entropies = entropies / max_entropy
            entropy_confidence = 1.0 - normalized_entropies
            combined_confidence = 0.7 * max_probs + 0.3 * entropy_confidence
        
        if self.method in ['THR', 'softmax']:
            for i in range(n_test):
                # LTT: Check if this sample should be singleton
                if self.use_ltt and self.confidence_threshold is not None:
                    if combined_confidence[i] >= self.confidence_threshold:
                        pred_set = [int(np.argmax(test_softmax_scores[i]))]  # FIX: was missing
                        prediction_sets.append(pred_set)
                        continue
                
                # Standard CP
                pred_set = []
                for y in range(self.n_classes):
                    score = self._compute_nonconformity_score_for_label(
                        test_softmax_scores[i], y
                    )
                    if score <= self.q_hat:
                        pred_set.append(int(y))
                
                if len(pred_set) == 0:
                    pred_set = [int(np.argmax(test_softmax_scores[i]))]
                
                prediction_sets.append(pred_set)
        
        elif self.method in ['APS', 'APS-UW']:
            for i in range(n_test):
                # LTT: Check if this sample should be singleton
                if self.use_ltt and self.confidence_threshold is not None:
                    if combined_confidence[i] >= self.confidence_threshold:
                        pred_set = [int(np.argmax(test_softmax_scores[i]))]  # FIX: was missing
                        prediction_sets.append(pred_set)
                        continue
                
                # Standard APS
                probs = test_softmax_scores[i]
                sorted_indices = np.argsort(-probs)
                
                pred_set = []
                cumsum = 0.0
                
                for idx in sorted_indices:
                    cumsum += probs[idx]
                    
                    if self.method == 'APS-UW':
                        beta = 0.5
                        uncertainty = 1.0 - np.max(probs)
                        adjusted_cumsum = cumsum * (1.0 + beta * uncertainty)
                    else:
                        adjusted_cumsum = cumsum
                    
                    pred_set.append(int(idx))
                    
                    if adjusted_cumsum > self.q_hat:
                        break
                
                if len(pred_set) == 0:
                    pred_set = [int(sorted_indices[0])]
                
                prediction_sets.append(pred_set)
        
        elif self.method in ['RAPS', 'RAPS-UW']:
            reg_lambda = self.reg_lambda if self.reg_lambda is not None else 0.01
            
            for i in range(n_test):
                # LTT: Check if this sample should be singleton
                if self.use_ltt and self.confidence_threshold is not None:
                    if combined_confidence[i] >= self.confidence_threshold:
                        pred_set = [int(np.argmax(test_softmax_scores[i]))]  # FIX: was missing
                        prediction_sets.append(pred_set)
                        continue
                
                # Standard RAPS
                probs = test_softmax_scores[i]
                sorted_indices = np.argsort(-probs)
                
                pred_set = []
                cumsum = 0.0
                
                for position, idx in enumerate(sorted_indices):
                    cumsum += probs[idx]
                    regularization = reg_lambda * (position + 1)
                    
                    if self.method == 'RAPS-UW':
                        beta = 0.5
                        uncertainty = 1.0 - np.max(probs)
                        adjusted_score = (cumsum + regularization) * (1.0 + beta * uncertainty)
                    else:
                        adjusted_score = cumsum + regularization
                    
                    pred_set.append(int(idx))
                    
                    if adjusted_score > self.q_hat:
                        break
                
                if len(pred_set) == 0:
                    pred_set = [int(sorted_indices[0])]
                
                prediction_sets.append(pred_set)
        
        return prediction_sets
    
    def predict(self, model, test_data):
        """Make conformal predictions on test data with comprehensive analysis"""
        print(f"Making conformal predictions on {len(test_data)} test samples...")
        print(f"  Gating method: {self.gate_method}")
        
        if self.gate_method != 'chow' and self.q_hat is None:
            raise ValueError("Must calibrate before making predictions!")
        
        softmax_scores, true_labels = self._get_softmax_scores(model, test_data)
        
        n_test = len(test_data)
        
        # p-values only for conformal methods (requires calib_scores)
        if self.gate_method == 'chow':
            p_values = np.zeros((n_test, self.n_classes))  # FIX: placeholder for Chow
        else:
            p_values = self._compute_p_values(softmax_scores)
        
        prediction_sets = self._construct_prediction_sets(softmax_scores)
        
        coverage_list = [true_labels[i] in pred_set for i, pred_set in enumerate(prediction_sets)]
        coverage = np.mean(coverage_list)
        
        set_sizes = [len(pred_set) for pred_set in prediction_sets]
        avg_set_size = np.mean(set_sizes)
        median_set_size = np.median(set_sizes)
        
        predictions = np.argmax(softmax_scores, axis=1)
        test_accuracy = np.mean(predictions == true_labels)
        
        singleton_mask = np.array([len(ps) == 1 for ps in prediction_sets])
        if singleton_mask.sum() > 0:
            singleton_correct = np.array([true_labels[i] in prediction_sets[i] 
                                        for i in range(n_test)])[singleton_mask]
            singleton_accuracy = singleton_correct.mean()
            singleton_fraction = singleton_mask.mean()
        else:
            singleton_accuracy = 0.0
            singleton_fraction = 0.0
        
        # Compute rejection statistics
        rejection_mask = np.array([len(ps) == 0 for ps in prediction_sets])
        rejection_fraction = rejection_mask.mean()
        
        # Overall F-score
        overall_f_scores = self.compute_f_beta_score(
            prediction_sets, true_labels, softmax_scores
        )
        
        # Overall credibility and confidence
        overall_cred_conf = self._compute_credibility_confidence(p_values)
        
        # Comprehensive analysis
        set_size_analysis = self._analyze_by_set_size(prediction_sets, true_labels, softmax_scores, p_values)
        label_analysis = self._analyze_by_label(prediction_sets, true_labels, softmax_scores, p_values)
        set_size_label_analysis = self._analyze_by_set_size_and_label(
            prediction_sets, true_labels, softmax_scores, p_values
        )
        
        results = {
            'prediction_sets': prediction_sets,
            'coverage': float(coverage),
            'avg_set_size': float(avg_set_size),
            'median_set_size': float(median_set_size),
            'test_accuracy': float(test_accuracy),
            'singleton_accuracy': float(singleton_accuracy),
            'singleton_fraction': float(singleton_fraction),
            'rejection_fraction': float(rejection_fraction),
            'n_test': n_test,
            'target_coverage': 1.0 - self.alpha,
            'set_sizes': set_sizes,
            'coverage_list': coverage_list,
            'p_values': p_values,
            **overall_f_scores,
            **overall_cred_conf,
            'set_size_analysis': set_size_analysis,
            'label_analysis': label_analysis,
            'set_size_label_analysis': set_size_label_analysis
        }
        
        self._print_results(results)
        
        return results
    
    def _print_results(self, results):
        """Print results with comprehensive analysis"""
        
        print(f"  Conformal Prediction Results:")
        print(f"    Target coverage: {results['target_coverage']:.3f}")
        print(f"    Actual coverage: {results['coverage']:.3f}")
        print(f"    Average set size: {results['avg_set_size']:.3f}")
        print(f"    Median set size: {results['median_set_size']:.1f}")
        print(f"    Test accuracy (argmax): {results['test_accuracy']:.3f}")
        print(f"    Singleton fraction: {results['singleton_fraction']:.3f}")
        print(f"    Singleton accuracy: {results['singleton_accuracy']:.3f}")
        print(f"    Rejection fraction: {results['rejection_fraction']:.3f}")
        
        print(f"\n  Overall F-{self.f_beta} Score Metrics:")
        print(f"    F-{self.f_beta}: {results['f_beta']:.3f}")
        print(f"    Precision: {results['precision']:.3f}")
        print(f"    Recall: {results['recall']:.3f}")
        print(f"    Singleton Correct: {results['singleton_correct']}")
        print(f"    Singleton Wrong: {results['singleton_wrong']}")
        print(f"    Uncertain: {results['uncertain']}")
        
        print(f"\n  Traditional CP Metrics:")
        print(f"    Average Credibility: {results['credibility_mean']:.3f} ± {results['credibility_std']:.3f}")
        print(f"    Average Confidence: {results['confidence_mean']:.3f} ± {results['confidence_std']:.3f}")
        
        print(f"\n  Breakdown by Prediction Set Size:")
        print(f"    {'Size':<6} {'Count':<8} {'%':<8} {'Coverage':<10} {'BaseAcc':<10} "
              f"{'F-{self.f_beta}':<10} {'Precision':<12} {'Recall':<10}")
        print(f"    {'-'*86}")
        for size in sorted(results['set_size_analysis'].keys()):
            stats = results['set_size_analysis'][size]
            print(f"    {size:<6} {stats['count']:<8} {stats['percentage']:>6.1f}%  "
                  f"{stats['coverage']:>8.3f}  {stats['base_accuracy']:>8.3f}  "
                  f"{stats['f_beta']:>8.3f}  {stats['precision']:>10.3f}  "
                  f"{stats['recall']:>8.3f}")
        
        print(f"\n  Breakdown by True Label:")
        print(f"    {'Label':<6} {'Count':<8} {'%':<8} {'Coverage':<10} {'BaseAcc':<10} {'SetSize':<10} "
              f"{'F-{self.f_beta}':<10} {'Precision':<12} {'Recall':<10}")
        print(f"    {'-'*106}")
        for label in sorted(results['label_analysis'].keys()):
            stats = results['label_analysis'][label]
            print(f"    {label:<6} {stats['count']:<8} {stats['percentage']:>6.1f}%  "
                  f"{stats['coverage']:>8.3f}  {stats['base_accuracy']:>8.3f}  "
                  f"{stats['avg_set_size']:>8.3f}  {stats['f_beta']:>8.3f}  "
                  f"{stats['precision']:>10.3f}  {stats['recall']:>8.3f}")
        
        print(f"\n  Breakdown by Set Size AND True Label:")
        print(f"    {'Size':<5} {'Label':<6} {'Count':<7} {'Cov':<7} {'Acc':<15} {'P(softmax)':<18} "
              f"{'F-{self.f_beta}':<10} {'Prec':<10} {'Recall':<10}")
        print(f"    {'-'*116}")
        for (size, label) in sorted(results['set_size_label_analysis'].keys()):
            stats = results['set_size_label_analysis'][(size, label)]
            print(f"    {size:<5} {label:<6} {stats['count']:<7} "
                  f"{stats['coverage']:<7.3f} "
                  f"{stats['base_accuracy']:.3f}±{stats['base_accuracy_std']:.3f}   "
                  f"{stats['true_class_prob_mean']:.3f}±{stats['true_class_prob_std']:.3f}      "
                  f"{stats['f_beta']:<10.3f} {stats['precision']:<10.3f} "
                  f"{stats['recall']:<10.3f}")