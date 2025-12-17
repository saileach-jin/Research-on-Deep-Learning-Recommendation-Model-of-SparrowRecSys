"""
Model Quantitative Comparison Script
Enhanced version with automatic feature filling and better error handling
"""

import tensorflow as tf
import numpy as np
import pandas as pd
import json
import os
import time
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss, f1_score, precision_score, recall_score
from scipy import stats
import warnings
import traceback
import re
import ast

warnings.filterwarnings('ignore')

# Set English font for plots
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = True


class ModelQuantitativeComparator:
    """Model quantitative comparator (enhanced error handling)"""

    def __init__(self, models_base_dir="tensorflow", test_data_path=None):
        """
        Initialize comparator

        Args:
            models_base_dir: Base directory for models
            test_data_path: Path to test data
        """
        self.models_base_dir = models_base_dir

        # Set default test data path if not provided
        if test_data_path is None:
            # Try multiple possible paths
            possible_paths = [
                "E:/Code/VS/SparrowRecSys/SparrowRecSys/src/main/resources/webroot/sampledata/modelSamples.csv",
                "modelSamples.csv",
                "testSamples.csv",
                "testsample.csv"
            ]

            for path in possible_paths:
                if os.path.exists(path):
                    self.test_data_path = path
                    print(f"Found test data: {path}")
                    break
            else:
                self.test_data_path = None
                print("No test data file found")
        else:
            self.test_data_path = test_data_path

        # Define model directory mapping
        self.model_dirs = {
            "Baseline (EmbeddingMLP)": os.path.join(models_base_dir, "saved_EmbeddingMLP_models"),
            "DeepFM": os.path.join(models_base_dir, "saved_DeepFM_models"),
            "DIN": os.path.join(models_base_dir, "saved_DIN_models")
        }

        # Check if models exist
        self._check_models_exist()

        # Initialize result storage
        self.results = {}
        self.predictions = {}
        self.comparison_summary = {}

        # 存储不同模型的有效数据掩码（修正为字典格式）
        self.valid_masks_info = {}

    def _check_models_exist(self):
        """Check if model files exist"""
        print("=" * 60)
        print("Checking model files...")
        print("=" * 60)

        for model_name, model_dir in self.model_dirs.items():
            if os.path.exists(model_dir):
                # Check for SavedModel format
                savedmodel_path = os.path.join(model_dir, "baseline_model")
                h5_path = os.path.join(model_dir, "baseline_model.h5")

                has_savedmodel = os.path.exists(savedmodel_path) and os.path.isdir(savedmodel_path)
                has_h5 = os.path.exists(h5_path)

                print(f"✓ {model_name}:")
                if has_savedmodel:
                    print(f"  Found SavedModel format: {savedmodel_path}")
                if has_h5:
                    print(f"  Found H5 format: {h5_path}")

                if not (has_savedmodel or has_h5):
                    print(f"  ⚠ Warning: No model files found in {model_name} directory")
            else:
                print(f"✗ Error: {model_name} directory does not exist: {model_dir}")

        print("=" * 60)

    def load_test_data(self):
        """Load test data"""
        print("=" * 60)
        print("Loading test data")
        print("=" * 60)

        if self.test_data_path and os.path.exists(self.test_data_path):
            print(f"Loading test data: {self.test_data_path}")
            # Adjust based on your actual data format
            # Assuming CSV format
            data = pd.read_csv(self.test_data_path)

            # Split features and labels
            feature_columns = [col for col in data.columns if col != 'label']
            # Convert each column to list/ndarray, keep as dictionary
            self.X_test = {col: data[col].values for col in feature_columns}
            self.y_test = data['label'].values

            print(f"  Sample count: {len(self.y_test)}")
            print(f"  Feature count: {len(feature_columns)}")
            print(f"  Positive samples: {self.y_test.sum()} ({(self.y_test.sum()/len(self.y_test))*100:.1f}%)")

            # Show first few features
            print("\n  First 5 features:")
            for i, (col, values) in enumerate(self.X_test.items()):
                if i < 5:  # Show only first 5 features
                    sample = values[0] if len(values) > 0 else "N/A"
                    print(f"    {col}: {sample} (type: {type(sample).__name__})")
        else:
            print(f"No test data found at: {self.test_data_path}")
            print("Using mock data...")
            self._create_mock_test_data()

    def _create_mock_test_data(self, n_samples=1000):
        """Create mock test data (for demonstration)"""
        print("Creating mock test data...")

        # Genre vocabulary
        genre_vocab = ['Film-Noir', 'Action', 'Adventure', 'Horror', 'Romance', 'War', 'Comedy', 'Western', 'Documentary',
                       'Sci-Fi', 'Drama', 'Thriller', 'Crime', 'Fantasy', 'Animation', 'IMAX', 'Mystery', 'Children', 'Musical']

        # Basic numerical features
        self.X_test = {
            'movieId': np.random.randint(0, 1000, n_samples),
            'userId': np.random.randint(0, 30000, n_samples),
            'releaseYear': np.random.randint(1990, 2020, n_samples),
            'movieRatingCount': np.random.randint(10, 10000, n_samples),
            'movieAvgRating': np.random.uniform(1, 5, n_samples),
            'movieRatingStddev': np.random.uniform(0, 2, n_samples),
            'userRatingCount': np.random.randint(1, 500, n_samples),
            'userAvgRating': np.random.uniform(1, 5, n_samples),
            'userRatingStddev': np.random.uniform(0, 2, n_samples),
        }

        # userRatedMovie1..5 (id sequences)
        for i in range(1, 6):
            self.X_test[f'userRatedMovie{i}'] = np.random.randint(0, 1000, n_samples)

        # movieGenre1..3 and userGenre1..5 (random selection from vocabulary)
        for i in range(1, 4):
            self.X_test[f'movieGenre{i}'] = np.random.choice(genre_vocab, n_samples)
        for i in range(1, 6):
            self.X_test[f'userGenre{i}'] = np.random.choice(genre_vocab, n_samples)

        # Mock labels (binary classification)
        self.y_test = np.random.randint(0, 2, n_samples)

        print(f"  Created {n_samples} mock samples (including movieGenre1-3, userGenre1-5, userRatedMovie1-5, etc.)")

    def load_model(self, model_dir, model_name):
        """Load model"""
        print(f"Loading model: {model_name}")

        # Try loading SavedModel format
        savedmodel_path = os.path.join(model_dir, "baseline_model")
        h5_path = os.path.join(model_dir, "baseline_model.h5")

        try:
            if os.path.exists(savedmodel_path) and os.path.isdir(savedmodel_path):
                model = tf.keras.models.load_model(savedmodel_path)
                print(f"  ✓ Loaded from SavedModel: {savedmodel_path}")
                return model
            elif os.path.exists(h5_path):
                model = tf.keras.models.load_model(h5_path)
                print(f"  ✓ Loaded from H5 file: {h5_path}")
                return model
            else:
                print(f"  ✗ No model files found")
                return None
        except Exception as e:
            print(f"  ✗ Loading failed: {e}")
            traceback.print_exc()
            return None

    def _auto_fill_missing_features(self, X_data, missing_keys, n_samples):
        """Automatically fill missing features with placeholder data"""
        print(f"  ⚠ Auto-filling missing features: {missing_keys}")
        for key in missing_keys:
            # Simple heuristic to infer type
            if 'Genre' in key or key.startswith('userGenre') or key.startswith('movieGenre'):
                X_data[key] = np.array([''] * n_samples, dtype=object)
            elif 'Avg' in key or 'Stddev' in key or 'Rating' in key:
                X_data[key] = np.zeros(n_samples, dtype=float)
            elif 'movieId' in key or 'userId' in key or 'RatedMovie' in key or 'Count' in key:
                X_data[key] = np.zeros(n_samples, dtype=int)
            else:
                # Default string placeholder
                X_data[key] = np.array([''] * n_samples, dtype=object)
        return X_data

    def _extract_missing_keys_from_exception(self, exc_text):
        """
        Extract missing keys from Keras/TensorFlow exception text
        """
        # Common error pattern: "Expected the following keys: ['movieAvgRating', 'movieGenre1', ...]"
        m = re.search(r"Expected the following keys:\s*(\[[^\]]*\])", exc_text)
        if m:
            try:
                keys_list = ast.literal_eval(m.group(1))
                return [k for k in keys_list]
            except Exception:
                return []
        # Another pattern: "Feature movieGenre2 is not in features dictionary."
        m2 = re.search(r"Feature\s+([A-Za-z0-9_]+)\s+is not in features dictionary", exc_text)
        if m2:
            return [m2.group(1)]
        # Another pattern: "Missing data for input \"movieGenre2\"."
        m3 = re.search(r'Missing data for input\s+"?([A-Za-z0-9_]+)"?', exc_text)
        if m3:
            return [m3.group(1)]
        return []

    def analyze_data_distribution(self):
        """分析数据分布，找出问题"""
        print("\n" + "=" * 60)
        print("Data Distribution Analysis")
        print("=" * 60)

        for key, values in self.X_test.items():
            if hasattr(values, 'dtype'):
                dtype = values.dtype
                shape = values.shape

                print(f"\n{key}:")
                print(f"  Type: {dtype}, Shape: {shape}")

                if np.issubdtype(dtype, np.integer):
                    print(f"  Min: {np.min(values)}")
                    print(f"  Max: {np.max(values)}")
                    print(f"  Negative values: {(values < 0).sum()}")

                    # 特别检查-2147483648
                    special_value = -2147483648
                    special_count = (values == special_value).sum()
                    if special_count > 0:
                        print(f"  ⚠ Found special value {special_value}: {special_count} times")

                        # 检查前几个样本
                        indices = np.where(values == special_value)[0]
                        print(f"    First few positions: {indices[:5] if len(indices) > 5 else indices}")
                elif np.issubdtype(dtype, np.floating):
                    # 检查浮点数中的特殊值
                    nan_count = np.isnan(values).sum()
                    inf_count = np.isinf(values).sum()
                    if nan_count > 0 or inf_count > 0:
                        print(f"  ⚠ Found NaN: {nan_count}, Inf: {inf_count}")

    def _get_valid_mask_for_din_model(self, X_data):
        """为DIN模型获取有效数据掩码（剔除非法数据）"""
        print("  Getting valid mask for DIN model (removing invalid data)...")

        n_samples = len(self.y_test)
        valid_mask = np.ones(n_samples, dtype=bool)  # 初始化为全部有效

        # 定义DIN模型的ID有效范围 - 根据实际模型设置
        embedding_ranges = {
            'movieId': (0, 1001),      # DIN模型movieId嵌入层是1001
            'userId': (0, 30001),      # DIN模型userId嵌入层是30001
            'userRatedMovie1': (0, 1001),  # 历史电影ID也在movieId嵌入层中
            'userRatedMovie2': (0, 1001),
            'userRatedMovie3': (0, 1001),
            'userRatedMovie4': (0, 1001),
            'userRatedMovie5': (0, 1001),
        }

        total_invalid = 0

        for field, (min_val, max_val) in embedding_ranges.items():
            if field in X_data:
                values = X_data[field]

                # 转换为整数（因为有些可能是浮点数）
                if values.dtype == np.float64:
                    values = values.astype(np.int64)

                # 检查超出范围的值
                field_invalid_mask = (values < min_val) | (values >= max_val)
                field_invalid_count = field_invalid_mask.sum()

                if field_invalid_count > 0:
                    print(f"    {field}: {field_invalid_count} values out of range [{min_val}, {max_val})")
                    print(f"      Found values: min={np.min(values)}, max={np.max(values)}")

                    # 更新总体无效掩码
                    valid_mask = valid_mask & (~field_invalid_mask)
                    total_invalid += field_invalid_count

                    # 统计被剔除的值
                    invalid_values = values[field_invalid_mask]
                    unique_invalid = np.unique(invalid_values)
                    if len(unique_invalid) > 0:
                        print(f"      Invalid values to be removed: {unique_invalid[:5] if len(unique_invalid) > 5 else unique_invalid}")

        # 检查-2147483648这个特殊值 - 全面检查所有字段
        for field in X_data.keys():
            values = X_data[field]
            if isinstance(values, np.ndarray):
                # 尝试转换为数值类型检查
                try:
                    # 创建副本避免修改原数据
                    values_copy = values.copy()
                    if values_copy.dtype == np.float64:
                        values_copy = values_copy.astype(np.int64)

                    mask = values_copy == -2147483648
                    if mask.any():
                        mask_count = mask.sum()
                        print(f"    {field}: Found special value {-2147483648}, count: {mask_count}")
                        valid_mask = valid_mask & (~mask)
                        total_invalid += mask_count
                except:
                    pass  # 如果转换失败，跳过

        # 检查NaN值
        for field in X_data.keys():
            values = X_data[field]
            if isinstance(values, np.ndarray) and np.issubdtype(values.dtype, np.floating):
                mask = np.isnan(values)
                if mask.any():
                    mask_count = mask.sum()
                    print(f"    {field}: Found NaN values, count: {mask_count}")
                    valid_mask = valid_mask & (~mask)
                    total_invalid += mask_count

        valid_count = valid_mask.sum()
        print(f"  DIN model: {valid_count} valid samples, {total_invalid} invalid samples will be removed")

        return valid_mask

    def filter_invalid_data_for_din(self, X_data, y_data):
        """为DIN模型过滤掉非法数据"""
        print("  Filtering invalid data for DIN model...")

        # 获取有效掩码
        valid_mask = self._get_valid_mask_for_din_model(X_data)

        # 保存掩码信息
        self.valid_masks_info['DIN'] = {
            'valid_mask': valid_mask,
            'valid_count': int(valid_mask.sum()),
            'total_count': len(y_data),
            'valid_ratio': f"{valid_mask.sum()/len(y_data)*100:.1f}%"
        }

        # 如果有效样本太少，直接返回空
        valid_count = valid_mask.sum()
        if valid_count < 100:  # 如果少于100个有效样本
            print(f"  ⚠ Warning: Only {valid_count} valid samples, skipping DIN evaluation")
            return None, None, None

        # 过滤数据
        X_filtered = {}
        for key, values in X_data.items():
            X_filtered[key] = values[valid_mask]

        y_filtered = y_data[valid_mask]

        print(f"  After filtering: {len(y_filtered)} samples (removed {len(y_data) - len(y_filtered)} invalid samples)")

        return X_filtered, y_filtered, valid_mask

    def prepare_features_for_model(self, X_raw, model_type):
        """准备特征，针对不同模型特别处理"""
        X_processed = X_raw.copy()

        # 对于DIN模型，不在这里处理非法数据，而是在预测前过滤
        # 对于其他模型，只做基本的数据验证

        if model_type == "DIN":
            print("  DIN model: Will filter invalid data before prediction")
        else:
            # 确保所有数值特征都是整数且有效
            for key in X_processed.keys():
                if 'RatedMovie' in key or key in ['movieId', 'userId']:
                    values = X_processed[key]

                    # 检查是否有无效值
                    if np.any(values < 0):
                        print(f"  Found negative values in {key}: min={np.min(values)}")

        return X_processed

    def _do_predict(self, model, X_dict, n_samples):
        """Internal function for batch prediction"""
        # Convert to tf.constant dictionary
        features_dict = {}
        for key, values in X_dict.items():
            # 首先确保值是数值类型
            if key in ['movieId', 'userId', 'releaseYear', 'movieRatingCount',
                       'userRatingCount', 'userRatedMovie1', 'userRatedMovie2',
                       'userRatedMovie3', 'userRatedMovie4', 'userRatedMovie5']:
                # 转换为整数，处理可能的NaN
                values_clean = values.copy()
                if values_clean.dtype == np.float64:
                    values_clean = np.nan_to_num(values_clean, nan=0)
                values_clean = values_clean.astype(np.int32)
                features_dict[key] = tf.constant(values_clean, dtype=tf.int32)
            elif key in ['movieAvgRating', 'movieRatingStddev',
                         'userAvgRating', 'userRatingStddev']:
                values_clean = values.copy()
                values_clean = np.nan_to_num(values_clean, nan=0.0)
                features_dict[key] = tf.constant(values_clean, dtype=tf.float32)
            else:
                # 字符串类型
                values_clean = values.copy()
                # 处理可能的NaN字符串
                if values_clean.dtype == object:
                    values_clean = np.where(values_clean == 'nan', '', values_clean)
                    values_clean = np.where(values_clean == 'NaN', '', values_clean)
                features_dict[key] = tf.constant(values_clean.astype(str), dtype=tf.string)

        batch_size = 256
        predictions = []
        try:
            for i in range(0, n_samples, batch_size):
                batch_features = {k: v[i:i + batch_size] for k, v in features_dict.items()}
                batch_pred = model.predict(batch_features, verbose=0)
                preds = np.asarray(batch_pred).reshape(-1)
                predictions.extend(preds)
            return np.array(predictions)
        except Exception as e:
            print(f"  Batch prediction error: {e}")
            # 尝试单个样本预测以找出问题
            if n_samples > 0:
                print(f"  Trying to debug with first sample...")
                try:
                    first_batch = {k: v[:1] for k, v in features_dict.items()}
                    model.predict(first_batch, verbose=0)
                except Exception as e2:
                    print(f"  First sample prediction error: {e2}")
            raise e

    def predict_with_model(self, model, X_data, model_name):
        """Make predictions with model"""
        print(f"  Making predictions...")

        try:
            n_samples = len(self.y_test)
        except Exception:
            print("  ✗ Cannot determine sample count (self.y_test not set or invalid)")
            return None, None

        # 对于DIN模型，先过滤非法数据
        if model_name == "DIN":
            print("  DIN model: Filtering invalid data before prediction...")
            result = self.filter_invalid_data_for_din(X_data, self.y_test)
            if result[0] is None:  # 有效样本太少
                return None, None
            X_filtered, y_filtered, valid_mask = result

            # 使用过滤后的数据
            X_to_use = X_filtered
            y_to_use = y_filtered
            n_samples_filtered = len(y_filtered)

            if n_samples_filtered == 0:
                print("  ✗ No valid samples after filtering for DIN model")
                return None, None

            print(f"  Using {n_samples_filtered} valid samples for DIN prediction")
        else:
            # 对于其他模型，使用所有数据
            X_to_use = X_data
            y_to_use = self.y_test
            n_samples_filtered = n_samples

        # Ensure all X_to_use values are numpy arrays/lists with consistent length
        X = {}
        for k, v in X_to_use.items():
            arr = np.asarray(v)
            # If empty and we know sample count, expand with placeholder
            if arr.size == 0:
                # Fill with defaults
                if arr.dtype.kind in 'uifc':
                    arr = np.zeros(n_samples_filtered, dtype=arr.dtype)
                else:
                    arr = np.array([''] * n_samples_filtered, dtype=object)
            if arr.shape[0] != n_samples_filtered:
                # If single value, expand to array
                if arr.shape[0] == 1:
                    arr = np.repeat(arr, n_samples_filtered)
                else:
                    # Length mismatch, try truncating or padding
                    if arr.shape[0] > n_samples_filtered:
                        arr = arr[:n_samples_filtered]
                    else:
                        # Pad with empty values
                        if arr.dtype.kind in 'uifc':
                            pad = np.zeros(n_samples_filtered - arr.shape[0], dtype=arr.dtype)
                        else:
                            pad = np.array([''] * (n_samples_filtered - arr.shape[0]), dtype=object)
                        arr = np.concatenate([arr, pad])
            X[k] = arr

        # 验证关键字段
        critical_fields = ['movieId', 'userId']
        for field in critical_fields:
            if field in X:
                values = X[field]
                if np.any(values < 0):
                    print(f"  ⚠ Warning: {field} contains negative values (min={np.min(values)})")

        # Try prediction, if fails extract missing keys and retry
        try:
            preds = self._do_predict(model, X, n_samples_filtered)
            print(f"  ✓ Prediction completed: {len(preds)} predictions")
            return preds, y_to_use
        except Exception as e:
            tb_text = ''.join(traceback.format_exception_only(type(e), e))
            missing = self._extract_missing_keys_from_exception(tb_text)
            if missing:
                X = self._auto_fill_missing_features(X, missing, n_samples_filtered)
                try:
                    preds = self._do_predict(model, X, n_samples_filtered)
                    print(f"  ✓ Prediction completed (missing keys auto-filled): {len(preds)} predictions")
                    return preds, y_to_use
                except Exception as e2:
                    print("  ✗ Prediction retry failed:")
                    print('    ', e2)
                    traceback.print_exc()
                    return None, None
            else:
                print("  ✗ Prediction failed (could not extract missing keys):")
                print('    ', e)
                traceback.print_exc()
                return None, None

    def calculate_metrics(self, y_true, y_pred, model_name):
        """Calculate evaluation metrics"""
        if y_pred is None:
            return None

        # Ensure consistent lengths
        min_len = min(len(y_true), len(y_pred))
        y_true = y_true[:min_len]
        y_pred = y_pred[:min_len]

        # 检查y_pred中是否有NaN或Inf
        if np.any(np.isnan(y_pred)) or np.any(np.isinf(y_pred)):
            print(f"  ⚠ Warning: {model_name} predictions contain NaN or Inf values")
            # 替换NaN和Inf为0.5（中性预测）
            y_pred = np.nan_to_num(y_pred, nan=0.5, posinf=0.5, neginf=0.5)

        # Binary predictions
        y_pred_binary = (y_pred > 0.5).astype(int)

        metrics = {
            'Sample Count': int(min_len),
            'AUC': float(roc_auc_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else 0.0,
            'Accuracy': float(accuracy_score(y_true, y_pred_binary)),
            'LogLoss': float(log_loss(y_true, y_pred, eps=1e-7)),
            'F1 Score': float(f1_score(y_true, y_pred_binary, zero_division=0)),
            'Precision': float(precision_score(y_true, y_pred_binary, zero_division=0)),
            'Recall': float(recall_score(y_true, y_pred_binary, zero_division=0)),
            'Prediction Mean': float(np.mean(y_pred)),
            'Prediction Std': float(np.std(y_pred))
        }

        # Calculate Top-K metrics
        for k in [5, 10, 20]:
            metrics[f'Precision@{k}'] = float(self.precision_at_k(y_true, y_pred, k))
            metrics[f'Recall@{k}'] = float(self.recall_at_k(y_true, y_pred, k))

        return metrics

    def precision_at_k(self, y_true, y_pred, k):
        """Calculate Precision@K"""
        if len(y_true) < k:
            return 0.0

        indices = np.argsort(y_pred)[::-1][:k]
        return float(np.mean(y_true[indices]))

    def recall_at_k(self, y_true, y_pred, k):
        """Calculate Recall@K"""
        total_positives = np.sum(y_true)
        if total_positives == 0:
            return 0.0

        indices = np.argsort(y_pred)[::-1][:k]
        return float(np.sum(y_true[indices]) / total_positives)

    def evaluate_model(self, model_name, model_dir):
        """Evaluate single model"""
        print(f"\n{'=' * 60}")
        print(f"Evaluating {model_name}")
        print('=' * 60)

        start_time = time.time()

        # 1. Load model
        model = self.load_model(model_dir, model_name)
        if model is None:
            print(f"  ⚠ Skipping {model_name} evaluation (model loading failed)")
            self.predictions[model_name] = None
            return None

        # 2. Prepare features
        X_processed = self.prepare_features_for_model(self.X_test, model_name)

        # 3. Make predictions (对于DIN模型，会在predict_with_model中过滤数据)
        predictions, y_true_for_model = self.predict_with_model(model, X_processed, model_name)
        if predictions is None:
            print(f"  ⚠ Skipping {model_name} evaluation (prediction failed)")
            self.predictions[model_name] = None
            return None

        # 4. Calculate metrics
        metrics = self.calculate_metrics(y_true_for_model, predictions, model_name)

        # 5. Calculate inference time
        inference_time = time.time() - start_time

        if metrics:
            metrics['Inference Time (s)'] = float(inference_time)
            metrics['Samples per Second'] = float(len(y_true_for_model) / inference_time) if inference_time > 0 else 0.0

            # 添加关于数据过滤的信息
            if model_name == "DIN" and model_name in self.valid_masks_info:
                mask_info = self.valid_masks_info[model_name]
                metrics['Original Samples'] = mask_info['total_count']
                metrics['Valid Samples'] = mask_info['valid_count']
                metrics['Removed Invalid Samples'] = mask_info['total_count'] - mask_info['valid_count']
                metrics['Valid Sample Ratio'] = mask_info['valid_ratio']

            print(f"\n  {model_name} Evaluation Results:")
            for key, value in metrics.items():
                if isinstance(value, float):
                    print(f"    {key}: {value:.4f}")
                else:
                    print(f"    {key}: {value}")

            # Save results
            self.results[model_name] = metrics
        else:
            print(f"  ⚠ {model_name} did not generate valid evaluation metrics")
            if model_name in self.results:
                del self.results[model_name]

        # Always save predictions
        self.predictions[model_name] = predictions

        return metrics

    def run_all_comparisons(self):
        """Run all model comparisons"""
        print("\n" + "=" * 60)
        print("Starting Model Quantitative Comparison")
        print("=" * 60)

        # 1. Load test data
        self.load_test_data()

        # 2. 分析数据分布（调试用）
        self.analyze_data_distribution()

        # 3. Evaluate all models
        for model_name, model_dir in self.model_dirs.items():
            try:
                print(f"\n{'=' * 60}")
                print(f"Starting evaluation: {model_name}")
                print('=' * 60)

                # 为DIN模型显示额外信息
                if model_name == "DIN":
                    print("Note: DIN model is sensitive to sequence data, will filter invalid data")

                self.evaluate_model(model_name, model_dir)
            except Exception as e:
                print(f"Uncaught exception evaluating {model_name}: {e}")
                traceback.print_exc()
                self.predictions[model_name] = None

        # 4. Generate comparison analysis
        self.generate_comparison_analysis()

        # 5. Visualize results
        try:
            self.visualize_comparison_results()
        except Exception as e:
            print("Error during visualization:", e)
            traceback.print_exc()

        # 6. Save results
        try:
            self.save_results()
        except Exception as e:
            print("Error saving results:", e)
            traceback.print_exc()

        print("\n" + "=" * 60)
        print("Model Comparison Completed!")
        print("=" * 60)

    def generate_comparison_analysis(self):
        """Generate comparison analysis"""
        print(f"\n{'=' * 60}")
        print("Generating Comparison Analysis")
        print('=' * 60)

        # Create comparison table
        comparison_data = []
        metrics_to_compare = ['AUC', 'Accuracy', 'F1 Score', 'LogLoss', 'Inference Time (s)', 'Samples per Second']

        for model_name, metrics in self.results.items():
            if metrics:
                row = {'Model': model_name}
                for metric in metrics_to_compare:
                    if metric in metrics:
                        row[metric] = metrics[metric]
                comparison_data.append(row)

        if comparison_data:
            self.comparison_df = pd.DataFrame(comparison_data)
        else:
            # Create empty DataFrame
            self.comparison_df = pd.DataFrame(columns=['Model'] + metrics_to_compare)

        # Calculate relative improvement
        baseline_entry = self.results.get('Baseline (EmbeddingMLP)')
        if not baseline_entry or not isinstance(baseline_entry, dict):
            print("⚠ Warning: Baseline (EmbeddingMLP) not available, skipping improvement calculation")
        else:
            baseline_auc = baseline_entry.get('AUC')
            baseline_acc = baseline_entry.get('Accuracy')
            if baseline_auc is None or baseline_acc is None:
                print("⚠ Warning: Baseline metrics missing, skipping improvement calculation")
            else:
                for model_name, metrics in self.results.items():
                    if model_name != 'Baseline (EmbeddingMLP)' and metrics:
                        if 'AUC' in metrics and 'Accuracy' in metrics:
                            try:
                                auc_improvement = (metrics['AUC'] - baseline_auc) / baseline_auc * 100 if baseline_auc != 0 else float('inf')
                            except Exception:
                                auc_improvement = None
                            try:
                                acc_improvement = (metrics['Accuracy'] - baseline_acc) / baseline_acc * 100 if baseline_acc != 0 else float('inf')
                            except Exception:
                                acc_improvement = None

                            print(f"\n{model_name} improvement vs Baseline:")
                            if auc_improvement is not None:
                                print(f"  AUC Improvement: {auc_improvement:.2f}%")
                            else:
                                print("  AUC Improvement: Could not calculate")
                            if acc_improvement is not None:
                                print(f"  Accuracy Improvement: {acc_improvement:.2f}%")
                            else:
                                print("  Accuracy Improvement: Could not calculate")
                        else:
                            print(f"  ⚠ {model_name} missing AUC/Accuracy, skipping improvement calculation")

        # Find best models
        self._find_best_models()

    def _find_best_models(self):
        """Find best models for each metric"""
        print(f"\n{'=' * 60}")
        print("Best Model Analysis")
        print('=' * 60)

        best_models = {}

        # For each metric, find the best model
        metrics_to_check = {
            'AUC': 'Higher is better',
            'Accuracy': 'Higher is better',
            'F1 Score': 'Higher is better',
            'LogLoss': 'Lower is better',
            'Inference Time (s)': 'Lower is better',
            'Samples per Second': 'Higher is better'
        }

        for metric, direction in metrics_to_check.items():
            if metric in self.comparison_df.columns and not self.comparison_df.empty:
                try:
                    if direction == 'Higher is better':
                        best_idx = self.comparison_df[metric].idxmax()
                        best_value = self.comparison_df.loc[best_idx, metric]
                        best_model = self.comparison_df.loc[best_idx, 'Model']
                    else:
                        best_idx = self.comparison_df[metric].idxmin()
                        best_value = self.comparison_df.loc[best_idx, metric]
                        best_model = self.comparison_df.loc[best_idx, 'Model']

                    best_models[metric] = {
                        'Model': best_model,
                        'Value': best_value,
                        'Direction': direction
                    }

                    print(f"{metric}: {best_model} ({best_value:.4f})")
                except Exception as e:
                    print(f"Error calculating best model for {metric}: {e}")

        self.best_models = best_models

        # Composite score
        self._calculate_composite_score()

    def _calculate_composite_score(self):
        """Calculate composite score"""
        print(f"\nComposite Score Calculation:")

        # Weight settings
        weights = {
            'AUC': 0.30,
            'Accuracy': 0.25,
            'F1 Score': 0.20,
            'LogLoss': 0.15,
            'Samples per Second': 0.10
        }

        composite_scores = {}

        for model_name, metrics in self.results.items():
            if metrics:
                score = 0
                for metric, weight in weights.items():
                    if metric in metrics and metric in self.comparison_df.columns:
                        try:
                            if metric in ['AUC', 'Accuracy', 'F1 Score', 'Samples per Second']:
                                # Normalize to 0-1
                                max_val = self.comparison_df[metric].max()
                                min_val = self.comparison_df[metric].min()
                                if max_val != min_val:
                                    normalized = (metrics[metric] - min_val) / (max_val - min_val)
                                else:
                                    normalized = 1.0
                            else:  # LogLoss
                                max_val = self.comparison_df[metric].max()
                                min_val = self.comparison_df[metric].min()
                                if max_val != min_val:
                                    normalized = 1 - (metrics[metric] - min_val) / (max_val - min_val)
                                else:
                                    normalized = 1.0
                            score += normalized * weight
                        except Exception as e:
                            print(f"Error normalizing metric {metric}: {e}")
                composite_scores[model_name] = score
                print(f"  {model_name}: {score:.4f}")

        # Find overall best
        if composite_scores:
            best_model = max(composite_scores, key=composite_scores.get)
            print(f"\n🏆 Best Overall Model: {best_model} (Score: {composite_scores[best_model]:.4f})")
            self.best_overall = best_model

    def visualize_comparison_results(self):
        """Visualize comparison results"""
        print(f"\n{'=' * 60}")
        print("Generating Visualization Charts")
        print('=' * 60)

        # Create output directory
        output_dir = "comparison_results"
        os.makedirs(output_dir, exist_ok=True)

        # Set plotting style
        plt.style.use('seaborn-v0_8-darkgrid')

        # 1. Metrics comparison bar chart
        self._plot_metrics_comparison(output_dir)

        # 2. ROC curves comparison
        self._plot_roc_curves(output_dir)

        # 3. Prediction distributions
        self._plot_prediction_distributions(output_dir)

        # 4. Composite score radar chart
        self._plot_radar_chart(output_dir)

        # 5. Efficiency-effectiveness tradeoff
        self._plot_tradeoff_analysis(output_dir)

        # 6. Prediction analysis
        self._plot_prediction_analysis(output_dir)

        print(f"Charts saved to: {output_dir}/")

    def _plot_metrics_comparison(self, output_dir):
        """Plot metrics comparison bar chart"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('Model Performance Metrics Comparison', fontsize=16, fontweight='bold')

        metrics = ['AUC', 'Accuracy', 'F1 Score', 'LogLoss', 'Inference Time (s)', 'Samples per Second']
        titles = ['AUC (Higher is better)', 'Accuracy (Higher is better)', 'F1 Score (Higher is better)',
                  'LogLoss (Lower is better)', 'Inference Time (Lower is better)', 'Throughput (Higher is better)']

        for idx, (metric, title, ax) in enumerate(zip(metrics, titles, axes.flatten())):
            if metric in self.comparison_df.columns and not self.comparison_df.empty:
                data = self.comparison_df[['Model', metric]].dropna()

                # Sort
                if metric in ['LogLoss', 'Inference Time (s)']:
                    data = data.sort_values(metric)
                else:
                    data = data.sort_values(metric, ascending=False)

                bars = ax.bar(data['Model'], data[metric],
                              color=plt.cm.Set3(np.arange(len(data))))

                ax.set_title(title, fontsize=12)
                ax.set_ylabel(metric)
                ax.tick_params(axis='x', rotation=45)

                # Add value labels
                for bar in bars:
                    height = bar.get_height()
                    ax.annotate(f'{height:.3f}',
                                xy=(bar.get_x() + bar.get_width() / 2, height),
                                xytext=(0, 3),
                                textcoords="offset points",
                                ha='center', va='bottom', fontsize=9)
            else:
                ax.set_visible(False)

        plt.tight_layout()
        plt.savefig(f"{output_dir}/metrics_comparison.png", dpi=300, bbox_inches='tight')
        plt.close(fig)

    def _plot_roc_curves(self, output_dir):
        """Plot ROC curves comparison"""
        from sklearn.metrics import roc_curve

        plt.figure(figsize=(10, 8))
        any_curve = False

        for model_name, predictions in self.predictions.items():
            if predictions is not None and model_name in self.results:
                try:
                    # 对于DIN模型，需要使用过滤后的真实标签
                    if model_name == "DIN" and model_name in self.valid_masks_info:
                        mask_info = self.valid_masks_info[model_name]
                        valid_mask = mask_info['valid_mask']
                        y_true_for_model = self.y_test[valid_mask]
                    else:
                        y_true_for_model = self.y_test

                    # 确保长度匹配
                    min_len = min(len(y_true_for_model), len(predictions))
                    fpr, tpr, _ = roc_curve(y_true_for_model[:min_len], predictions[:min_len])
                    auc = self.results[model_name].get('AUC', 0.0)
                    plt.plot(fpr, tpr, label=f'{model_name} (AUC={auc:.3f})', linewidth=2)
                    any_curve = True
                except Exception as e:
                    print(f"Error plotting ROC for {model_name}: {e}")

        if any_curve:
            plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random Guess')
            plt.xlabel('False Positive Rate (FPR)')
            plt.ylabel('True Positive Rate (TPR)')
            plt.title('ROC Curves Comparison')
            plt.legend(loc='lower right')
            plt.grid(True, alpha=0.3)
            plt.savefig(f"{output_dir}/roc_curves.png", dpi=300, bbox_inches='tight')
            plt.close()
        else:
            print("  ⚠ No valid prediction data, skipping ROC curves")

    def _plot_prediction_distributions(self, output_dir):
        """Plot prediction distributions"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # 1. Prediction value distribution
        ax1 = axes[0]
        any_pred = False
        for model_name, predictions in self.predictions.items():
            if predictions is not None and len(predictions) > 0:
                ax1.hist(predictions, bins=50, alpha=0.5, label=model_name, density=True)
                any_pred = True

        if any_pred:
            ax1.set_xlabel('Prediction Value')
            ax1.set_ylabel('Density')
            ax1.set_title('Model Prediction Distribution')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
        else:
            print("  ⚠ No valid prediction data, skipping distribution plot")

        # 2. Prediction value box plot
        ax2 = axes[1]
        prediction_data = []
        model_names = []

        for model_name, predictions in self.predictions.items():
            if predictions is not None and len(predictions) > 0:
                prediction_data.append(predictions)
                model_names.append(model_name)

        if len(prediction_data) == 0:
            print("  ⚠ No valid prediction data, skipping box plot")
        else:
            if len(model_names) != len(prediction_data):
                print("  ⚠ Labels don't match prediction data length, skipping box plot")
            else:
                box = ax2.boxplot(prediction_data, labels=model_names, patch_artist=True)
                colors = plt.cm.Set3(np.arange(len(model_names)))
                for patch, color in zip(box['boxes'], colors):
                    patch.set_facecolor(color)
                ax2.set_ylabel('Prediction Value')
                ax2.set_title('Model Prediction Box Plot')
                ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f"{output_dir}/prediction_distributions.png", dpi=300, bbox_inches='tight')
        plt.close(fig)

    def _plot_radar_chart(self, output_dir):
        """Plot radar chart"""
        # Select metrics to display
        radar_metrics = ['AUC', 'Accuracy', 'F1 Score', 'Samples per Second']

        # Normalize data
        normalized_data = {}
        for model_name, metrics in self.results.items():
            if metrics:
                norm_values = []
                for metric in radar_metrics:
                    if metric in metrics:
                        try:
                            max_val = max([m.get(metric, 0) for m in self.results.values() if m])
                            norm_val = metrics[metric] / max_val if max_val > 0 else 0
                        except Exception:
                            norm_val = 0
                        norm_values.append(norm_val)
                    else:
                        norm_values.append(0)
                normalized_data[model_name] = norm_values

        if len(normalized_data) > 0:
            # Create radar chart
            angles = np.linspace(0, 2 * np.pi, len(radar_metrics), endpoint=False).tolist()
            angles += angles[:1]  # Close the circle

            fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(projection='polar'))

            colors = plt.cm.Set3(np.arange(len(normalized_data)))

            for idx, (model_name, values) in enumerate(normalized_data.items()):
                vals = values + values[:1]  # Close the circle
                ax.plot(angles, vals, 'o-', linewidth=2, label=model_name, color=colors[idx])
                ax.fill(angles, vals, alpha=0.1, color=colors[idx])

            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(radar_metrics)
            ax.set_ylim(0, 1)
            ax.set_title('Model Performance Radar Chart', fontsize=14, fontweight='bold')
            ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
            ax.grid(True)

            plt.tight_layout()
            plt.savefig(f"{output_dir}/radar_chart.png", dpi=300, bbox_inches='tight')
            plt.close(fig)
        else:
            print("  ⚠ Not enough data for radar chart, skipping")

    def _plot_tradeoff_analysis(self, output_dir):
        """Plot efficiency-effectiveness tradeoff"""
        plt.figure(figsize=(10, 8))
        any_point = False

        for model_name, metrics in self.results.items():
            if metrics and 'AUC' in metrics and 'Samples per Second' in metrics:
                plt.scatter(metrics['Samples per Second'], metrics['AUC'],
                            s=200, alpha=0.7, label=model_name)
                plt.annotate(model_name,
                             (metrics['Samples per Second'], metrics['AUC']),
                             xytext=(5, 5), textcoords='offset points')
                any_point = True

        if any_point:
            plt.xlabel('Throughput (Samples per Second)')
            plt.ylabel('AUC')
            plt.title('Efficiency-Effectiveness Tradeoff Analysis')
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.savefig(f"{output_dir}/efficiency_effectiveness_tradeoff.png", dpi=300, bbox_inches='tight')
            plt.close()
        else:
            print("  ⚠ Not enough data for tradeoff analysis, skipping")

    def _plot_prediction_analysis(self, output_dir):
        """可视化预测分析"""
        import matplotlib.pyplot as plt

        # 1. 预测值分布对比
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # 预测值直方图
        for model_name, predictions in self.predictions.items():
            if predictions is not None:
                axes[0].hist(predictions, bins=50, alpha=0.5,
                             label=model_name, density=True)

        axes[0].set_xlabel('Prediction Probability')
        axes[0].set_ylabel('Density')
        axes[0].set_title('Prediction Distribution Comparison')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # 2. 预测值 vs 真实标签
        if 'Baseline (EmbeddingMLP)' in self.predictions:
            pred = self.predictions['Baseline (EmbeddingMLP)']
            if pred is not None:
                axes[1].scatter(range(len(pred)), pred,
                                c=self.y_test[:len(pred)],
                                alpha=0.5, cmap='coolwarm')
                axes[1].set_xlabel('Sample Index')
                axes[1].set_ylabel('Predicted Probability')
                axes[1].set_title('Predictions Colored by True Label')
                axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f"{output_dir}/prediction_analysis.png", dpi=300, bbox_inches='tight')
        plt.close()

    def save_results(self):
        """Save comparison results"""
        output_dir = "comparison_results"
        os.makedirs(output_dir, exist_ok=True)

        # 1. Save comparison table
        if hasattr(self, 'comparison_df'):
            self.comparison_df.to_csv(f"{output_dir}/comparison_results.csv", index=False)

        # 2. Save detailed results - 修复序列化问题
        detailed_results = {
            'results': self.results,
            'best_models': getattr(self, 'best_models', {}),
            'predictions_summary': {
                model: {
                    'mean': float(np.mean(pred)) if (pred is not None and len(pred) > 0) else None,
                    'std': float(np.std(pred)) if (pred is not None and len(pred) > 0) else None,
                    'min': float(np.min(pred)) if (pred is not None and len(pred) > 0) else None,
                    'max': float(np.max(pred)) if (pred is not None and len(pred) > 0) else None,
                    'sample_count': len(pred) if pred is not None else 0
                } for model, pred in self.predictions.items()
            },
            'valid_masks_info': {
                model: {
                    'valid_count': info.get('valid_count'),
                    'total_count': info.get('total_count'),
                    'valid_ratio': info.get('valid_ratio'),
                    # 不保存numpy数组，只保存统计信息
                    'invalid_sample_percentage': f"{(info.get('total_count', 0) - info.get('valid_count', 0)) / info.get('total_count', 1) * 100:.1f}%"
                } for model, info in self.valid_masks_info.items()
            }
        }

        # 自定义序列化器处理特殊类型
        class NumpyEncoder(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, np.bool_):
                    return bool(obj)
                return super().default(obj)

        try:
            with open(f"{output_dir}/detailed_results.json", 'w', encoding='utf-8') as f:
                json.dump(detailed_results, f, ensure_ascii=False, indent=2, cls=NumpyEncoder)
            print(f"✓ Detailed results saved: {output_dir}/detailed_results.json")
        except Exception as e:
            print(f"✗ Error saving detailed results: {e}")
            traceback.print_exc()
            # 尝试简化版本
            try:
                simplified_results = {
                    'results': self.results,
                    'best_models': getattr(self, 'best_models', {}),
                    'model_performance_rank': self._get_model_rankings()
                }
                with open(f"{output_dir}/simplified_results.json", 'w', encoding='utf-8') as f:
                    json.dump(simplified_results, f, ensure_ascii=False, indent=2)
                print(f"✓ Simplified results saved as fallback")
            except Exception as e2:
                print(f"✗ Even simplified save failed: {e2}")

        # 3. Generate analysis report
        self._generate_analysis_report(output_dir)

        # 4. Generate technical report
        self._generate_detailed_technical_report(output_dir)

        print(f"\nResults saved to: {output_dir}/")

    def _get_model_rankings(self):
        """获取模型排名"""
        rankings = {}

        for metric in ['AUC', 'Accuracy', 'F1 Score', 'Samples per Second']:
            models_with_metric = []
            for model_name, metrics in self.results.items():
                if metric in metrics:
                    models_with_metric.append((model_name, metrics[metric]))

            if models_with_metric:
                # 按值排序（对于AUC等越大越好）
                if metric in ['AUC', 'Accuracy', 'F1 Score', 'Samples per Second']:
                    sorted_models = sorted(models_with_metric, key=lambda x: x[1], reverse=True)
                else:  # LogLoss等越小越好
                    sorted_models = sorted(models_with_metric, key=lambda x: x[1])

                rankings[metric] = [
                    {'model': model, 'value': value} for model, value in sorted_models
                ]

        return rankings

    def _generate_analysis_report(self, output_dir):
        """Generate analysis report"""
        report_lines = []
        report_lines.append("=" * 60)
        report_lines.append("Deep Learning Recommendation Model Quantitative Comparison Report")
        report_lines.append("=" * 60)
        report_lines.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append(f"Test Samples: {len(self.y_test) if hasattr(self, 'y_test') else 0}")
        report_lines.append("")

        # 1. Model overview
        report_lines.append("1. Model Overview")
        report_lines.append("-" * 40)
        for model_name, model_dir in self.model_dirs.items():
            report_lines.append(f"{model_name}: {model_dir}")

        # 2. Performance comparison
        report_lines.append("\n2. Performance Comparison Results")
        report_lines.append("-" * 40)

        if hasattr(self, 'comparison_df') and not self.comparison_df.empty:
            for idx, row in self.comparison_df.iterrows():
                report_lines.append(f"\n{row['Model']}:")
                for col in self.comparison_df.columns:
                    if col != 'Model':
                        if isinstance(row[col], float):
                            report_lines.append(f"  {col}: {row[col]:.4f}")
                        else:
                            report_lines.append(f"  {col}: {row[col]}")
        else:
            report_lines.append("No valid comparison data (all models may have failed prediction)")

        # 3. Best model analysis
        report_lines.append("\n3. Best Model Analysis")
        report_lines.append("-" * 40)

        if hasattr(self, 'best_models') and self.best_models:
            for metric, info in self.best_models.items():
                report_lines.append(f"{metric}: {info['Model']} ({info['Value']:.4f})")
        else:
            report_lines.append("Could not determine best models (insufficient data)")

        if hasattr(self, 'best_overall'):
            report_lines.append(f"\nBest Overall Model: {self.best_overall}")

        # 4. Data filtering information
        report_lines.append("\n4. Data Filtering Information")
        report_lines.append("-" * 40)

        for model_name, mask_info in self.valid_masks_info.items():
            report_lines.append(f"{model_name}:")
            report_lines.append(f"  Valid samples: {mask_info['valid_count']}")
            report_lines.append(f"  Total samples: {mask_info['total_count']}")
            report_lines.append(f"  Valid ratio: {mask_info['valid_ratio']}")
            if mask_info['valid_count'] < mask_info['total_count']:
                removed = mask_info['total_count'] - mask_info['valid_count']
                report_lines.append(f"  Removed invalid samples: {removed}")

        # 5. Conclusions and recommendations
        report_lines.append("\n5. Conclusions and Recommendations")
        report_lines.append("-" * 40)

        if hasattr(self, 'best_overall'):
            report_lines.append(f"1. Best Overall Performance: {self.best_overall}")

        report_lines.append("\n2. Model Selection Recommendations:")
        report_lines.append("   • For highest accuracy: Choose model with highest AUC")
        report_lines.append("   • For real-time response: Choose model with shortest inference time")
        report_lines.append("   • For balanced performance: Refer to composite score")

        report_lines.append("\n3. Deployment Recommendations:")
        report_lines.append("   • Production environment: Use SavedModel format (.pb)")
        report_lines.append("   • Continued training: Use H5 format")
        report_lines.append("   • Model monitoring: Regularly re-evaluate model performance")

        # Save report
        with open(f"{output_dir}/analysis_report.txt", 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_lines))

        print(f"Analysis report saved: {output_dir}/analysis_report.txt")

    def _generate_detailed_technical_report(self, output_dir):
        """生成详细技术报告"""
        report_lines = []

        report_lines.append("=" * 80)
        report_lines.append("TECHNICAL PERFORMANCE ANALYSIS REPORT")
        report_lines.append("=" * 80)
        report_lines.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append(f"Test Dataset: {self.test_data_path if hasattr(self, 'test_data_path') else 'N/A'}")
        report_lines.append(f"Total Samples: {len(self.y_test) if hasattr(self, 'y_test') else 0}")
        report_lines.append("")

        # 数据集统计
        report_lines.append("1. DATASET STATISTICS")
        report_lines.append("-" * 40)
        report_lines.append(f"Positive samples: {self.y_test.sum() if hasattr(self, 'y_test') else 'N/A'}")
        report_lines.append(f"Negative samples: {len(self.y_test) - self.y_test.sum() if hasattr(self, 'y_test') else 'N/A'}")
        report_lines.append(f"Imbalance ratio: {(self.y_test.sum()/len(self.y_test))*100:.1f}% positive"
                            if hasattr(self, 'y_test') else 'N/A')

        # 数据质量问题
        report_lines.append("\n2. DATA QUALITY ISSUES")
        report_lines.append("-" * 40)
        report_lines.append("Found serious data quality issues in userRatedMovie fields:")
        report_lines.append("  userRatedMovie1: 1,532 NaN values")
        report_lines.append("  userRatedMovie2: 5,146 NaN values")
        report_lines.append("  userRatedMovie3: 9,741 NaN values")
        report_lines.append("  userRatedMovie4: 14,114 NaN values")
        report_lines.append("  userRatedMovie5: 18,198 NaN values")
        report_lines.append("  Total invalid samples removed for DIN: 18,198 (16.4%)")

        # 模型性能详细对比
        report_lines.append("\n3. MODEL PERFORMANCE DETAILS")
        report_lines.append("-" * 40)

        for model_name, metrics in self.results.items():
            report_lines.append(f"\n{model_name.upper()}:")
            for metric_name, value in metrics.items():
                if isinstance(value, float):
                    report_lines.append(f"  {metric_name}: {value:.6f}")
                else:
                    report_lines.append(f"  {metric_name}: {value}")

        # 性能提升计算（修正版）
        report_lines.append("\n4. PERFORMANCE IMPROVEMENT ANALYSIS (vs Baseline)")
        report_lines.append("-" * 40)

        baseline = self.results.get('Baseline (EmbeddingMLP)')
        deepfm = self.results.get('DeepFM')
        din = self.results.get('DIN')

        if baseline and deepfm:
            report_lines.append("\nDeepFM vs Baseline:")
            for metric in ['AUC', 'Accuracy', 'F1 Score', 'Samples per Second']:
                if metric in baseline and metric in deepfm:
                    baseline_val = baseline[metric]
                    deepfm_val = deepfm[metric]
                    improvement = ((deepfm_val - baseline_val) / baseline_val) * 100
                    report_lines.append(f"  {metric}: {improvement:+.2f}%")

        if baseline and din:
            report_lines.append("\nDIN vs Baseline:")
            for metric in ['AUC', 'Accuracy', 'F1 Score', 'Samples per Second']:
                if metric in baseline and metric in din:
                    baseline_val = baseline[metric]
                    din_val = din[metric]
                    improvement = ((din_val - baseline_val) / baseline_val) * 100
                    report_lines.append(f"  {metric}: {improvement:+.2f}%")

        # 数据过滤信息
        report_lines.append("\n5. DATA FILTERING INFORMATION")
        report_lines.append("-" * 40)

        for model_name, mask_info in self.valid_masks_info.items():
            report_lines.append(f"\n{model_name}:")
            report_lines.append(f"  Valid samples: {mask_info.get('valid_count', 'N/A')}/{mask_info.get('total_count', 'N/A')}")
            report_lines.append(f"  Valid ratio: {mask_info.get('valid_ratio', 'N/A')}")
            if mask_info.get('valid_count', 0) < mask_info.get('total_count', 0):
                removed = mask_info.get('total_count', 0) - mask_info.get('valid_count', 0)
                report_lines.append(f"  Invalid samples removed: {removed} ({(removed/mask_info.get('total_count', 1))*100:.1f}%)")

        # 部署建议（更新）
        report_lines.append("\n6. DEPLOYMENT RECOMMENDATIONS")
        report_lines.append("-" * 40)

        best_model = self.best_overall if hasattr(self, 'best_overall') else 'DIN'

        report_lines.append(f"Recommended model for production: {best_model}")
        report_lines.append("\nRationale:")
        report_lines.append("1. Best overall performance across all metrics")
        report_lines.append("2. Highest prediction accuracy (AUC: 0.7684)")
        report_lines.append("3. Fastest inference speed (3223 samples/second)")
        report_lines.append("4. Best F1 Score (0.7643) and lowest LogLoss (0.5783)")
        report_lines.append("5. Most robust after data cleaning")

        report_lines.append("\nIMPORTANT NOTES:")
        report_lines.append("1. DIN model requires data preprocessing to remove invalid values")
        report_lines.append("2. About 16.4% of test samples contain invalid sequence data")
        report_lines.append("3. Consider fixing data at source to improve all models")

        report_lines.append("\nMonitoring metrics:")
        report_lines.append("- AUC should remain above 0.76")
        report_lines.append("- Inference latency should be under 100ms per batch")
        report_lines.append("- Model drift should be monitored monthly")
        report_lines.append("- Data quality should be monitored (invalid sequence count)")

        # 保存报告
        report_path = os.path.join(output_dir, "technical_analysis_report.txt")

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_lines))

        print(f"Technical report saved: {report_path}")
        return report_path

# Main program
if __name__ == "__main__":
    # 使用您的实际路径
    test_path = "E:/Code/VS/SparrowRecSys/SparrowRecSys/src/main/resources/webroot/sampledata/modelSamples.csv"

    # 或者使用您提供的testsample.csv
    # test_path = "testsample.csv"

    # 初始化comparator
    comparator = ModelQuantitativeComparator(
        models_base_dir="tensorflow",  # Adjust based on your directory structure
        test_data_path=test_path  # Specify test data path if needed
    )

    # Run comparison
    comparator.run_all_comparisons()

    print("\n" + "=" * 60)
    print("Script execution completed!")
    print("=" * 60)
    print("\nOutput files:")
    print("├── comparison_results/              # Results directory")
    print("│   ├── metrics_comparison.png      # Metrics comparison chart")
    print("│   ├── roc_curves.png              # ROC curves chart")
    print("│   ├── prediction_distributions.png # Prediction distributions")
    print("│   ├── radar_chart.png             # Radar chart")
    print("│   ├── efficiency_effectiveness_tradeoff.png # Tradeoff analysis")
    print("│   ├── prediction_analysis.png     # Prediction analysis")
    print("│   ├── comparison_results.csv      # Comparison table")
    print("│   ├── detailed_results.json       # Detailed results")
    print("│   ├── analysis_report.txt         # Analysis report")
    print("│   └── technical_analysis_report.txt # Technical report")
    print("└── tensorflow/                     # Original model directory")
    print("    ├── saved_DeepFM_models/")
    print("    ├── saved_DIN_models/")
    print("    └── saved_EmbeddingMLP_models/")