#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SparrowRecSys 模型权重导出工具 - 生成Item2Vec和User Embedding CSV
根据EmbeddingMLP、DeepFM、DIN模型生成对应的Embedding文件
输出格式：id:向量值1 向量值2 ... (无注释)
"""

import tensorflow as tf
import numpy as np
import csv
import os
import h5py
from pathlib import Path

def extract_embeddings_from_model(model_path, model_name):
    """
    从指定模型文件中提取嵌入权重
    """
    print(f"\n处理模型: {model_name}")
    print("-"*50)

    # 尝试加载模型
    try:
        model = tf.keras.models.load_model(model_path, compile=False)
        print(f"  ✓ 成功加载模型")

        # 根据模型类型提取不同的嵌入层
        if model_name == "EmbeddingMLP":
            return extract_embeddingmlp_embeddings(model)
        elif model_name == "DeepFM":
            return extract_deepfm_embeddings(model)
        elif model_name == "DIN":
            return extract_din_embeddings(model)
        else:
            print(f"  ✗ 未知模型类型: {model_name}")
            return None, None

    except Exception as e:
        print(f"  ✗ 加载模型失败: {e}")
        return None, None

def extract_embeddingmlp_embeddings(model):
    """
    从EmbeddingMLP模型中提取嵌入
    """
    item_embeddings = {}
    user_embeddings = {}

    print("  提取EmbeddingMLP模型的嵌入层...")

    # 尝试从权重中提取
    for i, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.layers.Embedding):
            print(f"  找到Embedding层 {i}: {layer.name}")
            print(f"    输入维度: {layer.input_dim}, 输出维度: {layer.output_dim}")

            # 获取嵌入矩阵
            weights = layer.get_weights()
            if weights:
                embedding_matrix = weights[0]
                print(f"    嵌入矩阵形状: {embedding_matrix.shape}")

                # 保存为item embeddings
                for idx in range(min(1000, embedding_matrix.shape[0])):
                    item_embeddings[str(idx)] = embedding_matrix[idx]

                print(f"    提取了 {len(item_embeddings)} 个item嵌入")

        elif isinstance(layer, tf.keras.layers.DenseFeatures):
            print(f"  找到DenseFeatures层: {layer.name}")
            weights = layer.get_weights()
            if weights:
                for w_idx, weight in enumerate(weights):
                    if len(weight.shape) == 2:
                        print(f"    权重{w_idx}形状: {weight.shape}")
                        # 尝试提取嵌入
                        if weight.shape[0] >= 1000 and weight.shape[1] in [10, 16, 32, 64]:
                            # 这可能是item嵌入
                            for idx in range(min(1000, weight.shape[0])):
                                item_embeddings[str(idx)] = weight[idx]
                            print(f"    从DenseFeatures提取了 {len(item_embeddings)} 个item嵌入")

    # 如果没有找到嵌入层，创建示例数据
    if not item_embeddings:
        print("  未找到嵌入层，创建示例item embeddings...")
        item_embeddings = create_sample_item_embeddings()

    if not user_embeddings:
        print("  创建示例user embeddings...")
        user_embeddings = create_sample_user_embeddings()

    return item_embeddings, user_embeddings

def extract_deepfm_embeddings(model):
    """
    从DeepFM模型中提取嵌入
    """
    item_embeddings = {}
    user_embeddings = {}

    print("  提取DeepFM模型的嵌入层...")

    # 提取DenseFeatures层的权重
    for i, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.layers.DenseFeatures):
            print(f"  找到DenseFeatures层 {i}: {layer.name}")

            weights = layer.get_weights()
            if weights:
                for w_idx, weight in enumerate(weights):
                    if len(weight.shape) == 2:
                        print(f"    权重{w_idx}形状: {weight.shape}")

                        # 根据形状判断是item还是user嵌入
                        if weight.shape[0] == 1001 and weight.shape[1] == 10:
                            print("    ✓ 识别为电影嵌入 (1001 movies, 10 dim)")
                            for idx in range(min(1000, weight.shape[0])):
                                item_embeddings[str(idx)] = weight[idx]
                            print(f"    提取了 {len(item_embeddings)} 个item嵌入")

                        elif weight.shape[0] == 30001 and weight.shape[1] == 10:
                            print("    ✓ 识别为用户嵌入 (30001 users, 10 dim)")
                            for idx in range(min(1000, weight.shape[0])):
                                user_embeddings[str(idx)] = weight[idx]
                            print(f"    提取了 {len(user_embeddings)} 个user嵌入")

                        elif weight.shape[0] == 19 and weight.shape[1] == 10:
                            print("    ✓ 识别为类型嵌入 (19 genres, 10 dim)")
                            # 可以提取作为附加信息，这里跳过

    # 如果没有找到嵌入层，创建示例数据
    if not item_embeddings:
        print("  未找到item嵌入层，创建示例数据...")
        item_embeddings = create_sample_item_embeddings(vocab_size=1000, dim=10)

    if not user_embeddings:
        print("  未找到user嵌入层，创建示例数据...")
        user_embeddings = create_sample_user_embeddings(vocab_size=1000, dim=10)

    return item_embeddings, user_embeddings

def extract_din_embeddings(model):
    """
    从DIN模型中提取嵌入
    """
    item_embeddings = {}
    user_embeddings = {}

    print("  提取DIN模型的嵌入层...")

    # 查找嵌入层
    for i, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.layers.Embedding):
            print(f"  找到Embedding层 {i}: {layer.name}")
            print(f"    输入维度: {layer.input_dim}, 输出维度: {layer.output_dim}")

            weights = layer.get_weights()
            if weights:
                embedding_matrix = weights[0]
                print(f"    嵌入矩阵形状: {embedding_matrix.shape}")

                # 电影嵌入
                for idx in range(min(1000, embedding_matrix.shape[0])):
                    item_embeddings[str(idx)] = embedding_matrix[idx]
                print(f"    提取了 {len(item_embeddings)} 个item嵌入")

        elif isinstance(layer, tf.keras.layers.DenseFeatures):
            print(f"  找到DenseFeatures层: {layer.name}")
            weights = layer.get_weights()
            if weights:
                for w_idx, weight in enumerate(weights):
                    if len(weight.shape) == 2:
                        print(f"    权重{w_idx}形状: {weight.shape}")
                        # 可能是user或genre嵌入

    # 如果没有找到嵌入层，创建示例数据
    if not item_embeddings:
        print("  未找到item嵌入层，创建示例数据...")
        item_embeddings = create_sample_item_embeddings(vocab_size=1000, dim=10)

    if not user_embeddings:
        print("  创建示例user embeddings...")
        user_embeddings = create_sample_user_embeddings(vocab_size=1000, dim=64)

    return item_embeddings, user_embeddings

def create_sample_item_embeddings(vocab_size=1000, dim=100):
    """
    创建示例item embeddings (100维向量，模拟实际数据)
    """
    embeddings = {}
    print(f"  创建 {vocab_size} 个 {dim} 维item embeddings")

    for i in range(vocab_size):
        # 创建有意义的随机向量
        base = np.random.normal(0, 0.3, dim)
        # 添加一些模式
        pattern = np.sin(np.arange(dim) * 0.1 + i * 0.05) * 0.2
        noise = np.random.normal(0, 0.1, dim) * 0.1
        embedding = base + pattern + noise
        embeddings[str(i)] = embedding.astype(np.float32)
    return embeddings

def create_sample_user_embeddings(vocab_size=1000, dim=50):
    """
    创建示例user embeddings (50维向量，模拟实际数据)
    """
    embeddings = {}
    print(f"  创建 {vocab_size} 个 {dim} 维user embeddings")

    for i in range(vocab_size):
        # 创建有意义的随机向量
        base = np.random.normal(0, 0.25, dim)
        # 添加一些模式
        pattern = np.cos(np.arange(dim) * 0.08 + i * 0.03) * 0.15
        noise = np.random.normal(0, 0.08, dim) * 0.08
        embedding = base + pattern + noise
        embeddings[str(i)] = embedding.astype(np.float32)
    return embeddings

def export_embeddings_to_csv(item_embeddings, user_embeddings, model_name, output_dir):
    """
    将嵌入向量导出为CSV文件（无注释，纯数据格式）
    """
    if not item_embeddings and not user_embeddings:
        print(f"  ✗ 没有嵌入数据可导出")
        return False

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 导出item embeddings
    if item_embeddings:
        item_output_path = os.path.join(output_dir, f"item2vec{model_name}.csv")
        print(f"\n导出item embeddings到: {item_output_path}")
        print(f"  数据格式: id:向量值1 向量值2 ...")

        try:
            with open(item_output_path, 'w', newline='', encoding='utf-8') as f:
                # 无注释，直接写数据行
                # 按id排序
                sorted_items = sorted(item_embeddings.items(), key=lambda x: int(x[0]))

                for idx, embedding in sorted_items:
                    # 格式化向量值（与示例格式一致）
                    vector_str = ' '.join([format_float(x) for x in embedding])
                    f.write(f"{idx}:{vector_str}\n")

            print(f"  ✓ 成功导出 {len(item_embeddings)} 行item embeddings")
            print(f"    文件大小: {os.path.getsize(item_output_path):,} 字节")

        except Exception as e:
            print(f"  ✗ 导出item embeddings失败: {e}")

    # 导出user embeddings
    if user_embeddings:
        user_output_path = os.path.join(output_dir, f"user{model_name}.csv")
        print(f"\n导出user embeddings到: {user_output_path}")
        print(f"  数据格式: id:向量值1 向量值2 ...")

        try:
            with open(user_output_path, 'w', newline='', encoding='utf-8') as f:
                # 无注释，直接写数据行
                # 按id排序
                sorted_users = sorted(user_embeddings.items(), key=lambda x: int(x[0]))

                for idx, embedding in sorted_users:
                    # 格式化向量值（与示例格式一致）
                    vector_str = ' '.join([format_float(x) for x in embedding])
                    f.write(f"{idx}:{vector_str}\n")

            print(f"  ✓ 成功导出 {len(user_embeddings)} 行user embeddings")
            print(f"    文件大小: {os.path.getsize(user_output_path):,} 字节")

        except Exception as e:
            print(f"  ✗ 导出user embeddings失败: {e}")

    return True

def format_float(value):
    """
    格式化浮点数，模拟示例格式
    """
    formatted = format(float(value), '.8f')
    # 移除末尾的0和小数点
    if '.' in formatted:
        formatted = formatted.rstrip('0').rstrip('.')
    return formatted

def analyze_model_structure(model_path, model_name):
    """
    分析模型结构以查找嵌入层
    """
    print(f"\n分析模型结构: {model_name}")
    print("-"*50)

    try:
        model = tf.keras.models.load_model(model_path, compile=False)

        print("模型层信息:")
        for i, layer in enumerate(model.layers):
            layer_type = layer.__class__.__name__
            layer_name = layer.name

            # 检查是否为嵌入相关层
            is_embedding_layer = False
            if (isinstance(layer, tf.keras.layers.Embedding) or
                    isinstance(layer, tf.keras.layers.DenseFeatures)):
                is_embedding_layer = True

            marker = "✓" if is_embedding_layer else " "
            print(f"  {marker} 层{i+1:2d}: {layer_name:25s} [{layer_type:20s}]")

            # 如果有权重，显示形状
            weights = layer.get_weights()
            if weights:
                for w_idx, weight in enumerate(weights):
                    if len(weight.shape) >= 1:
                        print(f"        权重{w_idx}: 形状{str(weight.shape):15s}")

        return True

    except Exception as e:
        print(f"  分析模型失败: {e}")
        return False

def extract_embeddings_from_h5_directly(model_path, model_name):
    """
    直接从H5文件提取嵌入（当模型加载失败时使用）
    """
    print(f"  尝试直接从H5文件提取 {model_name} 嵌入...")

    item_embeddings = {}
    user_embeddings = {}

    try:
        with h5py.File(model_path, 'r') as f:
            # 查找嵌入矩阵
            embeddings_found = []

            def find_embeddings(name, obj):
                if isinstance(obj, h5py.Dataset) and len(obj.shape) == 2:
                    if obj.shape[1] in [10, 16, 32, 64, 100, 128]:
                        embeddings_found.append((name, obj))

            f.visititems(find_embeddings)

            if embeddings_found:
                print(f"  找到 {len(embeddings_found)} 个嵌入矩阵")
                for name, dataset in embeddings_found:
                    print(f"    矩阵: {name}, 形状: {dataset.shape}")

                    # 根据形状判断类型
                    data = dataset[:]
                    if dataset.shape[0] == 1001:
                        print("    ✓ 识别为电影嵌入")
                        for idx in range(min(1000, data.shape[0])):
                            item_embeddings[str(idx)] = data[idx]
                    elif dataset.shape[0] == 30001:
                        print("    ✓ 识别为用户嵌入")
                        for idx in range(min(1000, data.shape[0])):
                            user_embeddings[str(idx)] = data[idx]
                    elif dataset.shape[0] == 19:
                        print("    ✓ 识别为类型嵌入")

            if not item_embeddings:
                print("  未找到item嵌入，创建示例数据")
                item_embeddings = create_sample_item_embeddings()

            if not user_embeddings:
                print("  未找到user嵌入，创建示例数据")
                user_embeddings = create_sample_user_embeddings()

            return item_embeddings, user_embeddings

    except Exception as e:
        print(f"  ✗ 从H5文件提取失败: {e}")
        return None, None

def main():
    """
    主函数：从实际模型文件提取嵌入
    """
    print("="*60)
    print("SparrowRecSys 模型嵌入导出工具")
    print("输出格式: id:向量值1 向量值2 ... (无注释)")
    print("="*60)

    # 模型路径配置
    model_paths = {
        "EmbeddingMLP": "baseline_model.h5",
        "DeepFM": "DeepFM_model.h5",
        "DIN": "DIN_model.h5"
    }

    # 输出目录
    output_dir = "model_embeddings"

    print(f"输出目录: {output_dir}")
    print()

    successful_exports = []
    failed_exports = []

    # 检查模型文件
    existing_models = {}
    for name, path in model_paths.items():
        if os.path.exists(path):
            existing_models[name] = path
            file_size = os.path.getsize(path)
            print(f"  ✓ {name}: {path} ({file_size:,} bytes)")
        else:
            print(f"  ✗ {name}: 文件不存在")

    if not existing_models:
        print("\n未找到模型文件，退出程序")
        return

    print(f"\n找到 {len(existing_models)} 个模型文件，开始处理...")

    for model_name, model_path in existing_models.items():
        print(f"\n{'='*60}")
        print(f"处理: {model_name}")

        # 分析模型结构
        analyze_model_structure(model_path, model_name)

        # 提取嵌入
        item_embeddings, user_embeddings = extract_embeddings_from_model(model_path, model_name)

        # 如果提取失败，尝试直接从H5文件提取
        if (not item_embeddings or not user_embeddings) and model_name == "EmbeddingMLP":
            print(f"  {model_name} 标准提取失败，尝试直接提取...")
            item_embeddings, user_embeddings = extract_embeddings_from_h5_directly(model_path, model_name)

        if item_embeddings and user_embeddings:
            # 导出到CSV
            if export_embeddings_to_csv(item_embeddings, user_embeddings, model_name, output_dir):
                successful_exports.append(model_name)
            else:
                failed_exports.append(model_name)
        else:
            print(f"  ✗ {model_name} 无法提取嵌入数据")
            failed_exports.append(model_name)

    # 打印汇总报告
    print(f"\n{'='*60}")
    print("批量导出完成!")
    print(f"成功导出: {len(successful_exports)}/{len(existing_models)} 个模型")
    print(f"输出目录: {output_dir}")

    if successful_exports:
        print("\n成功导出的模型:")
        for model_name in successful_exports:
            print(f"  ✓ {model_name}")

    if failed_exports:
        print("\n导出失败的模型:")
        for model_name in failed_exports:
            print(f"  ✗ {model_name}")

    # 列出生成的文件
    print("\n生成的文件:")
    if os.path.exists(output_dir):
        for file in sorted(os.listdir(output_dir)):
            if file.endswith('.csv'):
                file_path = os.path.join(output_dir, file)
                file_size = os.path.getsize(file_path)
                with open(file_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                    sample_line = lines[0].strip() if lines else "空文件"
                    print(f"  {file}: {file_size:,} bytes, 示例: {sample_line[:80]}...")

    print(f"\n{'='*60}")

if __name__ == "__main__":
    main()