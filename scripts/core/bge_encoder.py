r"""
本地 BGE-M3 句向量编码器（ONNX / CPU，零模型下载）
==================================================
权重来源：本机 HuggingFace 缓存
  C:\Users\Mev\.cache\huggingface\hub\models--BAAI--bge-m3\
    snapshots\5617a9f61b028005a4858fdac845db406aefb181\onnx\
      model.onnx + model.onnx_data + tokenizer.json
依赖：onnxruntime、tokenizers（本轮为加载本地模型而安装的轻量包）、numpy。
输出：1024 维 sentence_embedding，官方 ONNX 图已做 L2 归一化，余弦相似度 = 点积。

与论文关系：把定稿式(2) 的 μ(x, x_i) 从 TF-IDF+jieba 降级实现，
替换为专利说明书 §161/§167 所述的语义编码器（BGE-M3 / Sentence-BERT 同族）。
"""
from __future__ import annotations

import os
import time
from typing import Dict, Iterable, List

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

DEFAULT_ONNX_DIR = (
    r"C:\Users\Mev\.cache\huggingface\hub\models--BAAI--bge-m3"
    r"\snapshots\5617a9f61b028005a4858fdac845db406aefb181\onnx"
)


class BGEEncoder:
    def __init__(self, onnx_dir: str = DEFAULT_ONNX_DIR):
        self.onnx_dir = onnx_dir
        self.tokenizer = Tokenizer.from_file(os.path.join(onnx_dir, "tokenizer.json"))
        self.session = ort.InferenceSession(
            os.path.join(onnx_dir, "model.onnx"),
            providers=["CPUExecutionProvider"],
        )
        self._cache: Dict[str, np.ndarray] = {}
        names = [o.name for o in self.session.get_outputs()]
        if "sentence_embedding" not in names:
            raise RuntimeError(f"ONNX 图缺少 sentence_embedding 输出：{names}")
        self.dim = 1024

    def encode_one(self, text: str) -> np.ndarray:
        if text in self._cache:
            return self._cache[text]
        enc = self.tokenizer.encode(text)
        feed = {
            "input_ids": np.array([enc.ids], dtype=np.int64),
            "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
        }
        vec = self.session.run(["sentence_embedding"], feed)[0][0].astype(np.float32)
        n = float(np.linalg.norm(vec))
        if n > 0:
            vec = vec / n
        self._cache[text] = vec
        return vec

    def encode(self, texts: Iterable[str]) -> np.ndarray:
        texts = list(texts)
        t0 = time.time()
        arr = np.vstack([self.encode_one(t) for t in texts])
        print(f"[BGE-M3] encoded {len(texts)} texts in {time.time()-t0:.1f}s "
              f"(cache={len(self._cache)})")
        return arr

    def similarity_matrix(self, a_texts: List[str], b_texts: List[str]) -> np.ndarray:
        """返回 (len(a), len(b)) 的余弦相似度矩阵，裁剪到 [0,1]。"""
        A = self.encode(a_texts)
        B = self.encode(b_texts)
        return np.clip(A @ B.T, 0.0, 1.0).astype(np.float64)
