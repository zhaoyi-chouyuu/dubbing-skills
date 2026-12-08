# -*- coding: utf-8 -*-
"""新版的两种对齐器：Cohere Transcribe 2.0（2B / Nano）和 MFA。

模型调用方式按 2026-12-08 在本机实测跑通的写法（transformers 5.28.0.dev0、MFA 3.4.5）。
Cohere 跑在 WSL 的 cohere-asr 环境里；MFA 在单独的 mfa 环境里，这里通过命令行调用。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from core import Piece

MODEL_DIRS = {
    "cohere": os.environ.get("COHERE_MODEL_DIR", "/mnt/e/AI_Models/cohere-transcribe-2.0"),
    "cohere-nano": os.environ.get("COHERE_NANO_MODEL_DIR", "/mnt/e/AI_Models/cohere-transcribe-2.0-nano"),
}
MFA_BIN = Path(os.environ.get("MFA_BIN", os.path.expanduser("~/miniconda/envs/mfa/bin")))
MFA_MODELS = {"ja": ("japanese_mfa", "japanese_mfa"), "en": ("english_mfa", "english_mfa"),
              "zh": ("mandarin_mfa", "mandarin_china_mfa"), "ko": ("korean_mfa", "korean_mfa")}


class EngineError(RuntimeError):
    pass


def mfa_root() -> Path:
    return Path(os.environ.get("MFA_ROOT_DIR", os.path.expanduser("~/Documents/MFA")))


def is_oom(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower()


class CohereEngine:
    """已知文本的强制对齐：encoder → get_alignment_logits → align_word_timestamps，10ms 精度。

    音频长度不限（超过 35 秒由 processor 自动在安静处切块，再按 audio_chunk_index 拼回）。
    日语/中文按 token 给时间，其他语言按词。没有置信度分数。
    """
    can_transcribe = True

    def __init__(self, name: str, device: str = "cuda"):
        model_dir = MODEL_DIRS[name]
        if not Path(model_dir, "config.json").exists():
            raise EngineError(f"找不到模型 {model_dir}（先按 references/new-workflow.md 下载）")
        try:
            import torch
            import transformers
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        except ImportError as e:
            raise EngineError(f"当前 Python 缺少依赖：{e}；请用 cohere-asr 环境运行") from e
        if device == "cuda" and not torch.cuda.is_available():
            raise EngineError("CUDA 不可用：检查显卡驱动，或改用 --engine mfa / --device cpu（cpu 只建议 Nano）")
        self.torch = torch
        self.name, self.model_dir, self.device = name, model_dir, device
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_dir)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(model_dir, dtype=dtype).to(device).eval()
        self.versions = {"transformers": transformers.__version__, "torch": torch.__version__}
        self.last_error = None
        self.last_unaligned: list = []

    def describe(self) -> str:
        label = "Cohere Transcribe 2.0 Nano" if self.name == "cohere-nano" else "Cohere Transcribe 2.0 (2B)"
        return f"{label} | {self.model_dir} | {self.device} | transformers {self.versions['transformers']}"

    def _inputs(self, audio: np.ndarray, lang: str, **kw):
        return self.processor.apply_transcription_request(audio, language=lang, **kw).to(
            self.model.device, dtype=self.model.dtype)

    def align(self, audio: np.ndarray, sr: int, text: str, lang: str) -> list[Piece]:
        assert sr == 16000
        inputs = self._inputs(audio, lang)
        with self.torch.inference_mode():
            enc = self.model.model.encoder(inputs["input_features"], attention_mask=inputs["attention_mask"],
                                           output_hidden_states=True)
            logits = self.model.get_alignment_logits(enc, inputs["input_features"], inputs["attention_mask"])
        res = self.processor.align_word_timestamps(text, logits, inputs["attention_mask"], language=lang,
                                                   audio_chunk_index=inputs.get("audio_chunk_index"))
        res = res[0] if isinstance(res, list) else res
        self.last_error = res.get("alignment_error")
        self.last_unaligned = list(res.get("unaligned_words") or [])
        return [Piece(str(c["text"]), float(c["timestamp"][0]), float(c["timestamp"][1])) for c in res["chunks"]]

    def transcribe(self, audio: np.ndarray, sr: int, lang: str) -> list[Piece]:
        """逐字听写（verbatim）加 10ms 时间戳，只用于 QC。"""
        inputs = self._inputs(audio, lang, transcript_mode="verbatim")
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, return_alignment_logits=True, max_new_tokens=440)
        texts = self.processor.decode(out.sequences, skip_special_tokens=True)
        res = self.processor.align_word_timestamps(texts, out.alignment_logits, inputs["attention_mask"],
                                                   language=lang, audio_chunk_index=inputs.get("audio_chunk_index"))
        res = res[0] if isinstance(res, list) else res
        return [Piece(str(c["text"]), float(c["timestamp"][0]), float(c["timestamp"][1])) for c in res["chunks"]]

    def free(self):
        if self.device == "cuda":
            self.torch.cuda.empty_cache()


class MfaEngine:
    """Montreal Forced Aligner：传统声学模型 + 发音词典，CPU 运行，不占显卡。

    词典里没有的词输出为 <unk>，这里当通配单位，按位置分给对不上的字。
    人名等缺词可以用 --mfa-extra-dict 补（每行：词<TAB>音素，音素用空格隔开）。
    """
    can_transcribe = False

    def __init__(self, lang: str, extra_dict: str | None = None):
        if lang not in MFA_MODELS:
            raise EngineError(f"MFA 没有配置 {lang} 的模型")
        mfa = MFA_BIN / "mfa"
        if not mfa.exists():
            raise EngineError(f"找不到 {mfa}（mfa 环境未安装？）")
        self.mfa = mfa
        self.lang = lang
        self.acoustic, self.dictionary = MFA_MODELS[lang]
        root = mfa_root()
        if root.is_dir():
            missing = [f"mfa model download {kind} {name}" for kind, name, pattern in
                       (("acoustic", self.acoustic, f"{self.acoustic}.zip"), ("dictionary", self.dictionary, f"{self.dictionary}.dict"))
                       if not list((root / "pretrained_models" / kind).glob(pattern))]
            if missing:
                raise EngineError(f"MFA 缺 {lang} 模型，先在 mfa 环境里运行：" + "；".join(missing))
        self.extra_dict = extra_dict
        self.merged_dict = None
        if extra_dict:
            self.merged_dict = self._merge_dict(extra_dict)
        self.version = subprocess.run([str(mfa), "version"], capture_output=True, text=True,
                                      env=self._env()).stdout.strip()

    def _env(self):
        return {**os.environ, "PATH": f"{MFA_BIN}{os.pathsep}{os.environ.get('PATH', '')}"}

    def _merge_dict(self, extra: str) -> str:
        root = mfa_root()
        found = list((root / "pretrained_models" / "dictionary").glob(f"{self.dictionary}.dict"))
        if not found:
            raise EngineError(f"找不到 {self.dictionary}.dict（在 {root}），无法合并补充词典")
        merged = Path(tempfile.mkdtemp(prefix="mfa_dict_")) / f"{self.dictionary}_plus.dict"
        base = found[0].read_text(encoding="utf-8")
        merged.write_text(base.rstrip("\n") + "\n" + Path(extra).read_text(encoding="utf-8-sig").strip() + "\n",
                          encoding="utf-8")
        return str(merged)

    def describe(self) -> str:
        d = self.merged_dict or self.dictionary
        return f"MFA {self.version} | acoustic {self.acoustic} | dictionary {d}"

    def align(self, audio: np.ndarray, sr: int, text: str, lang: str) -> list[Piece]:
        import soundfile as sf
        tmp = Path(tempfile.mkdtemp(prefix="mfa_run_"))
        try:
            corpus, out = tmp / "corpus", tmp / "out"
            corpus.mkdir()
            sf.write(corpus / "a.wav", audio, sr, subtype="PCM_16")
            (corpus / "a.txt").write_text(text, encoding="utf-8")
            cmd = [str(self.mfa), "align", str(corpus), self.merged_dict or self.dictionary, self.acoustic, str(out),
                   "--output_format", "json", "--clean", "--single_speaker", "--beam", "100", "--retry_beam", "400"]
            run = subprocess.run(cmd, env=self._env(), capture_output=True, text=True)
            found = list(out.rglob("a.json"))
            if not found:
                raise RuntimeError("MFA 对齐失败：\n" + (run.stderr or run.stdout)[-2000:])
            data = json.loads(found[0].read_text(encoding="utf-8"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        pieces = []
        for s, e, w in data["tiers"]["words"]["entries"]:
            if w in ("<eps>", ""):
                continue
            pieces.append(Piece(w, float(s), float(e), wildcard=(w == "<unk>")))
        return pieces

    def free(self):
        pass


_CACHE: dict[str, object] = {}


def make(name: str, args) -> object:
    """按名字创建（并缓存）对齐器，交叉检查和听写 QC 能复用同一个已加载的模型。"""
    if name in _CACHE:
        return _CACHE[name]
    if name in ("cohere", "cohere-nano"):
        eng = CohereEngine(name, getattr(args, "device", "cuda"))
    elif name == "mfa":
        eng = MfaEngine(getattr(args, "lang", "ja"), getattr(args, "mfa_extra_dict", None))
    else:
        raise EngineError(f"未知对齐器：{name}")
    _CACHE[name] = eng
    return eng
