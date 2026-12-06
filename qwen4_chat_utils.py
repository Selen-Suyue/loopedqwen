"""Unified chat-encoding & special-token-safe decoding helpers for ``Qwen4Tokenizer``
(`Qwen/Qwen4-35B-A3B*`) and ``Qwen3.8`` / Hugging Face Jinja tokenizers.

Addresses four critical ``Qwen4Tokenizer`` (`encoding_qwen4.py`) invariants:
  1. ``AutoTokenizer.from_pretrained(..., trust_remote_code=True)`` is required
     (with fallback to ``tokenizer-compat`` when optional ``tiktoken``/``xgrammar``
     packages are absent in lightweight CPU unit-test environments).
  2. ``Qwen4ChatEncoder.SUPPORTED_REASONING_EFFORTS = ("xhigh", "high", "low", "off")``:
     passing ``"medium"`` raises ``ValueError``, and passing ``enable_thinking=False``
     together with ``reasoning_effort="high"`` raises ``ValueError: conflict thinking settings``.
  3. ``Qwen4Tokenizer.apply_chat_template`` requires ``tokenize=True`` and returns a
     ``BatchEncoding`` mapping (`{"input_ids": [...]}`), so callers must unpack
     ``input_ids`` rather than calling ``list(res)`` (which yields dict keys!).
  4. ``<think>`` and ``</think>`` live in ``all_special_ids`` on ``Qwen4Tokenizer``,
     so ``vLLM`` default ``skip_special_tokens=True`` strips ``</think>`` from
     ``output.text``. Decoding ``token_ids`` with ``skip_special_tokens=False``
     while stripping end-of-turn markers preserves ``<think>...</think>`` cleanly
     across both ``Qwen4`` and ``Qwen3.8``.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


_STOP_MARKERS: Tuple[str, ...] = (
    "<|im_end|>",
    "<|endoftext|>",
    "<|eot_id|>",
)


def is_qwen4_tokenizer(tok: Any) -> bool:
    cls_name = type(tok).__name__
    if "Qwen4" in cls_name or hasattr(tok, "tokenize_segment"):
        return True
    name_or_path = str(getattr(tok, "name_or_path", "") or "").lower()
    if "qwen4" in name_or_path:
        return True
    tmpl = str(getattr(tok, "chat_template", "") or "")
    return "Supported efforts are xhigh, high, low and off" in tmpl


def _load_tokenizers_backend_dir_fallback(dir_path: Path):
    import json
    from transformers import PreTrainedTokenizerFast

    tok_json = dir_path / "tokenizer.json"
    if not tok_json.is_file():
        raise FileNotFoundError(f"Missing tokenizer.json in {dir_path}")
    tcfg_path = dir_path / "tokenizer_config.json"
    tcfg = json.loads(tcfg_path.read_text(encoding="utf-8")) if tcfg_path.is_file() else {}

    def _tok_str(val: Any, default: Optional[str] = None) -> Optional[str]:
        if isinstance(val, dict):
            return val.get("content", default)
        return str(val) if isinstance(val, str) else default

    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_json),
        eos_token=_tok_str(tcfg.get("eos_token"), "<|im_end|>"),
        pad_token=_tok_str(tcfg.get("pad_token"), "<|endoftext|>"),
        bos_token=_tok_str(tcfg.get("bos_token"), None),
        unk_token=_tok_str(tcfg.get("unk_token"), None),
    )
    tmpl = tcfg.get("chat_template")
    if not tmpl and (dir_path / "chat_template.jinja").is_file():
        tmpl = (dir_path / "chat_template.jinja").read_text(encoding="utf-8")
    if tmpl:
        tok.chat_template = tmpl
    tok.name_or_path = str(dir_path)
    return tok


def load_tokenizer_safe(model_id_or_dir: str | Path, *, local_files_only: bool = False):
    from transformers import AutoTokenizer

    target = str(model_id_or_dir)
    try:
        return AutoTokenizer.from_pretrained(
            target, trust_remote_code=True, local_files_only=local_files_only
        )
    except (ImportError, ValueError, KeyError, OSError):
        compat = Path(target) / "tokenizer-compat"
        if compat.is_dir():
            try:
                return AutoTokenizer.from_pretrained(
                    str(compat), local_files_only=local_files_only
                )
            except (ImportError, ValueError, KeyError, OSError):
                return _load_tokenizers_backend_dir_fallback(compat)
        if Path(target).is_dir() and (Path(target) / "tokenizer.json").is_file():
            return _load_tokenizers_backend_dir_fallback(Path(target))
        return AutoTokenizer.from_pretrained(
            target, subfolder="tokenizer-compat", local_files_only=local_files_only
        )


def normalize_effort_for_tok(
    tok: Any, enable_thinking: bool, effort: Optional[str]
) -> Optional[str]:
    if not enable_thinking:
        return "off" if is_qwen4_tokenizer(tok) else None
    eff = (effort or "high").strip().lower()
    if is_qwen4_tokenizer(tok):
        if eff == "medium":
            return "high"
        if eff not in ("xhigh", "high", "low", "off"):
            return "high"
        return "high" if eff == "off" else eff
    return eff


def _unpack_token_ids(raw: Any) -> List[int]:
    if isinstance(raw, Mapping):
        raw = raw["input_ids"]
    elif hasattr(raw, "input_ids"):
        raw = raw.input_ids
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    seq = list(raw)
    if seq and isinstance(seq[0], (list, tuple)):
        seq = list(seq[0])
    return [int(x) for x in seq]


def encode_text_with_specials(tok: Any, text: str, *, allow_special: bool = False) -> List[int]:
    if hasattr(tok, "tokenize_segment"):
        return [int(x) for x in tok.tokenize_segment(text, allow_special=allow_special)]
    return [int(x) for x in tok.encode(text, add_special_tokens=allow_special)]


def render_chat_ids(
    tok: Any,
    messages: List[dict],
    *,
    add_generation_prompt: bool,
    enable_thinking: bool,
    reasoning_effort: Optional[str] = None,
    tools: Optional[List[dict]] = None,
) -> List[int]:
    eff = normalize_effort_for_tok(tok, enable_thinking, reasoning_effort)
    base_kw: Dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": bool(add_generation_prompt),
    }
    if tools:
        base_kw["tools"] = tools

    if enable_thinking:
        cand_kws = [
            {**base_kw, "enable_thinking": True, "preserve_thinking": True, "reasoning_effort": eff},
            {**base_kw, "enable_thinking": True, "reasoning_effort": eff},
            {**base_kw, "enable_thinking": True},
            base_kw,
        ]
    else:
        cand_kws = [
            {**base_kw, "enable_thinking": False, **({"reasoning_effort": "off"} if is_qwen4_tokenizer(tok) else {})},
            {**base_kw, "enable_thinking": False},
            base_kw,
        ]

    last_err: Optional[Exception] = None
    for kw in cand_kws:
        try:
            return _unpack_token_ids(tok.apply_chat_template(messages, **kw))
        except Exception as exc:
            last_err = exc
            continue
    if last_err is not None:
        raise last_err
    return _unpack_token_ids(tok.apply_chat_template(messages, **base_kw))


def make_vllm_prompt(
    tok: Any,
    user_prompt: str,
    *,
    enable_thinking: bool,
    reasoning_effort: Optional[str] = None,
    tools: Optional[List[dict]] = None,
) -> Tuple[Dict[str, List[int]], int]:
    ids = render_chat_ids(
        tok,
        [{"role": "user", "content": user_prompt}],
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        tools=tools,
    )
    return {"prompt_token_ids": ids}, len(ids)


def decode_tokens_keep_think(tok: Any, token_ids: Sequence[int], fallback_text: str = "") -> str:
    if token_ids:
        try:
            txt = tok.decode(list(token_ids), skip_special_tokens=False)
        except TypeError:
            txt = tok.decode(list(token_ids))
    else:
        txt = fallback_text or ""
    for m in _STOP_MARKERS:
        if m in txt:
            txt = txt.split(m, 1)[0]
    return txt
