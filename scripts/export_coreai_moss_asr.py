#!/usr/bin/env python3
"""Export OpenMOSS-Team/MOSS-Transcribe-Diarize (0.9B) to an iOS 27 / macOS 27 ANE-native Core AI v3 bundle.

Produces a self-contained Core AI model bundle directory containing:
  - audio_encoder.aimodel    (30s Whisper-Medium + 4x time-merge + VQAdaptor in BC1S, 6-bit KMeans + per-head key SDPA)
  - decoder.aimodel          (mixed 6/4-bit KMeans Qwen3-0.6B Split-Prefill + fused single-row lm_head + 2-stage ANE FP16 argmax + Top-K 3)
  - embed_tokens.safetensors (per-row symmetric int8 + fp16 scale embedding table, bounded-RAM pread on CPU)
  - tokenizer/{tokenizer.json,tokenizer_config.json}
  - metadata.json
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

# Ensure venv tools (e.g. ninja for coreai_opt KMeans C++ JIT extension) are on PATH
_venv_bin = str(Path(sys.executable).resolve().parent)
if _venv_bin not in os.environ.get("PATH", "").split(os.pathsep):
    os.environ["PATH"] = _venv_bin + os.pathsep + os.environ.get("PATH", "")

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer, Qwen3Config

MOSS_SOURCE_INFO = {
    "moss-transcribe-diarize-0.9b": (
        "OpenMOSS-Team/MOSS-Transcribe-Diarize",
        "e6d68cdfcddbdad1a7e8454f0cb859cad76e2502",
    ),
}


def dir_size_mb(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / (1024 * 1024)
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024 * 1024)


def _linear_to_conv1x1(weight: torch.Tensor, bias: torch.Tensor | None = None) -> nn.Conv2d:
    out_c, in_c = weight.shape
    conv = nn.Conv2d(in_c, out_c, kernel_size=1, bias=bias is not None)
    conv.weight.data.copy_(weight.unsqueeze(-1).unsqueeze(-1))
    if bias is not None:
        conv.bias.data.copy_(bias)
    return conv


def _conv1d_to_conv2d(weight: torch.Tensor, bias: torch.Tensor | None, stride: int, padding: int) -> nn.Conv2d:
    out_c, in_c, k = weight.shape
    conv = nn.Conv2d(
        in_c,
        out_c,
        kernel_size=(1, k),
        stride=(1, stride),
        padding=(0, padding),
        bias=bias is not None,
    )
    conv.weight.data.copy_(weight.unsqueeze(2))
    if bias is not None:
        conv.bias.data.copy_(bias)
    return conv


def iter_hf_safetensors(hf_dir: Path):
    """Yield (key, tensor_getter) across either a single model.safetensors or sharded safetensors."""
    single = hf_dir / "model.safetensors"
    if single.is_file():
        with safe_open(single, framework="pt", device="cpu") as f:
            for k in f.keys():
                yield k, f
        return
    index = hf_dir / "model.safetensors.index.json"
    if not index.is_file():
        raise FileNotFoundError(f"Missing safetensors weights under {hf_dir}")
    weight_map: dict[str, str] = json.loads(index.read_text())["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for k, shard in weight_map.items():
        by_shard.setdefault(shard, []).append(k)
    for shard, keys in sorted(by_shard.items()):
        with safe_open(hf_dir / shard, framework="pt", device="cpu") as f:
            for k in keys:
                yield k, f


class SafeMaxAbsLayerNorm(nn.Module):
    """ANE-safe MaxAbs LayerNorm over BC1S channel dim using additive floors and 1/16 max scaling.

    Avoids both the iOS h19p ANECCompileOffline CompilationFailure triggered by `torch.clamp` in
    stock `MaxAbsLayerNorm` and ANE FP16 FTZ subnormal flush of `rcp(m)` when `|x| > 16384`.
    """

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, dim, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self._eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.tensor(0.0625, dtype=x.dtype, device=x.device)
        floor = torch.tensor(1e-4, dtype=x.dtype, device=x.device)
        m = x.abs().amax(dim=1, keepdim=True) * scale + floor
        xn = x / m
        eps_sqrt = torch.tensor(self._eps**0.5, dtype=x.dtype, device=x.device)
        eps_term = (eps_sqrt / m) * (eps_sqrt / m)
        centered = xn - xn.mean(dim=1, keepdim=True)
        var = (centered * centered).mean(dim=1, keepdim=True)
        tiny = torch.tensor(float(torch.finfo(torch.float16).tiny), dtype=x.dtype, device=x.device)
        return centered * torch.rsqrt(var + eps_term + tiny) * self.weight + self.bias


class SafeFTZMaxAbsRMSNorm(nn.Module):
    """FP16-overflow-safe AND ANE-FTZ-safe RMSNorm (exact for all finite FP16 inputs up to 65,504).

    Stock `MaxAbsRMSNorm(floor='add')` divides by `m = amax(|x|) + 1e-4`. On MOSS-Transcribe-Diarize
    0.9B, `<|im_start|>` reaches `|x| ≈ 34,480` at Layer 2 (`> 16,384`), pushing `1/m = 2.9e-5`
    below FP16 min-normal (`2^-14 = 6.1035e-5`). Apple ANE flushes FP16 subnormals to zero (FTZ),
    turning `rcp(m)` into `0.0` and zeroing out the entire `<|im_start|>` attention sink.

    Scaling `amax(|x|)` by `0.0625` (`1/16`) keeps `m = amax(|x|) * 0.0625 + 1e-4` strictly inside
    `[1e-4, 4094]` so `1/m ∈ [2.44e-4, 10000]` is always >= 4x above FP16 min-normal, while
    `|x/m| <= 16` keeps `(x/m)^2 <= 256` (zero squaring overflow) and preserves 16x more channel
    dynamic range than dividing by `amax(|x|)` directly.
    """

    def __init__(self, dim: int, eps: float = 1e-6, axis: int = -1) -> None:
        super().__init__()
        self.axis = axis
        self.weight = nn.Parameter(torch.ones((dim,) + (1,) * (-axis - 1)))
        with torch.device("cpu"):
            self.register_buffer("_eps_sqrt", torch.tensor(eps**0.5), persistent=False)
            self.register_buffer("_scale", torch.tensor(0.0625), persistent=False)
            self.register_buffer("_floor", torch.tensor(1e-4), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self._scale.to(dtype=x.dtype)
        floor = self._floor.to(dtype=x.dtype)
        eps_sqrt = self._eps_sqrt.to(dtype=x.dtype)
        m = x.abs().amax(self.axis, keepdim=True) * scale + floor
        xn = x / m
        eps_s = eps_sqrt / m
        eps_term = eps_s * eps_s
        mean_square = (xn * xn).mean(self.axis, keepdim=True)
        return xn * torch.rsqrt(mean_square + eps_term) * self.weight


def ln_to_safe_maxabs(weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-5) -> SafeMaxAbsLayerNorm:
    dim = weight.shape[0]
    ln = SafeMaxAbsLayerNorm(dim, eps=eps)
    ln.weight.data.copy_(weight.reshape(1, dim, 1, 1))
    ln.bias.data.copy_(bias.reshape(1, dim, 1, 1))
    return ln


def build_moss_audio_encoder(
    hf_dir: Path,
    query_chunk_size: int = 250,
) -> tuple[nn.Module, dict]:
    from coreai_models.primitives.ios.bidirectional_sdpa import BidirectionalSDPA

    class BC1SWhisperEncoderLayer(nn.Module):
        def __init__(self, d_model: int, num_heads: int, ffn_dim: int, chunk_size: int):
            super().__init__()
            head_dim = d_model // num_heads
            self.self_attn_layer_norm = SafeMaxAbsLayerNorm(d_model, eps=1e-5)
            self.q_proj = nn.Conv2d(d_model, d_model, 1, bias=True)
            self.k_proj = nn.Conv2d(d_model, d_model, 1, bias=False)
            self.v_proj = nn.Conv2d(d_model, d_model, 1, bias=True)
            self.out_proj = nn.Conv2d(d_model, d_model, 1, bias=True)
            self.sdpa = BidirectionalSDPA(
                num_heads=num_heads,
                head_dim=head_dim,
                query_chunk_size=chunk_size,
            )
            self.final_layer_norm = SafeMaxAbsLayerNorm(d_model, eps=1e-5)
            self.fc1 = nn.Conv2d(d_model, ffn_dim, 1, bias=True)
            self.fc2 = nn.Conv2d(ffn_dim, d_model, 1, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.self_attn_layer_norm(x)
            attn = self.sdpa(self.q_proj(h), self.k_proj(h), self.v_proj(h), attention_mask=None)
            x = x + self.out_proj(attn)
            h = self.final_layer_norm(x)
            return x + self.fc2(F.gelu(self.fc1(h)))

    class MossAudioEncoderBC1S(nn.Module):
        """Whisper-Medium encoder + 4x time merge + VQAdaptor in ANE-native BC1S layout.

        Input:  mel_features (1, 80, 1, 3000) float16  (30s Whisper log-mel spectrogram)
        Output: audio_embeds (1, 375, 1, 1024) float16 (matches decoder transformer_input layout)
        """

        def __init__(self, raw_cfg: dict, chunk_size: int):
            super().__init__()
            acfg = raw_cfg["audio_config"]
            tcfg = raw_cfg["text_config"]
            self.d_model = int(acfg["d_model"])
            self.merge_size = int(raw_cfg["audio_merge_size"])
            self.max_source_positions = int(acfg["max_source_positions"])
            assert self.max_source_positions % self.merge_size == 0
            self.merged_tokens = self.max_source_positions // self.merge_size
            num_heads = int(acfg["encoder_attention_heads"])
            ffn_dim = int(acfg["encoder_ffn_dim"])
            n_mels = int(acfg["num_mel_bins"])
            adaptor_in = int(raw_cfg["adaptor_input_dim"])
            lm_hidden = int(tcfg["hidden_size"])
            norm_eps = float(tcfg.get("rms_norm_eps", 1e-6))

            self.conv1 = nn.Conv2d(n_mels, self.d_model, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1), bias=True)
            self.conv2 = nn.Conv2d(
                self.d_model, self.d_model, kernel_size=(1, 3), stride=(1, 2), padding=(0, 1), bias=True
            )
            self.register_buffer("pos_emb", torch.zeros(1, self.d_model, 1, self.max_source_positions), persistent=True)
            self.layers = nn.ModuleList(
                [BC1SWhisperEncoderLayer(self.d_model, num_heads, ffn_dim, chunk_size) for _ in range(int(acfg["encoder_layers"]))]
            )
            self.layer_norm = SafeMaxAbsLayerNorm(self.d_model, eps=1e-5)

            self.vq_fc1 = nn.Conv2d(adaptor_in, lm_hidden, 1, bias=True)
            self.vq_fc2 = nn.Conv2d(lm_hidden, lm_hidden, 1, bias=True)
            self.vq_norm = SafeMaxAbsLayerNorm(lm_hidden, eps=norm_eps)

        def forward(self, mel_features: torch.Tensor) -> torch.Tensor:
            x = F.gelu(self.conv1(mel_features))
            x = F.gelu(self.conv2(x))
            x = x + self.pos_emb.to(dtype=x.dtype)
            for layer in self.layers:
                x = layer(x)
            x = self.layer_norm(x)
            # Match PyTorch time_merge: (B, T, D) -> (B, T//M, M*D) with frame-major channel ordering.
            x = x.reshape(1, self.d_model, self.merged_tokens, self.merge_size)
            x = x.permute(0, 3, 1, 2).reshape(1, self.merge_size * self.d_model, 1, self.merged_tokens)
            x = self.vq_fc1(x)
            x = F.silu(x)
            x = self.vq_fc2(x)
            x = self.vq_norm(x)
            # Permute BC1S (1, H, 1, T) -> (1, T, 1, H) to match Qwen3 decoder transformer_input.
            return x.permute(0, 3, 2, 1)

    raw_cfg = json.loads((hf_dir / "config.json").read_text())
    model = MossAudioEncoderBC1S(raw_cfg, query_chunk_size)

    audio_tensors: dict[str, torch.Tensor] = {}
    for k, f in iter_hf_safetensors(hf_dir):
        if k.startswith("model.whisper_encoder.") or k.startswith("model.vq_adaptor."):
            audio_tensors[k] = f.get_tensor(k).float()

    def get(name: str) -> torch.Tensor:
        return audio_tensors[name]

    model.conv1 = _conv1d_to_conv2d(
        get("model.whisper_encoder.conv1.weight"),
        get("model.whisper_encoder.conv1.bias"),
        stride=1,
        padding=1,
    )
    model.conv2 = _conv1d_to_conv2d(
        get("model.whisper_encoder.conv2.weight"),
        get("model.whisper_encoder.conv2.bias"),
        stride=2,
        padding=1,
    )
    pos_w = get("model.whisper_encoder.embed_positions.weight")  # (1500, 1024)
    model.pos_emb.copy_(pos_w.transpose(0, 1).contiguous().reshape(1, model.d_model, 1, model.max_source_positions))

    for i, layer in enumerate(model.layers):
        lp = f"model.whisper_encoder.layers.{i}."
        layer.self_attn_layer_norm = ln_to_safe_maxabs(
            get(lp + "self_attn_layer_norm.weight"),
            get(lp + "self_attn_layer_norm.bias"),
            eps=1e-5,
        )
        layer.q_proj = _linear_to_conv1x1(get(lp + "self_attn.q_proj.weight"), get(lp + "self_attn.q_proj.bias"))
        layer.k_proj = _linear_to_conv1x1(get(lp + "self_attn.k_proj.weight"), None)
        layer.v_proj = _linear_to_conv1x1(get(lp + "self_attn.v_proj.weight"), get(lp + "self_attn.v_proj.bias"))
        layer.out_proj = _linear_to_conv1x1(
            get(lp + "self_attn.out_proj.weight"), get(lp + "self_attn.out_proj.bias")
        )
        layer.final_layer_norm = ln_to_safe_maxabs(
            get(lp + "final_layer_norm.weight"),
            get(lp + "final_layer_norm.bias"),
            eps=1e-5,
        )
        layer.fc1 = _linear_to_conv1x1(get(lp + "fc1.weight"), get(lp + "fc1.bias"))
        layer.fc2 = _linear_to_conv1x1(get(lp + "fc2.weight"), get(lp + "fc2.bias"))

    model.layer_norm = ln_to_safe_maxabs(
        get("model.whisper_encoder.layer_norm.weight"),
        get("model.whisper_encoder.layer_norm.bias"),
        eps=1e-5,
    )
    model.vq_fc1 = _linear_to_conv1x1(get("model.vq_adaptor.layers.0.weight"), get("model.vq_adaptor.layers.0.bias"))
    model.vq_fc2 = _linear_to_conv1x1(get("model.vq_adaptor.layers.2.weight"), get("model.vq_adaptor.layers.2.bias"))
    norm_eps = float(raw_cfg["text_config"].get("rms_norm_eps", 1e-6))
    model.vq_norm = ln_to_safe_maxabs(
        get("model.vq_adaptor.layers.3.weight"),
        get("model.vq_adaptor.layers.3.bias"),
        eps=norm_eps,
    )
    del audio_tensors
    return model, raw_cfg


def export_audio_encoder(
    hf_dir: Path,
    out_dir: Path,
    encoder_bits: int,
    query_chunk_size: int,
    workers: int,
    encoder_ffn_bits: int = 0,
    encoder_attention: str = "original",
    encoder_head_group: int = 1,
) -> dict:
    from coreai_opt.base_model_compressor import ExportBackend
    from coreai_opt.palettization.config.palettization_config import KMeansPalettizerConfig
    from coreai_opt.palettization.kmeans import KMeansPalettizer
    from coreai_torch import TorchConverter, get_decomp_table

    t0 = time.perf_counter()
    model, raw_cfg = build_moss_audio_encoder(hf_dir, query_chunk_size=query_chunk_size)
    if encoder_attention != "original":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from echo_encoder_attention import configure_encoder
        configure_encoder(model, encoder_attention, encoder_head_group, query_chunk_size)
    model.to(dtype=torch.float16).eval()

    n_mels = int(raw_cfg["audio_config"]["num_mel_bins"])
    frames = int(raw_cfg["audio_config"]["max_source_positions"]) * 2
    num_enc_layers = int(raw_cfg["audio_config"]["encoder_layers"])
    ref_mel = torch.zeros(1, n_mels, 1, frames, dtype=torch.float16)

    if encoder_bits in (6, 8):
        effective_enc_ffn_bits = (
            encoder_ffn_bits
            if (encoder_ffn_bits in (4, 6, 8) and encoder_ffn_bits != encoder_bits)
            else 0
        )
        pal_dict: dict = {
            "kmeans_palettization_config": {
                "global_config": {
                    "op_state_spec": {
                        "weight": {
                            "n_bits": encoder_bits,
                            "granularity": {
                                "type": "per_grouped_channel",
                                "axis": 0,
                                "group_size": 16,
                            },
                        }
                    }
                }
            }
        }
        if effective_enc_ffn_bits:
            # Preserve conv1/conv2, edge encoder layers (0, 1, N-2, N-1), ALL attention projections,
            # and VQAdaptor at `encoder_bits`; compress middle-layer FFNs (layers 2..N-3, ~54% of encoder)
            # to `effective_enc_ffn_bits` with finer g=8 grouped-channel palettization.
            mid_layers = "|".join(str(i) for i in range(2, max(2, num_enc_layers - 2)))
            pal_dict["kmeans_palettization_config"]["module_name_configs"] = {
                rf"layers\.({mid_layers})\.(fc1|fc2)": {
                    "op_state_spec": {
                        "weight": {
                            "n_bits": effective_enc_ffn_bits,
                            "granularity": {
                                "type": "per_grouped_channel",
                                "axis": 0,
                                "group_size": 8,
                            },
                        }
                    }
                }
            }
        ffn_tag = f"+ffn{effective_enc_ffn_bits}b(g=8)" if effective_enc_ffn_bits else ""
        attn_tag = f", attn={encoder_attention}(g={encoder_head_group})" if encoder_attention != "original" else ""
        print(
            f"Palettizing MOSS audio_encoder ({encoder_bits}-bit{ffn_tag} KMeans, chunk={query_chunk_size}{attn_tag})...",
            flush=True,
        )
        pal_cfg = KMeansPalettizerConfig.from_dict(pal_dict)
        pal = KMeansPalettizer(model, pal_cfg)
        prepared = pal.prepare(example_inputs=(ref_mel,), num_workers=workers)
        model = pal.finalize(prepared, backend=ExportBackend.CoreAI).eval()

    decomp = get_decomp_table()
    with torch.no_grad():
        ep = torch.export.export(model, (ref_mel,)).run_decompositions(decomp)
        conv = TorchConverter(mode=TorchConverter.Mode.RELEASE)
        conv.add_exported_program(
            ep,
            input_names=["mel_features"],
            output_names=["audio_embeds"],
            entrypoint_name="main",
        )
        prog = conv.to_coreai()
        dest = out_dir / "audio_encoder.aimodel"
        if dest.exists():
            shutil.rmtree(dest)
        prog.save_asset(dest)
    print(f"Saved audio_encoder.aimodel ({dir_size_mb(dest):.1f} MiB) in {time.perf_counter() - t0:.1f}s", flush=True)
    return raw_cfg


def export_decoder_and_embeddings(
    hf_dir: Path,
    coreai_models_dir: Path,
    out_dir: Path,
    max_ctx: int,
    backbone_bits: int,
    lm_head_bits: int,
    workers: int,
    export_topk: int = 3,
    ffn_bits: int = 0,
    split_prefill: bool = True,
    prefill_max_q: int = 128,
) -> dict:
    from coreai.authoring import AIProgram
    from coreai.authoring.types import AllocationType, HardwareConstraints
    from coreai_models._constants import (
        CAUSAL_MASK_INPUT_NAME,
        IN_STEP_INPUT_NAME,
        KEY_CACHE_INPUT_NAME,
        KEY_CACHE_OUTPUT_NAME,
        POSITION_IDS_INPUT_NAME,
        TRANSFORMER_INPUT_NAME,
        VALUE_CACHE_INPUT_NAME,
        VALUE_CACHE_OUTPUT_NAME,
    )
    from coreai_models.export.mlir_ops import register_custom_torch_lowering, remove_functionalization
    from coreai_models.models.ios.qwen3 import Qwen3Model
    from coreai_models.primitives.ios.cache import KVCacheHandler
    from coreai_models.primitives.ios.rms_norm import MaxAbsRMSNorm
    from coreai_models.primitives.ios.rope import RoPECache
    from coreai_opt.base_model_compressor import ExportBackend
    from coreai_opt.palettization.config.palettization_config import KMeansPalettizerConfig
    from coreai_opt.palettization.kmeans import KMeansPalettizer
    from coreai_torch import TorchConverter

    class MossQwen3BackboneForiOS(nn.Module):
        def __init__(self, config: Qwen3Config) -> None:
            super().__init__()
            self.model = Qwen3Model(config)
            kv_dim = config.num_key_value_heads * config.head_dim
            self.kv_cache = KVCacheHandler(config.num_hidden_layers, kv_dim)
            self.rope = RoPECache(config.head_dim, config.max_position_embeddings, float(config.rope_theta))

        def forward(
            self,
            transformer_input: torch.Tensor,
            position_ids: torch.Tensor,
            in_step: torch.Tensor,
            causal_mask: torch.Tensor,
            key_cache: torch.Tensor,
            value_cache: torch.Tensor,
        ) -> torch.Tensor:
            self.kv_cache.register_kv_cache(key_cache, value_cache)
            rope_cos, rope_sin = self.rope.gather_cos_sin(position_ids)
            return self.model(transformer_input, rope_cos, rope_sin, in_step, causal_mask, self.kv_cache)

    class SingleRowLMHead(nn.Module):
        def __init__(self, hidden_size: int, vocab_size: int) -> None:
            super().__init__()
            self.lm_head = nn.Conv2d(hidden_size, vocab_size, kernel_size=1, bias=False)

        def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
            return self.lm_head(hidden_state)

    class PrefillMossQwen3DecoderForiOS(nn.Module):
        """100% ANE-placed backbone-only prefill graph (in-graph FP16 causal_mask + 28-layer KV cache write).

        Shares the exact quantized `backbone` weights with `FusedMossQwen3DecoderForiOS` while completely
        skipping the 151,936-vocab `lm_head` Conv2d (~117 MB weight read) and argmax/Top-K during non-final
        prefill chunks (`q = 8, 16, 64, 128`). Returns a 2-byte anchor scalar to avoid hidden-state readback.
        """

        def __init__(self, backbone: nn.Module, max_ctx: int) -> None:
            super().__init__()
            assert max_ctx <= 2048, "FP16 exact integer causal mask requires max_ctx <= 2048"
            self.backbone = backbone
            self.register_buffer(
                "k_f16",
                torch.arange(max_ctx, dtype=torch.float16).view(1, max_ctx, 1, 1),
                persistent=False,
            )

        def forward(
            self,
            transformer_input: torch.Tensor,
            position_ids: torch.Tensor,
            in_step: torch.Tensor,
            target_pos_f16: torch.Tensor,
            key_cache: torch.Tensor,
            value_cache: torch.Tensor,
        ) -> torch.Tensor:
            pos_f16 = position_ids.to(torch.float16)
            q_pos = pos_f16.unsqueeze(1).unsqueeze(2)
            allowed = (self.k_f16 <= q_pos) & (q_pos <= target_pos_f16)
            causal_mask = torch.where(
                allowed,
                torch.zeros((), dtype=torch.float16),
                torch.full((), -40000.0, dtype=torch.float16),
            )
            hidden = self.backbone(
                transformer_input,
                position_ids,
                in_step,
                causal_mask,
                key_cache,
                value_cache,
            )
            return hidden[:, :1, :, :1]

    class FusedMossQwen3DecoderForiOS(nn.Module):
        """100% ANE-placed fused decode/prefill graph (`mps.fullyPlacedOnANE` + `mps.noGPUActivity`).

        Eliminates external 32 KB `causal_mask` writes, per-token `lm_head` second ANE dispatch,
        304 KB logits readback, and 151,936-element CPU argmax by computing:
          1. In-graph FP16 causal mask from `position_ids` and `target_pos_f16` (exact integers <= 2048).
          2. 28-layer palettized Qwen3 backbone with stateful `interleave=8` KV cache.
          3. Pure-FP16 active-slot row selection (`pos_f16 == target_pos_f16`).
          4. Palettized single-row `lm_head` Conv2d.
          5. Pure-FP16 two-stage `amax + where + amin` exact first-occurrence argmax over `num_blocks x 128`
             returning `[best_block, best_inner]` as a 4-byte `Float16[1, 2, 1, 1]` tensor.
        """
        ARGMAX_BLOCK_SIZE = 128

        def __init__(
            self,
            backbone: nn.Module,
            lm_head_mod: nn.Module,
            max_ctx: int,
            vocab_size: int,
            export_topk: int = 0,
        ) -> None:
            super().__init__()
            assert max_ctx <= 2048, "FP16 exact integer causal mask requires max_ctx <= 2048"
            assert vocab_size % self.ARGMAX_BLOCK_SIZE == 0, f"vocab_size {vocab_size} must be divisible by {self.ARGMAX_BLOCK_SIZE}"
            num_blocks = vocab_size // self.ARGMAX_BLOCK_SIZE
            assert num_blocks <= 2048, f"num_blocks {num_blocks} exceeds FP16 exact integer limit 2048"
            self.backbone = backbone
            self.lm_head_mod = lm_head_mod
            self.num_blocks = num_blocks
            self.export_topk = max(0, int(export_topk))
            self.register_buffer(
                "k_f16",
                torch.arange(max_ctx, dtype=torch.float16).view(1, max_ctx, 1, 1),
                persistent=False,
            )
            self.register_buffer(
                "block_idx_f16",
                torch.arange(num_blocks, dtype=torch.float16).view(1, num_blocks, 1, 1),
                persistent=False,
            )
            self.register_buffer(
                "inner_idx_f16",
                torch.arange(self.ARGMAX_BLOCK_SIZE, dtype=torch.float16).view(1, 1, 1, self.ARGMAX_BLOCK_SIZE),
                persistent=False,
            )

        def forward(
            self,
            transformer_input: torch.Tensor,
            position_ids: torch.Tensor,
            in_step: torch.Tensor,
            target_pos_f16: torch.Tensor,
            key_cache: torch.Tensor,
            value_cache: torch.Tensor,
        ) -> torch.Tensor:
            pos_f16 = position_ids.to(torch.float16)
            q_pos = pos_f16.unsqueeze(1).unsqueeze(2)
            allowed = (self.k_f16 <= q_pos) & (q_pos <= target_pos_f16)
            causal_mask = torch.where(
                allowed,
                torch.zeros((), dtype=torch.float16),
                torch.full((), -40000.0, dtype=torch.float16),
            )
            hidden = self.backbone(
                transformer_input,
                position_ids,
                in_step,
                causal_mask,
                key_cache,
                value_cache,
            )
            slot_mask = (pos_f16 == target_pos_f16.view(1, 1)).to(torch.float16).unsqueeze(2).unsqueeze(3)
            selected = (hidden * slot_mask).sum(dim=1, keepdim=True).permute(0, 3, 1, 2)
            logits = self.lm_head_mod(selected)

            grid = logits.view(1, self.num_blocks, 1, self.ARGMAX_BLOCK_SIZE)
            block_max = grid.amax(dim=3, keepdim=True)
            global_max = block_max.amax(dim=1, keepdim=True)
            sentinel = torch.full((), 2048.0, dtype=torch.float16)
            best_block = torch.where(block_max == global_max, self.block_idx_f16, sentinel).amin(dim=1, keepdim=True)
            block_one_hot = (self.block_idx_f16 == best_block).to(torch.float16)
            best_row = (grid * block_one_hot).sum(dim=1, keepdim=True)
            best_inner = torch.where(best_row == global_max, self.inner_idx_f16, sentinel).amin(dim=3, keepdim=True)
            pair = torch.cat([best_block, best_inner], dim=1)
            if self.export_topk <= 1:
                return pair

            # Pure-FP16 ANE top-k extraction (k triples of [block, inner, prob]) using masked amax passes
            # plus FP16-overflow-safe shifted exp sum (scaled by 2^-4 = 0.0625 so denom <= 9,496 even on
            # completely flat logits, strictly below FP16 max 65,504; ~18 bytes total readback for k=3).
            shifted = (grid - global_max).clamp(min=-12.0, max=0.0)
            scale_inv16 = torch.tensor(0.0625, dtype=torch.float16)
            denom = (torch.exp(shifted) * scale_inv16).sum(dim=3, keepdim=True).sum(dim=1, keepdim=True)
            neg_inf = torch.full((), -40000.0, dtype=torch.float16)
            masked_grid = grid
            topk_parts = []
            cur_block = best_block
            cur_inner = best_inner
            cur_val = global_max
            for rank in range(self.export_topk):
                if rank > 0:
                    b_max = masked_grid.amax(dim=3, keepdim=True)
                    cur_val = b_max.amax(dim=1, keepdim=True)
                    cur_block = torch.where(b_max == cur_val, self.block_idx_f16, sentinel).amin(dim=1, keepdim=True)
                    b_oh = (self.block_idx_f16 == cur_block).to(torch.float16)
                    b_row = (masked_grid * b_oh).sum(dim=1, keepdim=True)
                    cur_inner = torch.where(b_row == cur_val, self.inner_idx_f16, sentinel).amin(dim=3, keepdim=True)
                prob = (torch.exp((cur_val - global_max).clamp(min=-12.0, max=0.0)) * scale_inv16) / denom
                topk_parts.extend([cur_block, cur_inner, prob])
                if rank + 1 < self.export_topk:
                    cell_mask = (self.block_idx_f16 == cur_block) & (self.inner_idx_f16 == cur_inner)
                    masked_grid = torch.where(cell_mask, neg_inf, masked_grid)
            return pair, torch.cat(topk_parts, dim=1)

    t0 = time.perf_counter()
    raw_cfg = json.loads((hf_dir / "config.json").read_text())
    tc = raw_cfg["text_config"]
    theta = float(tc["rope_theta"])
    cfg = Qwen3Config(
        vocab_size=tc["vocab_size"],
        hidden_size=tc["hidden_size"],
        intermediate_size=tc["intermediate_size"],
        num_hidden_layers=tc["num_hidden_layers"],
        num_attention_heads=tc["num_attention_heads"],
        num_key_value_heads=tc["num_key_value_heads"],
        head_dim=tc["head_dim"],
        hidden_act=tc["hidden_act"],
        max_position_embeddings=max_ctx,
        rms_norm_eps=tc["rms_norm_eps"],
        rope_theta=theta,
        rope_parameters={"rope_theta": theta, "rope_type": "default"},
        tie_word_embeddings=True,
    )
    cfg.rope_theta = theta
    cfg.rope_parameters = {"rope_theta": theta, "rope_type": "default"}
    cfg.rope_scaling = None

    backbone_sd = {}
    embed_w_fp32 = None
    lm_prefix = "model.language_model."
    for k, f in iter_hf_safetensors(hf_dir):
        if k == f"{lm_prefix}embed_tokens.weight":
            embed_w_fp32 = f.get_tensor(k).float()
            continue
        if not k.startswith(lm_prefix):
            continue
        nk = "model." + k[len(lm_prefix):]
        tensor = f.get_tensor(k).to(torch.float16)
        if nk.endswith("_proj.weight") and tensor.ndim == 2:
            tensor = tensor.unsqueeze(-1).unsqueeze(-1)
        backbone_sd[nk] = tensor
    assert embed_w_fp32 is not None, f"Missing {lm_prefix}embed_tokens.weight"

    # 1. Export per-row symmetric int8 embed_tokens sidecar (mmap'd on CPU in Swift)
    max_abs = embed_w_fp32.abs().amax(dim=1).clamp(min=1e-8)
    scale = (max_abs / 127.0).to(torch.float16)
    quant = torch.round(embed_w_fp32 / scale.float().unsqueeze(1)).clamp(-127, 127).to(torch.int8)
    emb_path = out_dir / "embed_tokens.safetensors"
    save_file({"weight": quant.contiguous(), "scale": scale.contiguous()}, str(emb_path))
    print(f"Saved embed_tokens.safetensors ({dir_size_mb(emb_path):.1f} MiB)", flush=True)

    # 2. Build backbone + swap all RMSNorm to FP16-overflow-safe & ANE-FTZ-safe SafeFTZMaxAbsRMSNorm
    backbone = MossQwen3BackboneForiOS(cfg).to(torch.float16)
    backbone.load_state_dict(backbone_sd, assign=True, strict=True)
    del backbone_sd
    for lyr in backbone.model.layers:
        for attr in ("input_layernorm", "post_attention_layernorm"):
            old = getattr(lyr, attr)
            nw = SafeFTZMaxAbsRMSNorm(old.weight.shape[0], eps=float(old._eps.item())).to(torch.float16)
            nw.weight.data.copy_(old.weight.data)
            setattr(lyr, attr, nw)
        for attr in ("q_norm", "k_norm"):
            old = getattr(lyr.self_attn, attr)
            nw = SafeFTZMaxAbsRMSNorm(old.weight.shape[0], eps=float(old._eps.item())).to(torch.float16)
            nw.weight.data.copy_(old.weight.data)
            setattr(lyr.self_attn, attr, nw)
    old_norm = backbone.model.norm
    nw_norm = SafeFTZMaxAbsRMSNorm(old_norm.weight.shape[0], eps=float(old_norm._eps.item())).to(torch.float16)
    nw_norm.weight.data.copy_(old_norm.weight.data)
    backbone.model.norm = nw_norm
    backbone.eval()

    # 3. Palettize 28-layer Qwen3 backbone (6-bit KMeans, with optional mixed-bit 4-bit middle-layer FFNs)
    pal_yaml = yaml.safe_load((coreai_models_dir / "models/qwen3/qwen3_1_7b_6bit.yaml").read_text())
    pal_yaml["kmeans_palettization_config"]["global_config"]["op_state_spec"]["weight"]["n_bits"] = backbone_bits
    effective_ffn_bits = ffn_bits if (ffn_bits in (4, 6, 8) and ffn_bits != backbone_bits) else 0
    if effective_ffn_bits:
        # Keep edge layers (0, 1, 26, 27) and ALL attention projections at `backbone_bits`;
        # compress middle-layer FFNs (layers 2..25, ~60% of backbone params) to `effective_ffn_bits` (g=8).
        mid_layers = "|".join(str(i) for i in range(2, max(2, cfg.num_hidden_layers - 2)))
        pal_yaml["kmeans_palettization_config"].setdefault("module_name_configs", {})[
            rf"model\.layers\.({mid_layers})\.mlp\.(gate_proj|up_proj|down_proj)"
        ] = {
            "op_state_spec": {
                "weight": {
                    "n_bits": effective_ffn_bits,
                    "granularity": {
                        "type": "per_grouped_channel",
                        "axis": 0,
                        "group_size": 8,
                    },
                }
            }
        }
    pal_cfg = KMeansPalettizerConfig.from_dict(pal_yaml)

    q_trace = 8
    hidden = cfg.hidden_size
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    ref_x = torch.randn(1, q_trace, 1, hidden, dtype=torch.float16)
    ref_pos = torch.arange(q_trace).to(torch.uint16).unsqueeze(0)
    ref_step = torch.zeros((1,), dtype=torch.int32)
    ref_mask = torch.zeros(1, max_ctx, 1, q_trace, dtype=torch.float16)
    ref_k = torch.zeros(cfg.num_hidden_layers, 1, kv_dim, 1, max_ctx, dtype=torch.float16)
    ref_v = ref_k.clone()

    ffn_tag = f"+ffn{effective_ffn_bits}b" if effective_ffn_bits else ""
    print(f"Palettizing 28-layer MOSS decoder backbone ({backbone_bits}-bit{ffn_tag} KMeans, hidden={hidden}, ctx={max_ctx})...", flush=True)
    pal = KMeansPalettizer(backbone, pal_cfg)
    prepared = pal.prepare(example_inputs=(ref_x, ref_pos, ref_step, ref_mask, ref_k, ref_v), num_workers=workers)
    backbone = pal.finalize(prepared, backend=ExportBackend.CoreAI).eval()

    # 4. Palettize decoupled single-row lm_head Conv2d (ANE-native & avoids int8 tied-embedding compiler bug)
    lm_head_mod = SingleRowLMHead(hidden, cfg.vocab_size).to(torch.float16)
    lm_head_mod.lm_head.weight.data.copy_(embed_w_fp32.to(torch.float16).unsqueeze(-1).unsqueeze(-1))
    del embed_w_fp32
    lm_head_mod.eval()
    print(f"Palettizing single-row lm_head ({lm_head_bits}-bit KMeans, {hidden}->{cfg.vocab_size})...", flush=True)
    lm_pal_cfg = KMeansPalettizerConfig.from_dict({
        "kmeans_palettization_config": {
            "global_config": {
                "op_state_spec": {
                    "weight": {
                        "n_bits": lm_head_bits,
                        "granularity": {
                            "type": "per_grouped_channel",
                            "axis": 0,
                            "group_size": 16,
                        },
                    }
                }
            }
        }
    })
    lm_ref = torch.randn(1, hidden, 1, 1, dtype=torch.float16)
    lm_pal = KMeansPalettizer(lm_head_mod, lm_pal_cfg)
    lm_prep = lm_pal.prepare(example_inputs=(lm_ref,), num_workers=1)
    lm_head_mod = lm_pal.finalize(lm_prep, backend=ExportBackend.CoreAI).eval()

    # 5. Export into one Core AI decoder.aimodel
    # For max_ctx <= 2048 (default), fuse in-graph FP16 causal_mask + backbone + slot selection +
    # single-row lm_head + two-stage FP16 ANE argmax into a single 100%-ANE `extend` entrypoint.
    use_fused_decode = max_ctx <= 2048 and cfg.vocab_size % FusedMossQwen3DecoderForiOS.ARGMAX_BLOCK_SIZE == 0
    use_split_prefill = use_fused_decode and split_prefill
    decomp_table = torch.export.default_decompositions()
    decomp_table.pop(torch.ops.aten.silu.default)
    decomp_table.pop(torch.ops.aten.silu.out)
    seq_len_dim = torch.export.Dim("seq_len", max=max_ctx)
    converter = TorchConverter(mode=TorchConverter.Mode.RELEASE)
    register_custom_torch_lowering(converter)

    if use_fused_decode:
        fused_decoder = FusedMossQwen3DecoderForiOS(
            backbone, lm_head_mod, max_ctx, cfg.vocab_size, export_topk=export_topk
        ).to(torch.float16).eval()
        ref_target_pos = torch.zeros(1, 1, 1, 1, dtype=torch.float16)
        with torch.no_grad():
            fused_prog = torch.export.export(
                fused_decoder,
                args=(),
                kwargs={
                    "transformer_input": ref_x,
                    "position_ids": ref_pos,
                    "in_step": ref_step,
                    "target_pos_f16": ref_target_pos,
                    "key_cache": ref_k,
                    "value_cache": ref_v,
                },
                dynamic_shapes={
                    "transformer_input": {1: seq_len_dim},
                    "position_ids": {1: seq_len_dim},
                    "in_step": None,
                    "target_pos_f16": None,
                    "key_cache": None,
                    "value_cache": None,
                },
            ).run_decompositions(decomp_table)
            remove_functionalization(fused_prog)

        out_names = ["next_token_pair", "next_token_topk"] if export_topk > 0 else ["next_token_pair"]
        converter.add_exported_program(
            fused_prog,
            input_names=[
                TRANSFORMER_INPUT_NAME,
                POSITION_IDS_INPUT_NAME,
                IN_STEP_INPUT_NAME,
                "target_pos_f16",
            ],
            state_names=[KEY_CACHE_INPUT_NAME, VALUE_CACHE_INPUT_NAME],
            output_names=out_names,
            entrypoint_name="extend",
        )
        if use_split_prefill:
            prefill_decoder = PrefillMossQwen3DecoderForiOS(backbone, max_ctx).to(torch.float16).eval()
            with torch.no_grad():
                prefill_prog = torch.export.export(
                    prefill_decoder,
                    args=(),
                    kwargs={
                        "transformer_input": ref_x,
                        "position_ids": ref_pos,
                        "in_step": ref_step,
                        "target_pos_f16": ref_target_pos,
                        "key_cache": ref_k,
                        "value_cache": ref_v,
                    },
                    dynamic_shapes={
                        "transformer_input": {1: seq_len_dim},
                        "position_ids": {1: seq_len_dim},
                        "in_step": None,
                        "target_pos_f16": None,
                        "key_cache": None,
                        "value_cache": None,
                    },
                ).run_decompositions(decomp_table)
                remove_functionalization(prefill_prog)
            converter.add_exported_program(
                prefill_prog,
                input_names=[
                    TRANSFORMER_INPUT_NAME,
                    POSITION_IDS_INPUT_NAME,
                    IN_STEP_INPUT_NAME,
                    "target_pos_f16",
                ],
                state_names=[KEY_CACHE_INPUT_NAME, VALUE_CACHE_INPUT_NAME],
                output_names=["prefill_anchor"],
                entrypoint_name="prefill",
            )
    else:
        with torch.no_grad():
            ext_prog = torch.export.export(
                backbone,
                args=(),
                kwargs={
                    "transformer_input": ref_x,
                    "position_ids": ref_pos,
                    "in_step": ref_step,
                    "causal_mask": ref_mask,
                    "key_cache": ref_k,
                    "value_cache": ref_v,
                },
                dynamic_shapes={
                    "transformer_input": {1: seq_len_dim},
                    "position_ids": {1: seq_len_dim},
                    "in_step": None,
                    "causal_mask": {3: seq_len_dim},
                    "key_cache": None,
                    "value_cache": None,
                },
            ).run_decompositions(decomp_table)
            remove_functionalization(ext_prog)

            lm_prog = torch.export.export(
                lm_head_mod, args=(), kwargs={"hidden_state": lm_ref}, dynamic_shapes=None
            ).run_decompositions(decomp_table)
            remove_functionalization(lm_prog)

        converter.add_exported_program(
            ext_prog,
            input_names=[
                TRANSFORMER_INPUT_NAME,
                POSITION_IDS_INPUT_NAME,
                IN_STEP_INPUT_NAME,
                CAUSAL_MASK_INPUT_NAME,
            ],
            state_names=[KEY_CACHE_INPUT_NAME, VALUE_CACHE_INPUT_NAME],
            output_names=["hidden_states"],
            entrypoint_name="extend",
        )
        converter.add_exported_program(
            lm_prog,
            input_names=["hidden_state"],
            state_names=[],
            output_names=["logits"],
            entrypoint_name="lm_head",
        )

    coreai_program: AIProgram = converter.to_coreai()
    cache_constraint = HardwareConstraints(
        AllocationType.IOSurface,
        interleave=[1, 1, 8, 1, 1],
        alignments=[1, 1, 1, 1, 8 * max_ctx, 1],
    )
    coreai_program.set_hardware_constraints(
        "extend",
        {
            KEY_CACHE_INPUT_NAME: cache_constraint,
            VALUE_CACHE_INPUT_NAME: cache_constraint,
            KEY_CACHE_OUTPUT_NAME: cache_constraint,
            VALUE_CACHE_OUTPUT_NAME: cache_constraint,
        },
    )
    extend_q_lens = (8,) if use_split_prefill else (8, 16, 64)
    static_shapes = {}
    for q_len in extend_q_lens:
        entry_shapes = {
            TRANSFORMER_INPUT_NAME: (1, q_len, 1, hidden),
            POSITION_IDS_INPUT_NAME: (1, q_len),
            KEY_CACHE_INPUT_NAME: (cfg.num_hidden_layers, 1, kv_dim, 1, max_ctx),
            VALUE_CACHE_INPUT_NAME: (cfg.num_hidden_layers, 1, kv_dim, 1, max_ctx),
        }
        if not use_fused_decode:
            entry_shapes[CAUSAL_MASK_INPUT_NAME] = (1, max_ctx, 1, q_len)
        static_shapes[f'"{max_ctx}_{q_len}"'] = entry_shapes
    coreai_program.set_static_shape_config("extend", static_shapes)

    if use_split_prefill:
        coreai_program.set_hardware_constraints(
            "prefill",
            {
                KEY_CACHE_INPUT_NAME: cache_constraint,
                VALUE_CACHE_INPUT_NAME: cache_constraint,
                KEY_CACHE_OUTPUT_NAME: cache_constraint,
                VALUE_CACHE_OUTPUT_NAME: cache_constraint,
            },
        )
        prefill_q_lens = (8, 16, 64, 128, 256) if prefill_max_q >= 256 else (8, 16, 64, 128)
        prefill_shapes = {}
        for q_len in prefill_q_lens:
            prefill_shapes[f'"{max_ctx}_{q_len}"'] = {
                TRANSFORMER_INPUT_NAME: (1, q_len, 1, hidden),
                POSITION_IDS_INPUT_NAME: (1, q_len),
                KEY_CACHE_INPUT_NAME: (cfg.num_hidden_layers, 1, kv_dim, 1, max_ctx),
                VALUE_CACHE_INPUT_NAME: (cfg.num_hidden_layers, 1, kv_dim, 1, max_ctx),
            }
        coreai_program.set_static_shape_config("prefill", prefill_shapes)

    dest = out_dir / "decoder.aimodel"
    if dest.exists():
        shutil.rmtree(dest)
    coreai_program.save_asset(dest)
    prefill_list_str = ",".join(str(q) for q in ((8, 16, 64, 128, 256) if prefill_max_q >= 256 else (8, 16, 64, 128)))
    mode_tag = (
        f"split-prefill({prefill_list_str}) + fused decode(8, topk={export_topk})"
        if use_split_prefill
        else ("fused ANE decode (causal_mask + lm_head + argmax)" if use_fused_decode else "decoupled extend + lm_head")
    )
    print(f"Saved decoder.aimodel [{mode_tag}] ({dir_size_mb(dest):.1f} MiB) in {time.perf_counter() - t0:.1f}s", flush=True)
    return raw_cfg


def export_embedded_tokenizer(hf_dir: Path, out_dir: Path) -> None:
    tok_dir = out_dir / "tokenizer"
    if tok_dir.exists():
        shutil.rmtree(tok_dir)
    tok_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(hf_dir), use_fast=True, local_files_only=True, trust_remote_code=False)
    tok.save_pretrained(str(tok_dir))
    for child in list(tok_dir.iterdir()):
        if child.name not in ("tokenizer.json", "tokenizer_config.json"):
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    assert (tok_dir / "tokenizer.json").is_file() and (tok_dir / "tokenizer_config.json").is_file()
    print(f"Saved embedded tokenizer ({dir_size_mb(tok_dir):.1f} MiB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", choices=list(MOSS_SOURCE_INFO), default="moss-transcribe-diarize-0.9b")
    parser.add_argument("--hf-dir", type=Path, required=True, help="Verified local MOSS-Transcribe-Diarize HF snapshot")
    parser.add_argument("--coreai-models-dir", type=Path, required=True, help="Pinned apple/coreai-models checkout")
    parser.add_argument("--output-dir", type=Path, required=True, help="Target bundle folder to populate")
    parser.add_argument("--context", type=int, default=2048, choices=[1024, 2048, 4096])
    parser.add_argument("--encoder-bits", type=int, default=6, choices=[6, 8, 16])
    parser.add_argument("--encoder-ffn-bits", type=int, default=0, choices=[0, 4, 6, 8],
                        help="Optional lower bit-width for middle-layer Whisper encoder FFNs (layers 2..N-3); 0 matches --encoder-bits")
    parser.add_argument("--encoder-attention", choices=["original", "key", "query"], default="key",
                        help="Encoder SDPA layout: 'key' (default) uses per-head K^T Q + shared K transpose (~33%% faster on ANE, zero accuracy loss)")
    parser.add_argument("--encoder-head-group", type=int, default=1,
                        help="Heads sharing a softmax block when --encoder-attention is key/query (must divide 16)")
    parser.add_argument("--encoder-query-chunk", type=int, default=250)
    parser.add_argument("--backbone-bits", type=int, default=6, choices=[4, 6, 8])
    parser.add_argument("--ffn-bits", type=int, default=4, choices=[0, 4, 6, 8],
                        help="Optional lower bit-width for middle-layer FFNs (layers 2..N-3); 0 matches --backbone-bits")
    parser.add_argument("--lm-head-bits", type=int, default=6, choices=[6, 8])
    parser.add_argument("--export-topk", type=int, default=3, choices=[0, 3, 5],
                        help="ANE-native FP16-safe Top-K token+probability output (next_token_topk) for downstream rescue")
    parser.add_argument("--prefill-max-q", type=int, default=128, choices=[128, 256],
                        help="Largest split-prefill chunk size (128 or 256)")
    parser.add_argument("--no-split-prefill", action="store_true",
                        help="Disable split backbone-only prefill entrypoints and fall back to legacy extend_{ctx}_{8,16,64}")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--encoder-only", action="store_true", help="Only re-export audio_encoder.aimodel in place")
    parser.add_argument("--decoder-only", action="store_true", help="Only re-export decoder.aimodel and embed_tokens.safetensors in place")
    args = parser.parse_args()

    src = str(args.coreai_models_dir.resolve() / "python/src")
    if src not in sys.path:
        sys.path.insert(0, src)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.decoder_only:
        export_audio_encoder(
            args.hf_dir,
            args.output_dir,
            args.encoder_bits,
            args.encoder_query_chunk,
            args.workers,
            encoder_ffn_bits=args.encoder_ffn_bits,
            encoder_attention=args.encoder_attention,
            encoder_head_group=args.encoder_head_group,
        )
        if args.encoder_only:
            return

    raw_cfg = export_decoder_and_embeddings(
        args.hf_dir,
        args.coreai_models_dir,
        args.output_dir,
        args.context,
        args.backbone_bits,
        args.lm_head_bits,
        args.workers,
        export_topk=args.export_topk,
        ffn_bits=args.ffn_bits,
        split_prefill=not args.no_split_prefill,
        prefill_max_q=args.prefill_max_q,
    )
    if args.decoder_only:
        return
    export_embedded_tokenizer(args.hf_dir, args.output_dir)

    hf_model_id, revision = MOSS_SOURCE_INFO[args.model_id]
    text_cfg = raw_cfg["text_config"]
    audio_cfg = raw_cfg["audio_config"]
    proc_cfg_path = args.hf_dir / "processor_config.json"
    proc_cfg = json.loads(proc_cfg_path.read_text()) if proc_cfg_path.is_file() else {}
    tok_json = json.loads((args.output_dir / "tokenizer/tokenizer.json").read_text())
    added = {x["content"]: int(x["id"]) for x in tok_json.get("added_tokens", [])}

    merge_size = int(raw_cfg.get("audio_merge_size", 4))
    max_source_pos = int(audio_cfg.get("max_source_positions", 1500))
    fused_decode = bool(args.context <= 2048 and int(text_cfg["vocab_size"]) % 128 == 0)
    use_split = bool(fused_decode and not args.no_split_prefill)
    enc_ffn_tag = f"-encffn{args.encoder_ffn_bits}b" if (args.encoder_ffn_bits in (4, 6, 8) and args.encoder_ffn_bits != args.encoder_bits) else ""
    enc_attn_tag = f"-attn{args.encoder_attention}g{args.encoder_head_group}" if args.encoder_attention != "original" else ""
    ffn_tag = f"-ffn{args.ffn_bits}b" if (args.ffn_bits in (4, 6, 8) and args.ffn_bits != args.backbone_bits) else ""
    topk_tag = f"-topk{args.export_topk}" if args.export_topk > 0 else ""
    split_tag = f"-splitprefill{args.prefill_max_q}" if (use_split and args.prefill_max_q > 128) else ("-splitprefill" if use_split else "")
    meta = {
        "kind": "asr",
        "asr_family": "moss_transcribe_diarize",
        "compression": f"enc-{args.encoder_bits}bit{enc_ffn_tag}{enc_attn_tag}-dec-{args.backbone_bits}bit{ffn_tag}-lm{args.lm_head_bits}{split_tag}{topk_tag}-emb-int8",
        "source": {
            "hf_model_id": hf_model_id,
            "revision": revision,
        },
        "assets": {
            "audio_encoder": "audio_encoder.aimodel",
            "decoder": "decoder.aimodel",
        },
        "auxiliary_assets": {
            "embed_tokens": "embed_tokens.safetensors",
        },
        "language": {
            "max_context_length": args.context,
            "embedded_tokenizer": True,
            "vocab_size": int(text_cfg["vocab_size"]),
            "hidden_size": int(text_cfg["hidden_size"]),
            "eos_token_ids": [151643, 151645],
            "fused_decode": fused_decode,
            "split_prefill": use_split,
            "prefill_max_q": int(args.prefill_max_q) if use_split else None,
            "export_topk": int(args.export_topk),
            "argmax_block_size": 128,
        },
        "asr": {
            "sample_rate": 16000,
            "n_mels": int(audio_cfg.get("num_mel_bins", 80)),
            "n_fft": 400,
            "hop_length": 160,
            "chunk_seconds": 30,
            "chunk_frames": max_source_pos * 2,
            "chunk_tokens": max_source_pos // merge_size,
            "audio_merge_size": merge_size,
            "audio_tokens_per_second": float(proc_cfg.get("audio_tokens_per_second", 12.5)),
            "enable_time_marker": bool(proc_cfg.get("enable_time_marker", True)),
            "time_marker_every_seconds": int(proc_cfg.get("time_marker_every_seconds", 5)),
            "audio_start_token_id": added.get("<|audio_start|>", 151669),
            "audio_end_token_id": added.get("<|audio_end|>", 151670),
            "audio_pad_token_id": int(raw_cfg.get("audio_token_id", added.get("<|audio_pad|>", 151671))),
            "encoder_attention": args.encoder_attention,
        },
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Bundle ready at {args.output_dir} ({dir_size_mb(args.output_dir):.1f} MiB)", flush=True)


if __name__ == "__main__":
    main()
