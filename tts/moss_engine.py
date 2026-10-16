import json
import os
import threading
import time as _time
import wave
from pathlib import Path

import numpy as np

from .base import BaseTTSEngine

BUILTIN_VOICES = {
    # 中文男声
    "Junhao": "中文男声-模思智能",
    "Zhiming": "中文男声-京味胡同闲聊",
    "Weiguo": "中文男声-说书",
    # 中文女声
    "Xiaoyu": "中文女声-明星",
    "Yuewen": "中文女声-机车",
    "Lingyu": "中文女声-深夜电台",
    # 英文
    "Trump": "英文男声-Trump",
    "Ava": "英文女声-The Bitter Lesson",
    "Bella": "英文女声-A Gentle Reminder",
    "Adam": "英文男声-English News",
    "Nathan": "英文男声-The Quiet Motion",
    # 日文
    "Soyo": "日文女声",
    "Saki": "日文女声",
    "Mortis": "日文女声",
    "Umiri": "日文女声",
    "Mei": "日文女声",
    "Anon": "日文女声",
    "Arisa": "日文女声",
}


class _MossRefEncoder:
    """MOSS 参考音频编码器（CPU 独立 session）。

    codec 编码器的激活内存随时长近似平方增长（实测 10s ≈ +0.8GB、19s ≈ +2.1GB、29s ≈ +4.7GB），
    若在请求路径用 GPU runtime 编码，onnxruntime 的 CUDA arena 会把峰值常驻显存且不回落。
    这里用 CPU session 在后台线程对每个音色只编码一次，结果落盘侧车文件，
    请求路径直接使用缓存 codes（与内置音色 manifest 预计算 prompt_audio_codes 的官方模式一致）。
    """

    def __init__(self, model_dir):
        import onnxruntime as ort
        import torch
        import torchaudio
        from onnx_tts_runtime import ensure_browser_onnx_model_dir

        self._torch = torch
        self._torchaudio = torchaudio

        base = ensure_browser_onnx_model_dir(model_dir)
        manifest = json.loads((base / "browser_poc_manifest.json").read_text(encoding="utf-8"))
        codec_meta_path = (base / manifest["model_files"]["codec_meta"]).resolve()
        codec_meta = json.loads(codec_meta_path.read_text(encoding="utf-8"))
        cfg = codec_meta["codec_config"]
        self.sample_rate = int(cfg["sample_rate"])
        self.channels = int(cfg["channels"])
        self.num_quantizers = int(cfg["num_quantizers"])
        encode_path = (codec_meta_path.parent / codec_meta["files"]["encode"]).resolve()

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(encode_path), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def encode(self, audio_path) -> list:
        """参考音频 → prompt_audio_codes（[帧数][num_quantizers] 的 int 列表）"""
        torch, torchaudio = self._torch, self._torchaudio
        waveform, sample_rate = torchaudio.load(str(Path(audio_path).expanduser().resolve()))
        waveform = waveform.to(torch.float32)
        if sample_rate != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sample_rate, self.sample_rate)
        current_channels = int(waveform.shape[0])
        if current_channels == self.channels:
            pass
        elif current_channels == 1 and self.channels > 1:
            waveform = waveform.repeat(self.channels, 1)
        elif current_channels > 1 and self.channels == 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        else:
            raise ValueError(
                f"Unsupported reference audio channel conversion: {current_channels} -> {self.channels}"
            )
        x = waveform.unsqueeze(0).detach().cpu().numpy().astype(np.float32, copy=False)
        waveform_length = int(x.shape[-1])
        outputs = self.session.run(
            None,
            {
                "waveform": x,
                "input_lengths": np.asarray([waveform_length], dtype=np.int32),
            },
        )
        named_outputs = {
            output.name: value for output, value in zip(self.session.get_outputs(), outputs)
        }
        audio_codes = np.asarray(named_outputs["audio_codes"], dtype=np.int32)
        code_length = int(np.asarray(named_outputs["audio_code_lengths"], dtype=np.int32).reshape(-1)[0])
        return audio_codes[0, :code_length, :].tolist()


class MossTTSEngine(BaseTTSEngine):
    def __init__(self, model_dir=None, use_gpu=False, custom_voice_manager=None, config=None):
        self.config = config or {}
        self.use_gpu = use_gpu
        self.is_playing = False
        self.audio_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")
        os.makedirs(self.audio_dir, exist_ok=True)
        self._loaded = False
        self._runtime = None
        self.custom_voice_manager = custom_voice_manager
        self._sample_rate = 24000

        # 生成代数：每次 speak_streaming / stop() 都 +1。
        # 后台生成线程持有自己那一代的编号，发现代数不一致即在下个 chunk 边界退出，
        # 避免打断后旧线程因 is_playing 被新请求重新置 True 而复活（幽灵线程并发
        # 抢占 GPU、串扰共享的 codec 流式解码会话）。
        self._speak_gen = 0
        self._speak_gen_lock = threading.Lock()
        # 共享的 codec_streaming_session 状态不可重入：同一时刻只允许一个 chunk 在解码
        self._codec_lock = threading.Lock()

        # 克隆 prompt codes 缓存：内存 (path → (mtime, codes)) + 磁盘侧车文件。
        # 参考音频编码只在 CPU 上做一次，之后请求路径零编码开销。
        self._codes_cache = {}
        self._codes_lock = threading.Lock()
        self._ref_encoder = None
        self._ref_encoder_lock = threading.Lock()

        # 模型目录优先级：构造参数 > config.json 的 moss_model_dir > 环境变量 MOSS_TTS_MODEL_DIR
        self.model_dir = (
            model_dir
            or self.config.get("moss_model_dir")
            or os.environ.get("MOSS_TTS_MODEL_DIR")
            or ""
        )

    def _get_ref_encoder(self):
        with self._ref_encoder_lock:
            if self._ref_encoder is None:
                if not self.model_dir:
                    raise RuntimeError("MOSS TTS 未配置模型目录，无法编码参考音频")
                self._ref_encoder = _MossRefEncoder(self.model_dir)
            return self._ref_encoder

    def _get_prompt_codes(self, ref_audio) -> list:
        """取参考音频的 prompt_audio_codes：内存缓存 → 磁盘侧车 → CPU 编码一次并落盘"""
        path = os.path.abspath(ref_audio)
        mtime = os.path.getmtime(path)
        cached = self._codes_cache.get(path)
        if cached and cached[0] == mtime:
            return cached[1]
        with self._codes_lock:
            cached = self._codes_cache.get(path)
            if cached and cached[0] == mtime:
                return cached[1]
            codes = None
            if self.custom_voice_manager is not None:
                codes = self.custom_voice_manager.load_moss_codes(path, mtime)
            if codes is None:
                t0 = _time.perf_counter()
                codes = self._get_ref_encoder().encode(path)
                print(f"[MOSS TTS] 参考音频编码完成: {os.path.basename(path)} "
                      f"{_time.perf_counter() - t0:.1f}s (CPU, 之后走缓存)")
                if self.custom_voice_manager is not None:
                    try:
                        self.custom_voice_manager.save_moss_codes(path, mtime, codes)
                    except Exception as e:
                        print(f"[MOSS TTS] codes 落盘失败(不影响使用): {e}")
            self._codes_cache[path] = (mtime, codes)
            return codes

    def ensure_voice_codes(self, audio_path) -> bool:
        """确保某参考音频的 codes 已就绪（后台线程调用，失败只记日志）"""
        try:
            self._get_prompt_codes(audio_path)
            return True
        except Exception as e:
            print(f"[MOSS TTS] 预编码参考音频失败(忽略): {audio_path} ({e})")
            return False

    def ensure_voice_codes_async(self, audio_path):
        thread = threading.Thread(target=self.ensure_voice_codes, args=(audio_path,), daemon=True)
        thread.start()
        return thread

    def preload(self):
        """预加载：若当前 AI 音色是自定义克隆音色，后台预计算其 MOSS codes"""
        try:
            # 函数级导入避免循环依赖；ai_voice 可能运行中被修改，读最新配置而非构造快照
            from state import load_config
            voice = load_config().get("ai_voice")
            if not voice or not self.custom_voice_manager or not self.model_dir:
                return
            custom = self.custom_voice_manager.get_by_name(voice)
            if custom:
                self.ensure_voice_codes_async(custom["audio_path"])
        except Exception as e:
            print(f"[MOSS TTS] 预加载失败(忽略): {e}")

    def _ensure_runtime(self):
        if self._loaded and self._runtime is not None:
            return self._runtime
        if not self.model_dir:
            print("[MOSS TTS] 未配置模型目录：请在 config.json 设置 moss_model_dir，"
                  "或设置环境变量 MOSS_TTS_MODEL_DIR（指向 MOSS-TTS-Nano-100M-ONNX 快照目录）")
            return None
        try:
            from onnx_tts_runtime import OnnxTtsRuntime
            self._runtime = OnnxTtsRuntime(
                model_dir=self.model_dir,
                execution_provider="cuda" if self.use_gpu else "cpu",
            )
            self._loaded = True
            return self._runtime
        except Exception as e:
            print(f"[MOSS TTS] 初始化失败: {e}")
            return None

    async def speak(self, text, voice_id=None):
        """非流式合成：内部走 speak_streaming（同样的 codes 缓存路径），聚合成 wav 文件"""
        output_path = os.path.join(self.audio_dir, "current_audio.wav")

        audio_chunks = []
        async for chunk in self.speak_streaming(text, voice_id):
            audio_chunks.append(chunk)

        if not audio_chunks:
            print("[MOSS TTS] 未生成音频数据")
            return None

        audio = np.concatenate(audio_chunks).astype(np.float32)
        pcm16 = np.round(np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
        with wave.open(output_path, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(int(self._sample_rate))
            wav_file.writeframes(pcm16.tobytes())
        return "/static/current_audio.wav"

    async def speak_streaming(self, text, voice_id=None):
        """流式合成语音 — 逐 chunk 内采用增量流式解码，首段音频在生成数帧后即返回"""
        self.is_playing = True
        with self._speak_gen_lock:
            self._speak_gen += 1
            gen = self._speak_gen

        try:
            runtime = self._ensure_runtime()
            if runtime is None:
                return

            import queue as _queue
            import asyncio as _asyncio
            from ort_cpu_runtime import _compute_stream_lead_seconds

            t0 = _time.perf_counter()

            self._sample_rate = int(runtime.codec_meta["codec_config"]["sample_rate"])
            sample_rate = self._sample_rate

            ref_audio = None
            if voice_id and self.custom_voice_manager:
                custom = self.custom_voice_manager.get_by_name(voice_id)
                if custom:
                    ref_audio = custom["audio_path"]

            if ref_audio:
                # 克隆音色：使用缓存 codes（首次 CPU 编码一次后落盘复用），
                # 请求路径不再跑 GPU 编码器（其激活内存随时长平方增长且 arena 常驻）
                prompt_audio_codes = self._get_prompt_codes(ref_audio)
            else:
                voice = voice_id if voice_id and voice_id in BUILTIN_VOICES else "Xiaoyu"
                prompt_audio_codes = runtime.resolve_prompt_audio_codes(voice=voice, prompt_audio_path=None)

            text_chunks = runtime.split_voice_clone_text(text, max_tokens=75)

            # CUDA 优化版流式解码预算（参照 MOSS-TTS-Nano PyTorch 版 _install_stream_decode_budget_patch）
            def _decode_budget(emitted, first_time):
                if first_time is None:
                    return 4
                lead = _compute_stream_lead_seconds(emitted, sample_rate, first_time)
                if lead < 0.20:
                    return 4
                if lead < 0.55:
                    return 6
                if lead < 1.10:
                    return 8
                return 12

            audio_queue = _queue.Queue()

            def generate_all():
                try:
                    for chunk_text in text_chunks:
                        if not chunk_text.strip() or gen != self._speak_gen:
                            break

                        text_token_ids = runtime.encode_text(chunk_text)
                        request_rows = runtime.build_voice_clone_request_rows(prompt_audio_codes, text_token_ids)

                        # ---- 块内增量流式解码 ----
                        # codec_streaming_session 是共享的有状态会话，同一时刻只允许
                        # 一个 chunk 使用；打断后旧线程的收尾 chunk 与新请求在此串行
                        with self._codec_lock:
                            if gen != self._speak_gen:
                                break
                            runtime.codec_streaming_session.reset()
                            pending_frames = []
                            emitted_samples = 0
                            first_emit_time = None
                            decode_count = 0

                            def flush_pending(force):
                                nonlocal emitted_samples, first_emit_time, decode_count
                                if gen != self._speak_gen:
                                    pending_frames.clear()
                                    return
                                if not pending_frames:
                                    return
                                budget = _decode_budget(emitted_samples, first_emit_time)
                                if not force and len(pending_frames) < max(1, budget):
                                    return
                                n = len(pending_frames) if force else min(len(pending_frames), max(1, budget))
                                chunk = pending_frames[:n]
                                del pending_frames[:n]
                                r = runtime.codec_streaming_session.run_frames(chunk)
                                if r is None:
                                    return
                                arr, length = r
                                if length <= 0:
                                    return
                                if first_emit_time is None:
                                    first_emit_time = _time.perf_counter()
                                    print(f"[MOSS TTS] 首包延迟: {first_emit_time - t0:.2f}s")
                                emitted_samples += length
                                decode_count += 1
                                channels = [arr[0, ci, :length].copy().astype(np.float32) for ci in range(arr.shape[1])]
                                merged = np.mean(channels, axis=0) if len(channels) > 1 else channels[0]
                                audio_queue.put(merged)

                            def on_frame(_gf, _si, frame):
                                if gen != self._speak_gen:
                                    return
                                pending_frames.append(list(frame))
                                flush_pending(False)

                            try:
                                runtime.generate_audio_frames(request_rows, on_frame=on_frame)
                                flush_pending(True)
                            finally:
                                runtime.codec_streaming_session.reset()

                        # chunk 间静音
                        if chunk_text != text_chunks[-1]:
                            word_count = len([w for w in chunk_text.strip().split() if w])
                            pause_seconds = 0.24 if word_count <= 4 else 0.14
                            pause_samples = int(sample_rate * pause_seconds)
                            if pause_samples > 0:
                                audio_queue.put(np.zeros(pause_samples, dtype=np.float32))

                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    audio_queue.put(e)
                finally:
                    audio_queue.put(None)

            thread = threading.Thread(target=generate_all, daemon=True)
            thread.start()

            while True:
                item = await _asyncio.get_event_loop().run_in_executor(None, audio_queue.get)
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            # 消费端退出（正常完成 / 打断 / 客户端断开）都作废本次生成代数，
            # 后台线程在下一个 chunk 边界自行退出，不会残留幽灵线程
            with self._speak_gen_lock:
                if self._speak_gen == gen:
                    self._speak_gen += 1
                    self.is_playing = False
            yield item

    @property
    def sample_rate(self):
        return self._sample_rate

    def get_voices(self):
        return list(BUILTIN_VOICES.keys())

    def get_voice_info(self, voice_id):
        return BUILTIN_VOICES.get(voice_id, None)

    def stop(self):
        # 代数 +1：正在跑的生成线程在下一个 chunk 边界立即退出
        with self._speak_gen_lock:
            self._speak_gen += 1
        self.is_playing = False

    def unload(self):
        self._runtime = None
        self._loaded = False
        self._ref_encoder = None
        self._codes_cache.clear()
        import gc
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
