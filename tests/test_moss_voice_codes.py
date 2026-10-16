import os
import wave

import pytest

import tts.custom_voice_manager as cvm
from tts.moss_engine import MossTTSEngine
from tts.qwen3_clone_engine import Qwen3CloneTTSEngine
from tts.qwen3_engine import Qwen3TTSEngine


@pytest.fixture()
def voice_env(tmp_path, monkeypatch):
    """把 CustomVoiceManager 的存储目录指向临时目录，避免触碰项目数据"""
    monkeypatch.setattr(cvm, "CUSTOM_VOICES_DIR", str(tmp_path))
    monkeypatch.setattr(cvm, "AUDIO_DIR", str(tmp_path / "audio"))
    monkeypatch.setattr(cvm, "VOICES_FILE", str(tmp_path / "voices.json"))
    return tmp_path


def _make_wav(path, seconds=1):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(b"\x00\x00" * 24000 * seconds)
    return str(path)


class FakeEncoder:
    """代替 _MossRefEncoder：不加载模型，只统计调用次数"""

    def __init__(self):
        self.calls = 0

    def encode(self, path):
        self.calls += 1
        return [[1, 2], [3, 4]]


class BrokenEncoder:
    def encode(self, path):
        raise AssertionError("不应触发重新编码")


def test_moss_codes_sidecar_roundtrip(voice_env):
    wav = _make_wav(voice_env / "cv_test.wav")
    mtime = os.path.getmtime(wav)
    codes = [[7] * 16 for _ in range(5)]

    cvm.CustomVoiceManager.save_moss_codes(wav, mtime, codes)
    assert os.path.exists(cvm.moss_codes_path(wav))
    assert cvm.CustomVoiceManager.load_moss_codes(wav, mtime) == codes


def test_moss_codes_invalidated_by_mtime(voice_env):
    wav = _make_wav(voice_env / "cv_test.wav")
    mtime = os.path.getmtime(wav)
    cvm.CustomVoiceManager.save_moss_codes(wav, mtime, [[1]])

    # 音频被替换（mtime 变化）后旧 codes 失效
    os.utime(wav, (mtime + 10, mtime + 10))
    assert cvm.CustomVoiceManager.load_moss_codes(wav, os.path.getmtime(wav)) is None


def test_moss_codes_missing_or_corrupt(voice_env):
    wav = _make_wav(voice_env / "cv_test.wav")
    assert cvm.CustomVoiceManager.load_moss_codes(wav, 123.0) is None

    # 损坏的侧车文件返回 None 而不是抛异常
    path = cvm.moss_codes_path(wav)
    with open(path, "wb") as f:
        f.write(b"not an npz")
    assert cvm.CustomVoiceManager.load_moss_codes(wav, 123.0) is None


def test_engine_codes_cache_and_sidecar_ladder(voice_env):
    wav = _make_wav(voice_env / "cv_test.wav")
    mtime = os.path.getmtime(wav)
    manager = cvm.CustomVoiceManager()

    engine = MossTTSEngine(use_gpu=False, custom_voice_manager=manager, config={})
    fake = FakeEncoder()
    engine._get_ref_encoder = lambda: fake

    # 首次：CPU 编码一次并落盘
    codes = engine._get_prompt_codes(wav)
    assert codes == [[1, 2], [3, 4]]
    assert fake.calls == 1
    assert os.path.exists(cvm.moss_codes_path(wav))

    # 第二次：内存缓存命中，不再编码
    assert engine._get_prompt_codes(wav) == codes
    assert fake.calls == 1

    # 新引擎实例：直接读侧车文件，不触发编码
    engine2 = MossTTSEngine(use_gpu=False, custom_voice_manager=manager, config={})
    engine2._get_ref_encoder = lambda: BrokenEncoder()
    assert engine2._get_prompt_codes(wav) == codes

    # 音频更新（mtime 变化）后重新编码
    os.utime(wav, (mtime + 20, mtime + 20))
    engine3 = MossTTSEngine(use_gpu=False, custom_voice_manager=manager, config={})
    fake3 = FakeEncoder()
    engine3._get_ref_encoder = lambda: fake3
    engine3._get_prompt_codes(wav)
    assert fake3.calls == 1


def test_stop_bumps_speak_generation():
    engines = [
        MossTTSEngine(use_gpu=False, config={}),
        Qwen3TTSEngine(config={}),
        Qwen3CloneTTSEngine(config={}),
    ]
    for engine in engines:
        before = engine._speak_gen
        engine.stop()
        assert engine._speak_gen == before + 1
        assert engine.is_playing is False


def test_delete_removes_sidecar(voice_env):
    manager = cvm.CustomVoiceManager()
    wav = _make_wav(voice_env / "audio" / "cv_del.wav")
    voice = manager.add("待删音色", wav, "参考文本")
    codes_path = cvm.moss_codes_path(voice["audio_path"])
    assert os.path.exists(voice["audio_path"])

    cvm.CustomVoiceManager.save_moss_codes(voice["audio_path"], os.path.getmtime(voice["audio_path"]), [[1]])
    assert os.path.exists(codes_path)

    assert manager.delete(voice["id"]) is True
    assert not os.path.exists(voice["audio_path"])
    assert not os.path.exists(codes_path)
