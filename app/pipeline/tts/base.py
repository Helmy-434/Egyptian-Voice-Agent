from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, TypeGuard, runtime_checkable

from app.configs import PROJECT_ROOT, Settings
from app.contracts import MAX_SPEAKABLE_CHARS

__all__ = [
    "AudioChunk",
    "MAX_SPEAKABLE_CHARS",
    "TTSEngine",
    "TTSError",
    "Voice",
    "VoiceOption",
    "create_tts_engine",
    "get_voice_options",
    "is_supported_voice",
]

Voice = Literal["male", "female", "ahmed", "ali", "hadeer", "rana"]
VoiceGender = Literal["male", "female"]

VOICETUT_EXTRA_VOICE_GENDERS: dict[Voice, VoiceGender] = {
    "ahmed": "male",
    "ali": "male",
    "hadeer": "female",
    "rana": "female",
}


@dataclass(frozen=True, slots=True)
class VoiceOption:
    value: Voice
    label: str
    gender: VoiceGender


def get_voice_options(settings: Settings) -> tuple[VoiceOption, ...]:
    """Return voice choices supported by the configured TTS provider."""
    if settings.tts_provider == "cloud":
        return (
            VoiceOption("male", "Male", "male"),
            VoiceOption("female", "Female", "female"),
        )

    available_extra_voices = _available_extra_voicetut_voices(settings)
    options = [
        VoiceOption(
            "male",
            f"{settings.voicetut_male_voice.title()} (Male)",
            "male",
        ),
        VoiceOption(
            "female",
            f"{settings.voicetut_female_voice.title()} (Female)",
            "female",
        ),
    ]
    options.extend(
        VoiceOption(voice, f"{voice.title()} ({gender.title()})", gender)
        for voice, gender in VOICETUT_EXTRA_VOICE_GENDERS.items()
        if voice in available_extra_voices
    )
    return tuple(options)


def _available_extra_voicetut_voices(settings: Settings) -> set[str]:
    voice_dir = Path(settings.voicetut_voice_dir).expanduser()
    if not voice_dir.is_absolute():
        voice_dir = PROJECT_ROOT / voice_dir
    if not voice_dir.is_dir():
        return set()

    prompt_path = voice_dir / "prompt_text"
    if not prompt_path.is_file():
        return set()

    transcripts = {
        line.split("|", 1)[0].strip()
        for line in prompt_path.read_text(encoding="utf-8").splitlines()
        if "|" in line and line.split("|", 1)[1].strip()
    }
    return {
        voice
        for voice in VOICETUT_EXTRA_VOICE_GENDERS
        if (voice_dir / f"{voice}.wav").is_file()
        and (voice_dir / f"{voice}.wav").stat().st_size > 0
        and voice in transcripts
        and voice not in (settings.voicetut_male_voice, settings.voicetut_female_voice)
    }


def is_supported_voice(settings: Settings, value: object) -> TypeGuard[Voice]:
    return isinstance(value, str) and any(
        option.value == value for option in get_voice_options(settings)
    )


class TTSError(Exception):
    """Raised by a TTS engine on model/provider failure, invalid input, or timeout."""


@dataclass(frozen=True, slots=True)
class AudioChunk:
    """One mono signed 16-bit little-endian PCM audio chunk."""

    pcm: bytes
    sample_rate: int


@runtime_checkable
class TTSEngine(Protocol):
    """Async interface shared by local and cloud text-to-speech drivers."""

    sample_rate: int

    async def warmup(self) -> None:
        """Load the synthesis backend and set ``sample_rate`` before serving calls."""
        ...

    def synthesize_stream(self, text: str, voice: Voice) -> AsyncIterator[AudioChunk]:
        """Synthesize one speakable agent chunk of at most ``MAX_SPEAKABLE_CHARS``.

        Yield audio as soon as it exists; the first yield marks time-to-first-audio.
        Empty, whitespace-only, and unpronounceable text yields nothing. Longer text
        or an unknown voice raises ``TTSError``. Cancellation or stopping iteration
        must stop synthesis promptly and leave the engine reusable.

        Every yielded chunk is mono PCM16 little-endian; implementations convert
        other model formats internally and report the actual output sample rate.
        """
        ...

    async def close(self) -> None:
        """Release backend resources without blocking the event loop."""
        ...


def create_tts_engine(settings: Settings) -> TTSEngine:
    """Create the selected driver without importing local GPU dependencies eagerly."""
    if settings.tts_provider == "voicetut":
        from app.pipeline.tts.voicetut import VoiceTutTTS

        return VoiceTutTTS(settings)

    if settings.tts_provider == "cloud":
        from app.pipeline.tts.cloud import CloudTTS

        return CloudTTS(settings)

    raise ValueError(f"Unsupported tts_provider: {settings.tts_provider!r}")
