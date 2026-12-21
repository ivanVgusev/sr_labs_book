"""Преобразования WAV для извлечения эмбеддингов: шум с заданным SNR и RIR.

Выбор файлов и смещения уже закреплён в manifest. Генератор make_views
создаёт варианты одной записи по очереди, не сохраняя весь noisy-корпус.
"""

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

from project import file_hash


def check_audio(audio, minimum_rms):
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim != 1 or audio.size < 2 or not np.isfinite(audio).all():
        raise ValueError('Требуется непустое конечное mono-аудио')
    if np.sqrt(np.mean(audio ** 2)) < minimum_rms:
        raise ValueError('Аудио слишком тихое для устойчивой аугментации')
    return audio


def add_noise(audio, noise, snr_db, minimum_rms=1e-6):
    """Смешать равные по длине signal/noise, сохраняя SNR при защите от клиппинга."""
    audio = check_audio(audio, minimum_rms)
    noise = check_audio(noise, minimum_rms)
    if audio.shape != noise.shape or not np.isfinite(snr_db):
        raise ValueError('Длины signal/noise должны совпадать, SNR должен быть конечным')
    noise_scale = np.sqrt(np.mean(audio ** 2) / np.mean(noise ** 2) * 10. ** (-snr_db / 10.))
    scaled_noise = noise * noise_scale
    mixed = audio + scaled_noise
    # Общий коэффициент сохраняет SNR и предотвращает клиппинг
    gain = min(1., 0.999 / max(float(np.max(np.abs(mixed))), 1e-12))
    mixed *= gain
    actual_snr = 10. * np.log10(np.mean((gain * audio) ** 2) / np.mean((gain * scaled_noise) ** 2))
    if not np.isfinite(mixed).all():
        raise ValueError('Аугментация создала NaN/Inf')
    return mixed.astype(np.float32), {'snr_db': float(actual_snr), 'gain': gain}


def reverberate(audio, rir, minimum_rms=1e-6):
    """Применить импульсную характеристику комнаты с сохранением длины записи."""
    audio = check_audio(audio, minimum_rms)
    rir = check_audio(rir, minimum_rms)
    rir = rir / np.linalg.norm(rir)
    # Выравнивание по пику прямого пути сохраняет начало и длительность записи
    delay = int(np.argmax(np.abs(rir)))
    result = fftconvolve(audio, rir, mode='full')[delay:delay + len(audio)]
    result *= np.sqrt(np.mean(audio ** 2) / max(np.mean(result ** 2), 1e-24))
    result *= min(1., 0.999 / max(float(np.max(np.abs(result))), 1e-12))
    return check_audio(result, minimum_rms).astype(np.float32)


def read_audio(path, sample_rate, checksum):
    if file_hash(path) != checksum:
        raise ValueError(f'Исходный файл изменён: {path}')
    audio, actual_rate = sf.read(str(path), dtype='float64')
    if actual_rate != sample_rate or audio.ndim != 1:
        raise ValueError(f'Некорректные sample rate/каналы: {path}')
    return audio


def make_views(record, plan, config):
    """Выдать clean, noise по всем SNR и опциональные reverb-варианты одной записи."""
    rate = config['protocol']['sample_rate']
    minimum_rms = config['augmentation']['minimum_rms']
    audio = check_audio(read_audio(record['path'], rate, record['sha256']), minimum_rms)
    if len(audio) != record['samples']:
        raise ValueError('Длительность записи отличается от manifest')
    yield 'clean', audio.astype(np.float32), {}
    noise = check_audio(read_audio(plan['noise'], rate, plan['noise_sha256']), minimum_rms)
    # Короткий шум циклически повторяется до длины речи, в том числе для musan_split.
    indices = (np.arange(len(audio)) + plan['offset']) % len(noise)
    noise = noise[indices]
    for snr in config['augmentation']['snr_db']:
        mixed, metadata = add_noise(audio, noise, snr, minimum_rms)
        if abs(metadata['snr_db'] - snr) > config['augmentation']['snr_tolerance_db']:
            raise ValueError('Фактический SNR отличается от заданного')
        yield f'noise_{snr:g}', mixed, metadata
    if config['augmentation']['reverb']:
        rir = read_audio(plan['rir'], rate, plan['rir_sha256'])
        reverberated = reverberate(audio, rir, minimum_rms)
        yield 'reverb', reverberated, {}
        if config['augmentation']['combined_reverb_noise']:
            for snr in config['augmentation']['snr_db']:
                mixed, metadata = add_noise(reverberated, noise, snr, minimum_rms)
                yield f'reverb_noise_{snr:g}', mixed, metadata


def save_audio(path, audio, sample_rate):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f'Аудиофайл уже существует: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), check_audio(audio, 0), sample_rate, subtype='FLOAT')
