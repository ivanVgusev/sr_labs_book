# Speaker embedding enhancement

Адаптация опубликованной vMF-PL и исследование степенного семейства loss на VoxCeleb1. ResNetSE34V2-512 заморожена. Обучаются только одинаковые residual MLP с MSE, vMF-PL и alpha 0.25/0.5/0.75. Измеренных результатов на корпусе пока нет

## Окружение

Целевой сервер: Linux, GTX 1080 Ti, Python 3.10 или 3.11. Создайте отдельное окружение внутри этого проекта:

```bash
cd speaker-verification
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python check_environment.py --device cuda
python -m pytest tests -q
```

Для CPU установите ту же пару torch/torchaudio из CPU-индекса вместо cu126. AMP не используется. CUDA-драйвер должен поддерживать выбранный runtime. [Матрица PyTorch](https://dev-discuss.pytorch.org/t/cuda-toolkit-version-and-architecture-support-update-maxwell-and-pascal-architecture-support-removed-in-cuda-12-8-and-12-9-builds/3128) предупреждает об отсутствии Pascal в cu128/cu129 сборках 2.8; cu126 выбрана намеренно. [Команды установки](https://pytorch.org/get-started/previous-versions/)

## Быстрый замер времени

Из speaker-verification с активным .venv, готовый manifest не требуется:

```bash
python benchmark.py --device cuda --utterances 20 --batches 30 --seconds 120
```

Скрипт выбирает реальные полные WAV по всему dev/test, использует штатные аугментации и ResNet, измеряет чтение/хеши, GPU и запись временного mmap-кеша с flush/fsync. Печатает время каждой записи и оценку длительности извлечения всего корпуса. Прогрев модели не включается в устойчивую скорость. --seconds задаёт мягкий бюджет только измеряемого извлечения и проверяется между записями; подготовка, прогрев и замер MLP идут отдельно, жёсткого лимита всей команды нет

MLP измеряется с настоящими losses/AdamW на искусственных нормализованных парах. Оценка вычислительной части эпохи и серии не включает чтение обучающего кеша, DataLoader, Validation, checkpoint и финальную оценку. Это не прогноз общего срока. Оценка извлечения тоже приблизительная: выборка небольшая, ресурсы MUSAN/RIR берутся из ограниченного набора, скорость зависит от длительности WAV, текущей нагрузки и кеша ОС. Если одновременно работает подготовка корпуса или другой процесс на GPU, замер отражает эту нагрузку

Продакшен-кеш эмбеддингов и checkpoint не создаются; временные векторы удаляются после замера. Проверки выбранных WAV сохраняются в общем SQLite-кеше подготовки. Следующий настоящий этап запускается обычной командой по инструкции ниже

## Данные и конфигурация

Все параметры находятся в config.yaml. Пути dev/test/trials читаются из существующего common/voxceleb_paths.py; остальные пути относительно config.yaml. По умолчанию используются данные третьей лабораторной: ../data/musan_split и ../data/RIRS_NOISES/simulated_rirs. Также поддерживается исходный MUSAN: задайте paths.musan: ../data/musan. Аудио должно быть mono 16 kHz. Ничего автоматически не скачивается

Поддерживаются структуры MUSAN category/subset/file.wav и musan_split category/subset/source/chunk.wav. Вторую создаёт common.dataprep.split_musan. Для RIR WAV ищутся рекурсивно, включая вложенные каталоги комнат. После изменения пути к ресурсам нужен новый manifest и кеш; существующие артефакты не перезаписываются

Источники архивов и математическое обоснование приведены в MILESTONE_1.md. Для настоящего Test подтвердите источник обучения именно baseline_v2_ap.model и задайте resnet.source_training_verified: true. Код требует этот флаг перед финальной оценкой; разобраться с происхождением весов рекомендуется до полной серии. Это подтверждение не подменяется историей другой модели lab3

make_splits.py сначала проверяет ID, метки и структуру ресурсов без чтения аудио. Все строки официальных trials, включая точные повторы, обратные пары и положительные самопары, сохраняются в исходном порядке. Их количество отражается в quality_report.json, поле official_trial_summary. Содержимое WAV затем проверяется с выводом прогресса каждые 1000 файлов, по завершении этапа или после 10 секунд между сообщениями при переходе к следующему файлу. Отдельная запись может проверяться дольше

Проверка каждого WAV сохраняется в data/splits/audio_checks.sqlite3 (точный каталог определяется родителем paths.splits). После прерывания или ошибки повторите python make_splits.py без дополнительных флагов: неизменённые WAV берутся из кеша, изменённые проверяются заново. Исходный неудачный проход до появления этой функции восстановить нельзя. Кеш является служебным файлом, в Git не включается

Одинаковые WAV внутри одной выборки не останавливают подготовку и не удаляются: статистика и примеры сохраняются в quality_report.json, duplicate_audio. Одинаковое содержимое с разными дикторами внутри split отмечается как speaker_conflicts. Одинаковые ресурсы MUSAN/RIR объединяются в группы для разделения и отражаются в duplicate_resources. Утечки ID, дикторов или содержимого речи между Train/Validation/Test остаются ошибкой; проверки читаемости, mono 16 kHz, конечности и достаточной энергии аудио нужны для расчёта эмбеддингов и SNR

Train/Validation разделяются по дикторам dev (10% в Validation, seed 42); официальные test-пары остаются неизменными. MUSAN/RIR разделяются по группам исходных файлов 80/10/10; копии одинакового содержимого объединяются в одну группу. Все фрагменты одной записи musan_split попадают в одну выборку; доли считаются по исходным записям. Сохраняются SHA256, идентификаторы источников и параметры каждого искажения. Качество данных проверяется до записи manifest. Аугментации создаются потоково при извлечении: сохранение всех noisy WAV не требуется. data/noisy оставлена для явного экспорта через augmentation.save_audio

```bash
python make_splits.py
python extract_embeddings.py --split train --device cuda
python extract_embeddings.py --split validation --device cuda
python train.py --experiment vox1-alpha-v1 --loss mse --seed 42
```

Сначала выполните короткий запуск с отдельными config и experiment: задайте epochs=1. После его проверки создайте окончательный config до начала общего эксперимента. Короткий запуск использует настоящие training/validation данные, не Test. Тесты pipeline используют искусственное аудио только во временных каталогах

```bash
python train.py --experiment vox1-alpha-v1
```

Команда последовательно обучает пять MLP по трём seeds. Уже существующий запуск защищён от перезаписи. Если первый seed был запущен отдельно, для продолжения общей серии используйте --resume: завершённые запуски будут пропущены

```bash
python train.py --experiment vox1-alpha-v1 --resume
python extract_embeddings.py --split train --resume
```

Прерывание сохраняет последний завершённый epoch; повторяется только незавершённая эпоха. В checkpoints/<experiment>/<loss>_seed<seed>/ находятся best.pt, last.pt, config.json, environment.json, history.json и status.json. Новые конфигурации требуют нового experiment. Изменение кода или extraction-конфигурации требует нового кеша и эксперимента; старые данные не удаляются

## Оценка

После завершения обучения всех seeds:

```bash
python extract_embeddings.py --split test --device cuda
python evaluate.py --experiment vox1-alpha-v1
python -m jupyterlab results.ipynb
```

В ноутбуке укажите EXPERIMENT. Он загружает ResNet и Test, получает или использует кеш, загружает checkpoint через общую оценку и строит таблицы и графики. Обучения в ноутбуке нет. Повторный запуск использует сохранённую совместимую оценку. Файлы summary.csv, individual.csv и evaluation.json находятся в results/<experiment>/

EER измеряется в долях, в таблицах выводится в процентах. Класс 1=same. Интерполяция ROC учитывает одинаковые scores. Clean-Noisy всегда использует clean слева и degraded справа исходного trial. Реверберация выделена в отдельное условие; по умолчанию reverb+noise выключено. Early stopping использует среднее validation EER по четырём noise-only SNR; clean EER тоже сохраняется

Mean и sample std отражают три training seeds, не доверительный интервал по популяции дикторов. Bootstrap с учётом зависимых пар не реализован; небольшие изменения EER сами по себе не доказывают улучшение

## Структура и допущения

- make_splits.py, augmentation.py: проверка данных, manifest, шум и RIR
- extract_embeddings.py, dataset.py: замороженная ResNet, возобновляемый mmap-кеш и clean/degraded пары
- model.py, losses.py: три pre-norm residual-блока 512/1024/512 и функции потерь
- train.py, evaluate.py: обучение, checkpoint, общие trials, ROC/EER/AUC и таблицы
- project.py, check_environment.py: общая конфигурация, хеши, воспроизводимость и проверка сервера
- results.ipynb: финальный анализ; tests/: автоматические проверки

Вход и выход MLP нормализованы. Порядок блока LN -> Linear -> SiLU -> Linear -> residual выбран явно, поскольку статья раскрывает архитектуру неполностью. Используются полные utterances, не авторские короткие сегменты. Стандартная MSE усредняет координаты; alpha=1 соответствует 512*MSE+eps-1. Loss не масштабируется скрыто, lr одинаков. Log-loss является опубликованной аппроксимацией, не точным профилем vMF на всей сфере. Изменения корпуса, размерности, предобработки и обучения не позволяют заявлять точное воспроизведение статьи
