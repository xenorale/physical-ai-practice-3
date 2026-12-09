# Практика 3. Behavior Cloning для Franka Panda

Робот в MuJoCo поднимает куб и переносит его в цель. Модель получает кадр 84×84 с камеры на захвате и выдаёт 7 команд суставам и одну команду захвату.

Сбор демонстраций, обучение и проверка проходили локально на Windows 11. Для обучения bc_1k использовалась RTX 5060 Ti. Набор train_10k, веса bc_10k и её логи взяты из архива курса. Обе BC-модели и опорная политика запускались в одном симуляторе на одинаковых стартовых позициях.

## Результаты

| Модель | Выполнено | Доля успехов |
|---|---:|---:|
| bc_1k | 40 из 50 | 80% |
| bc_10k | 47 из 50 | 94% |
| Опорная политика | 49 из 50 | 98% |

См. [отчёт](REPORT.md), [графики MSE](results/loss.png) и [исходные результаты](results/summary.json). Отдельно описаны [сложности локального запуска и проверка со сменой цвета](CHECKS.md).

![Пять кадров и команды из демонстрационного эпизода](results/demo.png)

## Локальный запуск

Python 3.13 и PowerShell. Две первые команды создают окружение и устанавливают PyTorch с CUDA 12.8 для NVIDIA. Для запуска на CPU пропустите вторую команду.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python -m pip install -r requirements-local.txt
```

В [релизе](https://github.com/xenorale/physical-ai-practice-3/releases/tag/practice-3) есть submission.zip. Внутри код, отчёты, результаты и лучшие веса для запуска всех трёх политик.

Для повторного обучения, просмотра TensorBoard и проверки последних чекпоинтов распакуйте datasets.zip и models-and-logs.zip в корень проекта. Для запуска политик достаточно submission.zip.

```powershell
.\.venv\Scripts\python visualize_episode.py results/demo.npz
.\.venv\Scripts\python inference.py --checkpoint logs/bc_1k/checkpoints/best.pt --model bc --episodes 50 --seed 999 --csv results/bc_1k.csv
.\.venv\Scripts\python inference.py --checkpoint logs/bc_10k/checkpoints/best.pt --model bc --episodes 50 --seed 999 --csv results/bc_10k.csv
.\.venv\Scripts\python inference.py --checkpoint checkpoints/rl_expert.pt --model rl --episodes 50 --seed 999 --device cpu --csv results/rl_expert.csv
.\.venv\Scripts\python summarize.py --common-eval
.\.venv\Scripts\python -m tensorboard.main --logdir logs
```

### Собрать данные заново

Команды записи LeRobot используют новые каталоги. Для повторного запуска после распаковки архива задайте другие пути в аргументе --save_dir.

```powershell
.\.venv\Scripts\python teleop.py --save_dir dataset/manual
.\.venv\Scripts\python teleop.py --waypoints results/teleop_waypoints.json --save_dir dataset/manual_points
.\.venv\Scripts\python collect_data.py --checkpoint checkpoints/rl_expert.pt --num_episodes 5 --save_dir dataset/pilot --only_success --seed 41 --format lerobot
.\.venv\Scripts\python collect_data.py --checkpoint checkpoints/rl_expert.pt --num_episodes 1000 --save_dir dataset/train_1k --only_success --seed 42 --format lerobot
.\.venv\Scripts\python collect_data.py --checkpoint checkpoints/rl_expert.pt --num_episodes 200 --save_dir dataset/eval --only_success --seed 100 --format lerobot
```

### Повторить обучение bc_1k

--cache-video считывает кадры один раз перед обучением. Для этого запуска использовались [ImageNet-веса ResNet-18](https://download.pytorch.org/models/resnet18-f37072fd.pth). Путь к скачанному файлу указывается через --encoder-weights. Новое имя запуска сохраняет исходные логи отдельно.

```powershell
.\.venv\Scripts\python train_bc.py --train_dir dataset/train_1k --eval_dir dataset/eval --exp_name bc_1k_repeat --epochs 100 --batch_size 128 --lr 1e-4 --cache-video --encoder-weights resnet18-f37072fd.pth
```

Для тестов чтения LeRobot дополнительно нужны TorchCodec 0.10.0 и FFmpeg с динамическими библиотеками в PATH. Остальные тесты можно запустить сразу.

```powershell
.\.venv\Scripts\python -m pytest tests/test_train_step.py tests/test_inference_loop.py tests/test_rollout_diagnostics.py -q
```

Основа проекта и веса эксперта предоставлены курсом. Модель Panda взята из MuJoCo Menagerie (Apache 2.0). [Стартовый проект](https://sourcecraft.dev/practicum/ap-physiclaai-3), [архив курса](https://disk.yandex.ru/d/0mJcJ3Gsg9hiwQ), [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).
