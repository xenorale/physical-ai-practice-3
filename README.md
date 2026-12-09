# Physical AI. Практика 3

Franka Panda должна поднять куб и донести его до цели. BC-модель управляет роботом по кадру 84×84 с камеры на захвате.

| Политика | Успешные попытки |
|---|---:|
| bc_1k | 40/50 (80%) |
| bc_10k | 47/50 (94%) |
| RL expert | 49/50 (98%) |

Сбор train_1k и eval, обучение bc_1k и прогоны выполнены локально на Windows. Для обучения использовалась RTX 5060 Ti. Набор train_10k и веса bc_10k взяты из архива курса.

- [Отчёт по практике](reports/practice.md)
- [Сложности и проверка со сменой цвета](reports/checks.md)
- [Исходы 150 попыток](results/rollout.csv)

## Как запустить

Из корня репозитория в PowerShell. Скрипт подготовит учебный проект в отдельной папке. Веса обеих BC-моделей лежат в results.

```powershell
.\scripts\setup.ps1
cd practice3
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-local.txt
.\.venv\Scripts\python inference.py --checkpoint ../results/bc_1k.pt --model bc --episodes 50 --seed 999
.\.venv\Scripts\python inference.py --checkpoint ../results/bc_10k.pt --model bc --episodes 50 --seed 999
.\.venv\Scripts\python inference.py --checkpoint checkpoints/rl_expert.pt --model rl --episodes 50 --seed 999 --device cpu
```

Стартовая среда и эксперт предоставлены курсом. [Проект курса](https://sourcecraft.dev/practicum/ap-physiclaai-3), [архив курса](https://disk.yandex.ru/d/0mJcJ3Gsg9hiwQ).
