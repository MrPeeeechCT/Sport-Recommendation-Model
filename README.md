# Sport Recommendation Model

Проект строит рекомендательную систему для подбора топ-3 видов спорта студенту.

Главная идея: модель не предсказывает конкретный `Sport` напрямую. Сначала она оценивает спортивные категории, затем сравнивает эти категории с каталогом спортов, применяет медицинский фильтр и только после этого выбирает топ-3 вида спорта.

Репозиторий подготовлен как публичный: виртуальные окружения, кеши, обученные модели и сгенерированные таблицы из `data/processed/` не должны попадать в git.

```text
student profile
  -> category scoring
  -> medical filter
  -> sports_catalog ranking
  -> top-3 sports
```

## 1. Таблицы и файлы

### `datasets/athlete_events.csv`

Это основной обучающий датасет текущей версии. Он содержит олимпийских спортсменов и используется для связи:

```text
sex + age + height + weight + bmi -> sport -> sport categories
```

Из него берутся поля:

| Поле в модели | Поле в Olympic dataset | Зачем нужно |
|---|---|---|
| `sex` | `Sex` | Демографический признак |
| `age` | `Age` | Возраст спортсмена |
| `height_cm` | `Height` | Рост |
| `weight_kg` | `Weight` | Вес |
| `bmi` | вычисляется | Индекс массы тела |
| `sport` | `Sport` | Вид спорта, через него подтягиваются категории |
| `sport_event` | `Event` | Уточнение дисциплины |
| `medal` | `Medal` | Дополнительный контекст, не основной target |
| `team` | `Team` | Команда/страна |
| `noc` | `NOC` | Код страны |

Важное ограничение: Olympic dataset не содержит физические тесты студентов вроде `push_up_count`, `run_1000m_sec`, `grip_strength`, `flexibility_cm`. Поэтому эти признаки не выдумываются как реальные данные.

### `datasets/sports_catalog.xlsx`

Это главный справочник спортов. В нем одна строка соответствует одному виду спорта.

Основные поля:

| Поле | Что хранит |
|---|---|
| `Sport` | Название спорта |
| `movement_type` | Тип движения: endurance, strength, speed_power, mixed и т.д. |
| `intensity_level` | Уровень интенсивности: low, medium, high |
| `body_load_focus` | Основная зона нагрузки: full_body, lower_body, upper_body и т.д. |
| `impact_level` | Ударная/суставная нагрузка |
| `activity_format` | Формат активности: individual, team, pair, group |
| `environment` | Среда: indoor, outdoor, water |
| `contact_level` | Уровень контакта: none, limited, full |
| `skill_complexity` | Сложность навыка |
| `forbidden_BRT` | Запрет при дыхательных ограничениях |
| `forbidden_HRT` | Запрет при сердечно-сосудистых ограничениях |
| `forbidden_KRT` | Запрет при ограничениях коленей/суставов |

Также в файле есть лист `recommendation_weights`. Он задает веса категорий при финальном ранжировании спортов.

### `prepare_olympic_training_table.py`

Это отдельный preprocessing-скрипт. Он отвечает только за парсинг сырых данных и подготовку корректной таблицы.

Он делает:

1. Читает сырой `athlete_events.csv`.
2. Берет нужные поля: `Sex`, `Age`, `Height`, `Weight`, `Sport`, `Event`, `Medal`, `Team`, `NOC`.
3. Приводит их к схеме проекта: `sex`, `age`, `height_cm`, `weight_kg`, `sport` и т.д.
4. Считает `bmi`.
5. Нормализует названия спорта, например `Soccer -> Football`.
6. Делает merge со `sports_catalog.xlsx`.
7. Подтягивает 8 целевых категорий спорта.
8. Создает флаги пригодности: `has_category_labels`, `usable_for_category_model` и другие.
9. Сохраняет готовую ML-таблицу.

После этого ML-код больше не знает про сырые Olympic-колонки вроде `Sex`, `Height`, `Weight`.

### `data/processed/olympic_model/olympic_training_table_full_schema.csv`

Это подготовленная обучающая таблица текущей версии. Она генерируется локально и игнорируется git, потому что это результат обработки данных.

Она создается скриптом `prepare_olympic_training_table.py` из двух источников:

```text
athlete_events.csv + sports_catalog.xlsx
```

Зачем она нужна:

- приводит Olympic dataset к единой схеме проекта;
- хранит все поля из ТЗ, даже если часть из них отсутствует в Olympic;
- содержит target-категории из `sports_catalog.xlsx`;
- показывает, какие строки можно использовать для обучения category model.

В таблице есть полная схема:

| Группа полей | Поля |
|---|---|
| Идентификаторы | `row_id`, `source_dataset`, `original_file`, `original_row_id`, `label_source`, `label_quality` |
| Демография | `sex`, `age` |
| Антропометрия | `height_cm`, `weight_kg`, `bmi`, `fat_percent` |
| Физические тесты | `standing_long_jump_cm`, `grip_strength`, `leg_strength`, `sit_up_count`, `push_up_count`, `shuttle_run_sec`, `flexibility_cm`, `run_1000m_sec`, `pull_up_count`, `short_run_50m_sec` |
| Дополнительные признаки | `squat_kg`, `bench_kg`, `deadlift_kg`, `powerlifting_total_kg`, `aerobic_capacity`, `vo2max`, `balance_score`, `agility_score`, `sprint_score` |
| Score-признаки | `endurance_score`, `strength_score`, `flexibility_score`, `speed_power_score`, `coordination_score` |
| Медицинские ограничения студента | `BRT`, `HRT`, `KRT` |
| Спорт и контекст | `sport`, `sport_event`, `medal`, `team`, `noc`, `country` |
| Целевые категории | `movement_type`, `intensity_level`, `body_load_focus`, `impact_level`, `activity_format`, `environment`, `contact_level`, `skill_complexity` |
| Медицинские запреты спорта | `forbidden_BRT`, `forbidden_HRT`, `forbidden_KRT` |
| Флаги пригодности | `has_real_sport_label`, `has_category_labels`, `has_physical_tests`, `has_anthropometry`, `usable_for_category_model`, `usable_for_sport_matching`, `usable_for_normalization` |

Физические тесты и медицинские ограничения сейчас чаще всего пустые, потому что их нет в Olympic dataset. Они оставлены в таблице специально, чтобы схема совпадала с будущей анкетой студента.

### `data/processed/olympic_model/olympic_unmatched_sports.csv`

Таблица со спортами из Olympic dataset, которые не нашлись в `sports_catalog.xlsx`. Это тоже генерируемый файл, он не хранится в git.

Она нужна, чтобы расширять каталог. Если спорт находится в `unmatched`, то для него нельзя подтянуть 8 категорий, а значит строка не может быть полноценным обучающим примером для category model.

### `train_olympic_sport_recommender_colab.py`

Основной ML-код текущей версии.

Он делает:

1. Читает уже готовую таблицу `olympic_training_table_full_schema.csv`.
2. Проверяет, что в ней есть корректные поля для ML.
3. Читает `sports_catalog.xlsx` для ranking и medical filter.
4. Обучает модели для 8 категорий.
5. Сохраняет model bundle.
6. Делает inference для студента.
7. Применяет medical filter.
8. Возвращает топ-3 спорта.

В этом файле больше нет парсинга `athlete_events.csv`, нормализации Olympic-колонок и merge с каталогом.

### `sport_recommender_schema.py`

Общий файл со схемой проекта.

Там хранятся списки колонок:

- `CATEGORY_COLUMNS`
- `PHYSICAL_TEST_COLUMNS`
- `SPECIALIZED_COLUMNS`
- `MEDICAL_COLUMNS`
- `FORBIDDEN_COLUMNS`
- `FULL_SCHEMA_COLUMNS`
- `MODEL_FEATURE_COLUMNS`

Он нужен, чтобы preprocessing и ML использовали одну и ту же схему и не расходились по названиям полей.

## 2. Текущая архитектура

### Общая схема

```text
Raw Olympic data + sports_catalog
  |
  v
prepare_olympic_training_table.py
  |
  v
Full-schema training table
  |
  v
train_olympic_sport_recommender_colab.py
  |
  v
Student input
  |
  v
Feature preparation
  |
  v
8 category models
  |
  v
Category probability scores
  |
  v
Heuristic correction from physical tests
  |
  v
Medical filter
  |
  v
Ranking over sports_catalog.xlsx
  |
  v
Top-3 recommended sports
```

### Почему модель предсказывает категории, а не спорт напрямую

Прямое предсказание `Sport` плохо подходит для этой задачи:

- спортов много;
- часть спортов редко встречается;
- студенту нужно рекомендовать несколько вариантов, а не один label;
- медицинский фильтр удобнее применять к категориям и каталогу;
- новый спорт можно добавить в `sports_catalog.xlsx` без полного переобучения модели.

Поэтому модель учится предсказывать не `Sport`, а 8 признаков спорта:

```text
movement_type
intensity_level
body_load_focus
impact_level
activity_format
environment
contact_level
skill_complexity
```

### Как создается обучающая выборка

Обучающая выборка создается не в ML-файле, а в `prepare_olympic_training_table.py`.

1. Из `athlete_events.csv` берутся `sex`, `age`, `height_cm`, `weight_kg`, `sport`.
2. Считается `bmi`.
3. `sport` нормализуется по синонимам: например, `Soccer -> Football`.
4. По `sport` делается merge с `sports_catalog.xlsx`.
5. Из каталога подтягиваются 8 категорий спорта.
6. Строка используется для обучения, если:

```text
has_category_labels == True
height_cm and weight_kg are not null
age is not null
```

В текущем подготовленном файле:

```text
Всего строк: 271116
Пригодно для обучения category model: 84778
```

### Как обучается модель

`train_olympic_sport_recommender_colab.py` читает уже подготовленную таблицу и обучает 8 отдельных multiclass-моделей:

```text
model_movement_type
model_intensity_level
model_body_load_focus
model_impact_level
model_activity_format
model_environment
model_contact_level
model_skill_complexity
```

Для каждой категории используется `RandomForestClassifier`.

Входные признаки:

- `sex`
- `age`
- `height_cm`
- `weight_kg`
- `bmi`
- физические тесты из полной схемы;
- score-признаки;
- `BRT`, `HRT`, `KRT`;
- missing-индикаторы для числовых признаков.

Так как Olympic dataset не содержит физические тесты, при обучении они в основном пустые. Но колонки остаются в схеме, чтобы на inference можно было передать реальные данные студента.

### Как учитываются отсутствующие поля

Отсутствующие признаки обрабатываются так:

1. В таблице они остаются `NaN`.
2. Для каждого числового признака создается флаг `*_missing`.
3. Внутри ML-pipeline `NaN` заменяется на `0`.
4. Модель видит не только значение, но и факт отсутствия значения.

Это лучше, чем заполнять физические тесты случайными или средними значениями и выдавать их за реальные.

### Как физические тесты влияют на рекомендацию

Поскольку Olympic dataset не учит настоящую связь:

```text
push-ups / run_1000m / flexibility / grip -> sport category
```

в текущей версии есть дополнительный heuristic-блок. Он считает мягкие score:

- `strength`
- `endurance`
- `speed_power`
- `flexibility`
- `coordination`

Финальный score категории складывается из двух частей:

```text
75% ML-score + 25% heuristic-score
```

Этот вес можно менять через параметр `model_weight`.

### Медицинский фильтр

У студента могут быть ограничения:

| Поле | Значение |
|---|---|
| `BRT` | respiratory limitation |
| `HRT` | heart/cardiovascular limitation |
| `KRT` | knee/joint limitation |

В каталоге у каждого спорта есть поля:

```text
forbidden_BRT
forbidden_HRT
forbidden_KRT
```

Если у студента ограничение равно `1`, а спорт запрещен по соответствующему полю, спорт удаляется до ранжирования.

Пример:

```text
student.KRT == 1 and sport.forbidden_KRT == 1
-> спорт исключается
```

### Как выбирается топ-3

Для каждого спорта из каталога считается score:

```text
sport_score =
  P(movement_type = sport.movement_type) * weight_movement_type
+ P(intensity_level = sport.intensity_level) * weight_intensity_level
+ P(body_load_focus = sport.body_load_focus) * weight_body_load_focus
+ P(impact_level = sport.impact_level) * weight_impact_level
+ P(activity_format = sport.activity_format) * weight_activity_format
+ P(environment = sport.environment) * weight_environment
+ P(contact_level = sport.contact_level) * weight_contact_level
+ P(skill_complexity = sport.skill_complexity) * weight_skill_complexity
```

После этого виды спорта сортируются по `sport_score`, и система возвращает первые 3.

### Как запустить локально

Создать виртуальное окружение:

```bash
python -m venv .venv
source .venv/bin/activate
```

Установить зависимости из `requirements.txt`:

```bash
pip install -r requirements.txt
```

Проверить, что в проекте есть нужные файлы:

```text
datasets/athlete_events.csv
datasets/sports_catalog.xlsx
sport_recommender_schema.py
prepare_olympic_training_table.py
train_olympic_sport_recommender_colab.py
```

Сначала подготовить полную таблицу:

```bash
python prepare_olympic_training_table.py
```

После этого появятся:

```text
data/processed/olympic_model/olympic_training_table_full_schema.csv
data/processed/olympic_model/olympic_unmatched_sports.csv
```

Папка `data/processed/` добавлена в `.gitignore`, поэтому подготовленная таблица не будет случайно загружена в публичный репозиторий.

Затем обучить ML-модели на готовой таблице:

```bash
python train_olympic_sport_recommender_colab.py
```

После обучения появятся:

```text
data/processed/olympic_model/category_model_bundle.joblib
data/processed/olympic_model/model_metrics.csv
data/processed/olympic_model/demo_top3_recommendations.csv
```

Файл `category_model_bundle.joblib` тоже игнорируется git. Это обученная модель, ее нужно хранить как локальный артефакт или публиковать отдельно через release/storage, если понадобится.

Пример inference:

```python
from joblib import load
from train_olympic_sport_recommender_colab import rank_sports

bundle = load("data/processed/olympic_model/category_model_bundle.joblib")

student = {
    "sex": "M",
    "age": 20,
    "height_cm": 178,
    "weight_kg": 72,
    "standing_long_jump_cm": 230,
    "push_up_count": 35,
    "pull_up_count": 10,
    "short_run_50m_sec": 7.4,
    "run_1000m_sec": 260,
    "flexibility_cm": 12,
    "BRT": 0,
    "HRT": 0,
    "KRT": 0,
}

top3, category_scores = rank_sports(student, bundle, top_n=3)
top3
```

## 3. Roadmap и рекомендации

### Ближайшие улучшения

1. Расширить `sports_catalog.xlsx`.
   Сейчас часть олимпийских спортов находится в `olympic_unmatched_sports.csv`. Для них нужно вручную добавить категории. Это сразу увеличит число обучающих строк.

2. Добавить реальный fitness dataset.
   Текущая модель почти не учится на физтестах, потому что в Olympic их нет. Нужен датасет с `grip_strength`, `sit_up_count`, `standing_long_jump_cm`, `flexibility_cm`, `body_fat_percent`, беговыми тестами.

3. Разделить модель на два слоя.
   Первый слой: `anthropometry + demographics -> category scores`.
   Второй слой: `physical tests -> correction scores`.
   Так Olympic dataset и fitness dataset можно использовать вместе без грубого смешивания разных источников.

4. Улучшить medical logic.
   Сейчас фильтр жестко удаляет запрещенные виды спорта. Следующий шаг: добавить мягкий штраф для спортов с высокой интенсивностью, ударной нагрузкой или контактом, даже если они не запрещены полностью.

5. Добавить explainability.
   Для каждого спорта в топ-3 нужно выводить причину:
   `movement_type matched`, `low medical risk`, `good endurance match`, `high impact filtered out`.

6. Добавить validation profiles.
   Пока нет размеченных студентов, можно сделать экспертные тест-кейсы:
   - студент с `KRT=1` не должен получать Running;
   - студент с высокой выносливостью должен получать endurance/mixed sports;
   - студент с `HRT=1` не должен получать high-intensity recommendations.

7. Калибровать вероятности.
   `RandomForestClassifier.predict_proba` полезен, но вероятности лучше откалибровать через `CalibratedClassifierCV`, чтобы score разных моделей были сопоставимее.

8. Следить за дисбалансом классов.
   В Olympic dataset много популярных спортов и мало редких. Нужно использовать class weights, undersampling/oversampling или ограничение доминирующих классов.


## 4. Полезные публичные датасеты

| Датасет | Ссылка | Чем полезен | Как использовать |
|---|---|---|---|
| Body Performance Data | https://www.kaggle.com/datasets/kukuroo3/body-performance-data | Один из самых полезных кандидатов для физтестов: возраст, пол, рост, вес, body fat, grip force, sit-ups, broad jump, flexibility-like test. | Использовать для обучения блока `physical_tests -> strength/endurance/speed_power/flexibility`. Спорта там нет, поэтому не использовать как прямой sport-label dataset. |
| UCI HAR Using Smartphones | https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones | Accelerometer/gyroscope для walking, stairs, sitting, standing, laying. | Полезен для будущей версии с mobile/wearable input и оценкой activity/intensity. |
| PAMAP2 Physical Activity Monitoring | https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring | Wearable-сенсоры и heart rate, активности включают running, cycling, Nordic walking, soccer. | Можно использовать для оценки `intensity_level`, `movement_type`, aerobic load и связи heart rate/activity. |
| WISDM Activity Prediction / Actitracker | https://www.cis.fordham.edu/wisdm/dataset.php | Данные accelerometer для walking, jogging, stairs, sitting, standing, lying. | Подходит для мобильного расширения проекта: распознавание активности и rough fitness profile из телефона. |
| NHANES | https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx | Антропометрия, health questionnaires, examination-поля. | Полезен для нормализации BMI/body measures и медицинских risk-факторов. Не использовать как sport-label dataset. |
| OpenPowerlifting | https://openpowerlifting.gitlab.io/opl-csv/bulk-csv.html | Большой специализированный силовой датасет: bodyweight, squat, bench, deadlift, total. | Добавлять как экспертно размеченный источник для `movement_type=strength`, `body_load_focus=full_body`, но балансировать, чтобы он не задавил Olympic. |
| FIFA 23 Complete Player Dataset | https://www.kaggle.com/datasets/stefanoleone992/fifa-23-complete-player-dataset | Футболисты: антропометрия, позиции, speed/stamina/strength/agility attributes. | Использовать для специализированного профиля `Football`: team, outdoor, high intensity, lower body, mixed. |
| 120 Years of Olympic History | https://www.kaggle.com/datasets/heesoo37/120-years-of-olympic-history-athletes-and-results | Текущий базовый источник: sex, age, height, weight, sport, event. | Оставить как основной источник связи антропометрии и sport category. |

Практический порядок подключения:

1. Body Performance Data.
2. Расширение `sports_catalog.xlsx` по `olympic_unmatched_sports.csv`.
3. OpenPowerlifting и FIFA как специализированные источники.
4. PAMAP2/WISDM/UCI HAR только если проект будет использовать данные телефона или фитнес-браслета.

## Текущее содержимое проекта

В публичном репозитории должны храниться только код, README, requirements и исходные справочные данные:

- `train_olympic_sport_recommender_colab.py`
- `prepare_olympic_training_table.py`
- `sport_recommender_schema.py`
- `README.md`
- `requirements.txt`
- `.gitignore`
- `datasets/athlete_events.csv`
- `datasets/sports_catalog.xlsx`

Не должны попадать в git:

- `.venv/`, `.venv312/`
- `__pycache__/`
- `.idea/`
- `data/processed/`
- `*.joblib`
- `*.pkl`
- `*.pickle`
