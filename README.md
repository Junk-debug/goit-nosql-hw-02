# Семантичний пошук по наукових статтях (Pinecone + SPECTER2)

Домашнє завдання 2 з курсу NoSQL: 10 000 статей arXiv, ембеддинги `allenai/specter2_base`, три індекси в Pinecone, семантичний пошук, порівняння метрик, chunking і гібридний пошук.

## Структура

- `scripts/01_prepare_data.py` — вибірка 10 000 статей із датасету arXiv
- `scripts/02_embed.py` — ембеддинги
- `scripts/03_load_to_pinecone.py` — індекс `arxiv-papers`
- `scripts/04_search.py` — пошук, фільтри, порівняння метрик
- `scripts/05_chunking.py` — індекси `arxiv-chunks-fixed` і `arxiv-chunks-semantic`
- `scripts/06_hybrid_search.py` — BM25 + вектори + RRF (додаткова частина)

## Запуск

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

echo "PINECONE_API_KEY=..." > .env

kaggle datasets download -d Cornell-University/arxiv -p data
# розпаковувати архів не обов'язково

for s in scripts/0*.py; do python "$s"; done
```

Примітки щодо оточення:

- Запускалося на Python 3.12, macOS (Apple Silicon, MPS). Усі версії з умови встановилися без змін; додано лише обмеження `transformers<5`, бо `sentence-transformers==3.0.1` вийшов задовго до гілки 5.x.
- `01_prepare_data.py` читає `arxiv-metadata-oai-snapshot.json`, а якщо його немає — той самий файл прямо з `data/arxiv.zip` (щоб не розпаковувати близько 5 ГБ заради перших 10 000 рядків). Решта логіки скрипта з умови.
- За корпоративним проксі з підміною TLS-сертифікатів треба задати `SSL_CERT_FILE` і `REQUESTS_CA_BUNDLE`. Скрипти передають `SSL_CERT_FILE` у клієнт Pinecone; без цієї змінної поведінка стандартна.

## Частина 1. Дані та вибір інструментів

### Вивід `01_prepare_data.py`

```text
Завантажено статей: 10000

Розподіл за категоріями (топ-10):
category
astro-ph              1838
hep-th                 680
hep-ph                 671
quant-ph               564
gr-qc                  350
cond-mat.mes-hall      307
cond-mat.str-el        292
cond-mat.mtrl-sci      291
cond-mat.stat-mech     271
math.AG                209
Name: count, dtype: int64

Розподіл за роками:
year
2007    10000
Name: count, dtype: int64

Приклад запису:
{'id': '0704.0001', 'title': 'Calculation of prompt diphoton production cross sections at Tevatron and   LHC energies', 'abstract': 'A fully differential calculation in perturbative quantum chromodynamics is presented for the production of massive photon pairs at hadron colliders. All next-to-leading order perturbative contributions from quark-antiquark, gluon-(anti)quark, and gluon-gluon subprocesses are included, as well as all-orders resummation of initial-state gluon radiation valid at next-to-next-to-leading logarithmic accuracy. The region of phase space is specified in which the calculation is most reliable. Good agreement is demonstrated with data from the Fermilab Tevatron, and predictions are made for more detailed tests with CDF and DO data. Predictions are shown for distributions of diphoton pairs produced at the energy of the Large Hadron Collider (LHC). Distributions of the diphoton pairs from the decay of a Higgs boson are contrasted with those produced from QCD processes at the LHC, showing that enhanced sensitivity to the signal can be obtained with judicious selection of events.', 'authors': 'Balázs C., Berger E. L., Nadolsky P. M., Yuan C. -P.', 'year': 2007, 'category': 'hep-ph'}

Збережено в data/arxiv_subset.parquet
```

Важливе спостереження: перші 10 000 записів знімка — це статті з ідентифікаторами `0704.*`–`0706.*`, тобто **всі за 2007 рік**, переважно фізика й математика (`cs.*` — 490 статей, `cs.LG` — лише 10, `cs.CV` — 9). Це сильно впливає на результати частин 3–5.

### 1. Pinecone, Qdrant і Chroma

**Розгортання.** Pinecone — повністю керований хмарний сервіс: серверами, шардуванням і оновленнями займається провайдер, а власноруч розгорнути його як звичайну базу не можна (є локальний емулятор для тестів і корпоративні варіанти). Qdrant — окремий сервер на Rust, який можна запустити у Docker на своїй машині, у кластері або взяти як Qdrant Cloud. Chroma найпростіша: працює вбудованою бібліотекою прямо в Python-процесі, є також клієнт-серверний режим і Chroma Cloud.

**Ліцензія.** Pinecone — пропрієтарний продукт. Qdrant і Chroma мають відкритий код під Apache 2.0, тому дані можна тримати у власному контурі й не залежати від одного постачальника.

**Продуктивність.** Qdrant використовує HNSW із фільтрацією по payload під час обходу графа та квантизацію, тому добре тримає низьку затримку з фільтрами, але швидкість залежить від того, як я налаштую залізо й параметри. Pinecone масштабується без моєї участі, проте до кожного запиту додається мережева затримка, а на serverless перші запити до «холодного» індексу бувають повільнішими. Chroma зручна для десятків чи сотень тисяч векторів; для великих навантажень її зазвичай не беруть першою. Власних бенчмарків трьох баз я не робив, тому цифр не наводжу.

**Коли що обрати.** Pinecone — коли треба швидко запустити продакшн без DevOps і дані дозволено зберігати у хмарі. Qdrant — коли потрібні self-hosting, складні фільтри, контроль вартості або вимоги до приватності. Chroma — для прототипу, навчального проєкту чи локального RAG, де не хочеться піднімати жодного сервера.

### 2. Чому `specter2_base`, а не `all-MiniLM-L6-v2`

`all-MiniLM-L6-v2` — маленька універсальна модель (384 виміри, обрізає вхід після 256 токенів), навчена на загальних парах речень із вебу. SPECTER2 побудована на SciBERT, тобто знає наукову лексику, і донавчена на понад 6 млн трійок цитувань: стаття, яку цитують, має бути ближчою, ніж та, яку не цитують. Для пошуку по статтях це ближче до того, що мені потрібно. У нас медіанна довжина `title [SEP] abstract` — 161 токен, а максимум 643, тож ліміт 512 токенів зачіпає лише 20 статей; з лімітом 256 обрізалося б значно більше.

[Картка моделі](https://huggingface.co/allenai/specter2_base) каже, що це базова модель «to be used along with the adapters», і що на вхід їй дають назву з анотацією або короткий текстовий запит. База навчена на зв'язках цитування, а адаптери — для чотирьох форматів задач: Classification, Regression, Proximity (Retrieval) та Adhoc Search. Для загальних ембеддингів картка радить `allenai/specter2` (базу з proximity-адаптером).

Тут я йду за умовою і беру базову модель без адаптерів, тому треба розуміти два обмеження. По-перше, короткі запити найкраще кодувати адаптером `specter2_adhoc_query`, якого тут немає. По-друге, `sentence-transformers` для цієї моделі сам додає **mean pooling**, тоді як приклад у картці бере вектор токена `[CLS]`. Обидва рішення, ймовірно, знижують якість пошуку по коротких запитах; окремо я це не вимірював.

### 3. Що картка моделі каже про метрику

Прямої рекомендації щодо метрики схожості в картці `specter2_base` **немає**. Відомо, що перша SPECTER навчалася з triplet loss на L2-відстані (Cohan et al., 2020). Я нормалізую вектори до одиничної довжини, тому cosine, dot product і L2 дають однакове ранжування (доведення нижче), і обрав `cosine`.

Це важливо, бо метрика задається під час створення індексу Pinecone і потім не змінюється: щоб її поміняти, треба створити новий індекс і завантажити дані ще раз. На ненормалізованих векторах невдала метрика реально змінює видачу (див. експеримент у частині 3).

## Ембеддинги

### Вивід `02_embed.py`

```text
Batches: 100%|██████████| 157/157 [02:49<00:00,  1.08s/it]

Оброблено текстів: 10000
Розмірність ембеддингів: 768
Норма першого ембеддингу: 1.000000
Довжина в токенах: медіана 161, максимум 643
Текстів довших за 512 токенів (обрізаються): 20
Збережено в embeddings/embeddings.npy, форма (10000, 768)
```

### Чому для нормалізованих векторів cosine = dot product

Косинусна схожість: `cos(a, b) = (a · b) / (‖a‖ · ‖b‖)`. Якщо `‖a‖ = ‖b‖ = 1`, знаменник дорівнює 1, отже `cos(a, b) = a · b`. Нормалізація прибирає довжину вектора і лишає тільки напрямок, тому обидві формули рахують одне й те саме число. Практичний плюс: dot product дешевший, бо не треба рахувати норми під час запиту.

## Частина 2. Завантаження в Pinecone

Індекс: serverless, AWS `us-east-1`, 768 вимірів, `cosine`. Завантаження батчами по 200. `abstract` обрізається до 500 символів (довші 7519 анотацій із 10 000); повний текст беру з parquet за `arxiv_id`. Метадані одного вектора займають у середньому близько 680 байт, максимум 933 байти — далеко від ліміту 40 KB. ID мають вигляд `paper_<номер рядка>`, тому повторний запуск перезаписує ті самі вектори.

### Вивід `03_load_to_pinecone.py`

```text
Завантаження в Pinecone: 100%|██████████| 50/50 [00:39<00:00,  1.26it/s]

Створено індекс arxiv-papers
Розмірність: 768, метрика: cosine
Векторів в індексі arxiv-papers: 10000
```

## Частина 3. Пошук

### Вивід `04_search.py`

```text
================================================================================
1. Чистий семантичний пошук

Запит: 'teaching machines to recognize objects in pictures'
Фільтр: None
  1. [0.8288] Capturing knots in polymers
     cond-mat.soft, 2007, arXiv:0704.0379
     This paper visualizes a knot reduction algorithm...
  2. [0.8263] Symbolic sensors : one solution to the numerical-symbolic interface
     physics.ins-det, 2007, arXiv:0704.3351
     This paper introduces the concept of symbolic sensor as an extension of the smart sensor one. Then, the links between the physical world and the symbolic one ar...
  3. [0.8256] The Mathematics
     math.HO, 2007, arXiv:0705.0113
     This is an essay that considering the knowledge structure and language of a different nature, attempts to build on an explanation of the object of study and cha...
  4. [0.8170] Modeling the field of laser welding melt pool by RBFNN
     physics.comp-ph, 2007, arXiv:0704.0611
     Efficient control of a laser welding process requires the reliable prediction of process behavior. A statistical method of field modeling, based on normalized R...
  5. [0.8146] Why should anyone care about computing with anyons?
     quant-ph, 2007, arXiv:0704.2241
     In this article we present a pedagogical introduction of the main ideas and recent advances in the area of topological quantum computation. We give an overview ...

================================================================================
2. Пошук з фільтрацією
Роки в корпусі: 2007-2007
Статей cs.LG у корпусі: 10

--- Приклад A: reinforcement learning, cs.LG, останні 5 років від сьогодні

Запит: 'reinforcement learning'
Фільтр: {'$and': [{'year': {'$gte': 2022}}, {'category': {'$eq': 'cs.LG'}}]}
  (нічого не знайдено)

--- Приклад A': останні 5 років відносно найновішої статті корпусу

Запит: 'reinforcement learning'
Фільтр: {'$and': [{'year': {'$gte': 2003}}, {'category': {'$eq': 'cs.LG'}}]}
  1. [0.7803] A neural network approach to ordinal regression
     cs.LG, 2007, arXiv:0704.1028
     Ordinal regression is an important type of learning, which has properties of both classification and regression. Here we describe a simple and effective approac...
  2. [0.7798] A Novel Model of Working Set Selection for SMO Decomposition Methods
     cs.LG, 2007, arXiv:0706.0585
     In the process of training Support Vector Machines (SVMs) by decomposition methods, working set selection is an important technique, and some exciting schemes w...
  3. [0.7682] Supervised Feature Selection via Dependence Estimation
     cs.LG, 2007, arXiv:0704.2668
     We introduce a framework for filtering features that employs the Hilbert-Schmidt Independence Criterion (HSIC) as a measure of dependence between the features a...
  4. [0.7647] Parametric Learning and Monte Carlo Optimization
     cs.LG, 2007, arXiv:0704.1274
     This paper uncovers and explores the close relationship between Monte Carlo Optimization of a parametrized integral (MCO), Parametric machine-Learning (PL), and...
  5. [0.7578] Statistical Mechanics of Nonlinear On-line Learning for Ensemble   Teachers
     cs.LG, 2007, arXiv:0705.2318
     We analyze the generalization performance of a student in a model composed of nonlinear perceptrons: a true teacher, ensemble teachers, and the student. We calc...

--- Приклад B: статті до 2015 року, будь-яка категорія

Запит: 'reinforcement learning'
Фільтр: {'year': {'$lt': 2015}}
  1. [0.8454] Multi-Agent Modeling Using Intelligent Agents in the Game of Lerpa
     cs.MA, 2007, arXiv:0706.0280
     Game theory has many limitations implicit in its application. By utilizing multiagent modeling, it is possible to solve a number of problems that are unsolvable...
  2. [0.8190] Introduction to Phase Transitions in Random Optimization Problems
     cond-mat.stat-mech, 2007, arXiv:0704.2536
     Notes of the lectures delivered in Les Houches during the Summer School on Complex Systems (July 2006)....
  3. [0.8103] Architecture for Pseudo Acausal Evolvable Embedded Systems
     cs.NE, 2007, arXiv:0704.0985
     Advances in semiconductor technology are contributing to the increasing complexity in the design of embedded systems. Architectures with novel techniques such a...
  4. [0.8017] Why only few are so successful ?
     physics.pop-ph, 2007, arXiv:0704.2139
     In many professons employees are rewarded according to their relative performance. Corresponding economy can be modeled by taking $N$ independent agents who gai...
  5. [0.8011] Opinion Dynamics and Sociophysics
     physics.soc-ph, 2007, arXiv:0705.0891
     No abstract given. Contents:   I. Definition and Introduction   II. Schelling Model   III. Opinion Dynamics   IV. Languages, Hierarchies and Football   V. Futur...

================================================================================
3. Порівняння метрик на локальних ембеддингах
Запит: 'teaching machines to recognize objects in pictures'

  cosine:
    1. 0.8294  [378] Capturing knots in polymers
    2. 0.8260  [3350] Symbolic sensors : one solution to the numerical-symbolic interface
    3. 0.8254  [4115] The Mathematics
    4. 0.8181  [610] Modeling the field of laser welding melt pool by RBFNN
    5. 0.8142  [3181] Python for Education: Computational Methods for Nonlinear Systems

  dot:
    1. 0.8294  [378] Capturing knots in polymers
    2. 0.8260  [3350] Symbolic sensors : one solution to the numerical-symbolic interface
    3. 0.8254  [4115] The Mathematics
    4. 0.8181  [610] Modeling the field of laser welding melt pool by RBFNN
    5. 0.8142  [3181] Python for Education: Computational Methods for Nonlinear Systems

  L2:
    1. 0.5842  [378] Capturing knots in polymers
    2. 0.5899  [3350] Symbolic sensors : one solution to the numerical-symbolic interface
    3. 0.5910  [4115] The Mathematics
    4. 0.6032  [610] Modeling the field of laser welding melt pool by RBFNN
    5. 0.6095  [3181] Python for Education: Computational Methods for Nonlinear Systems

  cosine == dot: True
  cosine == L2:  True

================================================================================
4. Той самий експеримент БЕЗ нормалізації (перші 2000 статей)
Норми векторів: min 13.10, max 19.62; норма запиту 19.46

  cosine:
    1. 0.8294  [378] Capturing knots in polymers
    2. 0.8181  [610] Modeling the field of laser welding melt pool by RBFNN
    3. 0.8100  [984] Architecture for Pseudo Acausal Evolvable Embedded Systems
    4. 0.8043  [1621] MATLAB codes for teaching quantum physics: Part 1
    5. 0.8025  [1762] Towards understanding of birds magnetoreceptor mechanism

  dot:
    1. 305.3822  [378] Capturing knots in polymers
    2. 299.2769  [285] Mathematics of thermoacoustic tomography
    3. 298.8603  [70] Pairwise comparisons of typological profiles (of languages)
    4. 292.0735  [984] Architecture for Pseudo Acausal Evolvable Embedded Systems
    5. 291.2501  [1308] Quantum State Transfer with Spin Chains

  L2:
    1. 11.2226  [378] Capturing knots in polymers
    2. 11.3502  [610] Modeling the field of laser welding melt pool by RBFNN
    3. 11.6025  [1621] MATLAB codes for teaching quantum physics: Part 1
    4. 11.7442  [984] Architecture for Pseudo Acausal Evolvable Embedded Systems
    5. 11.7992  [1762] Towards understanding of birds magnetoreceptor mechanism

  cosine == dot: False
  cosine == L2:  False
```

### Коментар до результатів

**Чистий семантичний пошук** за запитом про розпізнавання об'єктів на картинках спрацював слабко: вузли в полімерах, символьні сенсори, есе про математику. У корпусі взагалі немає фрази «object recognition», а статей `cs.CV` лише 9. Проте, наприклад, стаття про оцінку алгоритмів розпізнавання облич у топ-5 не потрапила, тож справа не тільки в корпусі, а й у моделі (базова без адаптера, mean pooling, короткий запит проти довгих документів). Усі score лежать у вузькому діапазоні 0.81–0.83, тобто модель слабко розрізняє кандидатів, і високе значення cosine саме по собі не означає релевантність.

**Фільтри.** «Останні 5 років» від сьогодні (з 2022) дають порожній результат, бо весь корпус за 2007 рік. Це коректна поведінка фільтра, а не помилка. Тому я додав варіант A′ відносно найновішого року корпусу: він фактично відбирає всі 10 статей `cs.LG`, і в топі опиняються статті про машинне навчання загалом (ordinal regression, SVM, відбір ознак), а не про reinforcement learning. Приклад B (до 2015 року) теж охоплює весь корпус, але без обмеження категорії, і на першому місці — стаття з `cs.MA` про гру Lerpa, єдина в корпусі, де згадується reinforcement learning. Отже, жорсткий фільтр за категорією відрізав найрелевантніший документ: фільтрувати варто лише тоді, коли обмеження справді входить у запит користувача.

**Pinecone проти локального пошуку.** Перші чотири статті збігаються, а п'ята ні: Pinecone повернув статтю про anyons (0.8146), локальний точний перебір — «Python for Education» (0.8142). Score теж відрізняються в третьому-четвертому знаку (0.8288 проти 0.8294). Pinecone шукає наближено, і за майже однакових score порядок у хвості топу може відрізнятися.

### 1. Чи збігаються топ-5 для cosine і dot product

Так, повністю, разом зі значеннями. Вектори мають норму 1, тому знаменник у формулі cosine дорівнює 1.

### 2. Чи відрізняється L2

Порядок той самий, відрізняються лише числа (чим менша відстань, тим краще). Для одиничних векторів `L2² = 2 − 2·cos`, тобто L2 — монотонно спадна функція від cosine. Перевірка на першому результаті: `√(2 − 2·0.8294) ≈ 0.584`, що збігається з виведеним 0.5842.

### 3. Що було б без нормалізації

Це показує блок 4 виводу (перші 2000 статей, норми від 13.10 до 19.62). Cosine сам ділить на норми, тому його результат не змінюється від нормалізації. Dot product почав залежати від довжини вектора: в топ-5 з'явилися статті, яких немає в cosine (наприклад, про термоакустичну томографію та квантові спінові ланцюжки). L2 тут дав той самий набір, що й cosine, але вже в іншому порядку. Отже, без нормалізації три метрики перестають бути взаємозамінними.

## Частина 4. Chunking

Параметри: fixed-size — 60 слів з перекриттям 10; semantic — цілі речення, доки не набереться 60 слів. Ембеддиться лише текст чанка, без назви: інакше спільна для всіх чанків назва згладжувала б різницю між стратегіями.

### Вивід `05_chunking.py`

```text
Завантаження arxiv-chunks-fixed: 100%|██████████| 2/2 [00:02<00:00,  1.20s/it]
Завантаження arxiv-chunks-semantic: 100%|██████████| 3/3 [00:02<00:00,  1.11it/s]

Обрано 30 статей з найдовшими анотаціями: 299-338 слів
Категорії: {'astro-ph': 27, 'cond-mat.stat-mech': 1, 'math.KT': 1, 'physics.geo-ph': 1}
arxiv-chunks-fixed: 190 чанків, слів у чанку: min 11, середнє 57.0, max 60
  починаються з малої літери чи розділового знака: 134; не закінчуються кінцем речення: 154
arxiv-chunks-semantic: 206 чанків, слів у чанку: min 15, середнє 44.8, max 126
  починаються з малої літери чи розділового знака: 0; не закінчуються кінцем речення: 0

Вплив overlap (fixed-size, чанк 60 слів):
  overlap= 0: 177 чанків, збережено 9228 слів (100% від 9228 слів оригіналу)
  overlap=10: 190 чанків, збережено 10828 слів (117% від 9228 слів оригіналу)
  overlap=20: 237 чанків, збережено 13368 слів (145% від 9228 слів оригіналу)
  overlap=30: 298 чанків, збережено 17268 слів (187% від 9228 слів оригіналу)

Приклад: The SN 1987A Link to Gamma-Ray Bursts
  fixed: кінець чанка 0: ...'y 8. A ramp in luminosity starting near day 10 indicates particles from the BJ hitting the'
  fixed: початок чанка 1: 'near day 10 indicates particles from the BJ hitting the PE, with the fastest particles tra'...
  semantic: кінець чанка 0: ...'an extra 8 d to hit the MS, and this was confirmed at 2e39 ergs/s in the optical at day 8.'
  semantic: початок чанка 1: 'A ramp in luminosity starting near day 10 indicates particles from the BJ hitting the PE, '...

Векторів в індексі arxiv-chunks-fixed: 190

Векторів в індексі arxiv-chunks-semantic: 206

Запит: 'dark matter and the formation of galaxies' -> arxiv-chunks-fixed
  1. [0.8227] Distribution of the very first PopIII stars and their relation to bright   z~6 q (чанк 0)
     We discuss the link between dark matter halos hosting the first PopIII stars and the rare, massive, halos that are generally considered to host bright quasars a...
  2. [0.8079] Distribution of the very first PopIII stars and their relation to bright   z~6 q (чанк 1)
     the seeds planted by the first intermediate massive black holes created in the universe. This question involves a dynamical range of 10^13 in mass and we addres...
  3. [0.8068] The Evolution of Dark Matter Halo Properties in Clusters, Filaments,   Sheets an (чанк 6)
     either begins to affect, or reverses, the properties of dark matter haloes....
  4. [0.8062] The VVDS type-1 AGN sample: The faint end of the luminosity function (чанк 5)
     objects. This result, already found in a number of X-ray selected samples of AGN, is consistent with a scenario of "AGN cosmic downsizing", in which the density...
  5. [0.8043] The Evolution of Dark Matter Halo Properties in Clusters, Filaments,   Sheets an (чанк 0)
     We use a series of N-body simulations of the LCDM cosmology to investigate the redshift evolution since z=1 of the properties and alignment with the large-scale...

Запит: 'dark matter and the formation of galaxies' -> arxiv-chunks-semantic
  1. [0.8339] Distribution of the very first PopIII stars and their relation to bright   z~6 q (чанк 0)
     We discuss the link between dark matter halos hosting the first PopIII stars and the rare, massive, halos that are generally considered to host bright quasars a...
  2. [0.8255] The Evolution of Dark Matter Halo Properties in Clusters, Filaments,   Sheets an (чанк 0)
     We use a series of N-body simulations of the LCDM cosmology to investigate the redshift evolution since z=1 of the properties and alignment with the large-scale...
  3. [0.8086] The VVDS type-1 AGN sample: The faint end of the luminosity function (чанк 6)
     This result, already found in a number of X-ray selected samples of AGN, is consistent with a scenario of "AGN cosmic downsizing", in which the density of more ...
  4. [0.8075] Distribution of the very first PopIII stars and their relation to bright   z~6 q (чанк 1)
     The main question that we intend to answer is whether the super-massive black holes powering these QSOs grew out from the seeds planted by the first intermediat...
  5. [0.8059] Dark matter in the Milky Way, II. the HI gas distribution as a tracer of   the g (чанк 6)
     The fact that the majority of the dark matter in the Milky Way for $R \la 40$ kpc can be successfully modeled by a self-gravitating isothermal disk raises the q...

Запит: 'quantum entanglement and information' -> arxiv-chunks-fixed
  1. [0.7802] An Imaging Survey for Extrasolar Planets around 45 Close, Young Stars   with SDI (чанк 6)
     out to a distance of 45 AU (further model assumptions discussed within)....
  2. [0.7669] The Evolution of Dark Matter Halo Properties in Clusters, Filaments,   Sheets an (чанк 6)
     either begins to affect, or reverses, the properties of dark matter haloes....
  3. [0.7660] High energy afterglows and flares from Gamma-Ray Burst by Inverse   Compton emis (чанк 6)
     around 100 MeV-GeV. Observations by Swift and GLAST then, can test the predicted simultaneity....
  4. [0.7657] Conjectures on exact solution of three - dimensional (3D) simple orthorhombic Is (чанк 0)
     We report the conjectures on the three-dimensional (3D) Ising model on simple orthorhombic lattices, together with the details of calculations for a putative ex...
  5. [0.7635] Geochemistry of U and Th and its Influence on the Origin and Evolution   of the  (чанк 5)
     explain some problems in the tectonics of Earth and evolution, bio-evolution, and planetary dynamics through U and Th geochemistry. We believe that a comprehens...

Запит: 'quantum entanglement and information' -> arxiv-chunks-semantic
  1. [0.7886] (Co)cyclic (co)homology of bialgebroids: An approach via (co)monads (чанк 6)
     In particular, we obtain explicit expressions for ordinary Hochschild and cyclic homology of a groupoid....
  2. [0.7728] Conjectures on exact solution of three - dimensional (3D) simple orthorhombic Is (чанк 1)
     Two conjectures, an additional rotation in the fourth curled-up dimension and the weight factors on the eigenvectors, are proposed to serve as a boundary condit...
  3. [0.7728] Conjectures on exact solution of three - dimensional (3D) simple orthorhombic Is (чанк 0)
     We report the conjectures on the three-dimensional (3D) Ising model on simple orthorhombic lattices, together with the details of calculations for a putative ex...
  4. [0.7682] Geochemistry of U and Th and its Influence on the Origin and Evolution   of the  (чанк 5)
     We believe that a comprehensive exploration on energy sources and their evolution is a good way to build bridges between different disciplines of science in ord...
  5. [0.7682] Distribution of the very first PopIII stars and their relation to bright   z~6 q (чанк 1)
     The main question that we intend to answer is whether the super-massive black holes powering these QSOs grew out from the seeds planted by the first intermediat...

Запит: 'numerical simulations compared with experimental measurements' -> arxiv-chunks-fixed
  1. [0.8430] Conjectures on exact solution of three - dimensional (3D) simple orthorhombic Is (чанк 5)
     the critical point are studied and the results obtained based on the conjectures are compared with those of the approximation methods and the experimental findi...
  2. [0.8408] An Imaging Survey for Extrasolar Planets around 45 Close, Young Stars   with SDI (чанк 6)
     out to a distance of 45 AU (further model assumptions discussed within)....
  3. [0.7991] Sensitivity of solar off-limb line profiles to electron density   stratification (чанк 5)
     by UVCS although only isotropic velocity distributions are employed. These density profiles also reproduce the other considered observables with good accuracy. ...
  4. [0.7970] A Systematic Study of the Final Masses of Gas Giant Planets (чанк 1)
     derive an analytical formula for surface density profile near the planetary orbit from considerations of the balance of force and the dynamical stability. Using...
  5. [0.7930] High energy afterglows and flares from Gamma-Ray Burst by Inverse   Compton emis (чанк 6)
     around 100 MeV-GeV. Observations by Swift and GLAST then, can test the predicted simultaneity....

Запит: 'numerical simulations compared with experimental measurements' -> arxiv-chunks-semantic
  1. [0.8329] Conjectures on exact solution of three - dimensional (3D) simple orthorhombic Is (чанк 6)
     The cooperative phenomena near the critical point are studied and the results obtained based on the conjectures are compared with those of the approximation met...
  2. [0.8124] Sensitivity of solar off-limb line profiles to electron density   stratification (чанк 5)
     The densities deduced from SOHO data result in O VI profiles whose widths and intensity ratio are relatively close to the values observed by UVCS although only ...
  3. [0.8106] Probing Inward Motions in Starless Cores Using The HCN J = 1-0 Hyperfine   Trans (чанк 4)
     Moreover the dV values obtained from different HCN hyperfine lines for each source are nearly similar. These may mean that most of starless cores are in similar...
  4. [0.8074] A Systematic Study of the Final Masses of Gas Giant Planets (чанк 1)
     We first derive an analytical formula for surface density profile near the planetary orbit from considerations of the balance of force and the dynamical stabili...
  5. [0.8025] Sensitivity of solar off-limb line profiles to electron density   stratification (чанк 3)
     The calculated total intensities of Ly-$\alpha$ and the O VI doublet depend to a lesser degree on the density stratification and are comparable to the observed ...
```

### 1. Яка стратегія дає більш осмислені чанки

Semantic. Кожен чанк починається і закінчується на межі речення, тому це завершена думка. Ціна — нерівномірна довжина: від 15 до 126 слів. 126 слів — це не помилка розбиття, а одне довге речення з переліком через крапку з комою; я свідомо не ріжу речення посередині (таких, довших за 60 слів, 4 з 339).

### 2. Чи є розрізані речення і як це впливає

Так, і майже всюди: 154 чанки fixed-size не закінчуються кінцем речення (при 160 внутрішніх межах між чанками). Наприклад, чанк обривається на «...particles from the BJ hitting the», а додаткового слова про те, куди вони влучають, у ньому вже немає. Ембеддинг такого уривка описує неповне твердження. Гірший випадок — короткі «хвости» наприкінці: «either begins to affect, or reverses, the properties of dark matter haloes» або «out to a distance of 45 AU (further model assumptions discussed within)». Другий із них опинився на 2-му місці за запитом про чисельні симуляції (0.8408) і на 1-му за запитом про квантову заплутаність, хоча сам по собі майже нічого не повідомляє.

За score semantic трохи вищий у двох запитах із трьох (0.8339 проти 0.8227 і 0.7886 проти 0.7802), а в третьому вищий fixed (0.8430 проти 0.8329). Різниця мала, тому мій висновок спирається насамперед на читабельність знайдених фрагментів, а не на числа. Запит про квантову заплутаність не має релевантних результатів в обох індексах: серед 30 найдовших анотацій 27 з астрофізики.

### 3. Вплив overlap

Для 30 анотацій (9228 слів): без перекриття — 177 чанків, з 10 словами — 190 (117% тексту зберігається), з 20 — 237 (145%), з 30 — 298 (187%). Покриття оригіналу повне в усіх варіантах. Перекриття не додає інформації, а дублює її на межах, щоб розрізане речення мало шанс цілком потрапити в сусідній чанк. При цьому ростуть кількість векторів, вартість і кількість майже однакових результатів у топі. Для цих даних 10 слів (приблизно 15% чанка) виглядають розумним компромісом.

## Частина 5. Гібридний пошук (додаткова)

### Вивід `06_hybrid_search.py`

```text
================================================================================
Запит: 'BERT fine-tuning'

  BM25:
    1. [6243] A New Measure of Fine Tuning
    2. [8389] The NMSSM Solution to the Fine-Tuning Problem, Precision Electroweak   Constraints an
    3. [6984] Fine-Tuning in Brane-antibrane Inflation
    4. [8717] Natural SUSY Dark Matter: A Window on the GUT Scale
    5. [3118] Stability and hierarchy problems in string inspired braneworld scenarios

  Векторний:
    1. [6406] Misere quotients for impartial games: Supplementary material
    2. [2535] Introduction to Phase Transitions in Random Optimization Problems
    3. [6795] Abstract Convexity and Cone-Vexing Abstractions
    4. [8935] The Compositions of the Differential Operations and Gateaux Directional   Derivative
    5. [4441] Experimental local realism tests without fair sampling assumption

  Гібридний RRF (k=60):
    1. 0.0164 [6243] A New Measure of Fine Tuning  (BM25 #1, вектор #-)
    2. 0.0164 [6406] Misere quotients for impartial games: Supplementary material  (BM25 #-, вектор #1)
    3. 0.0161 [2535] Introduction to Phase Transitions in Random Optimization Problems  (BM25 #-, вектор #2)
    4. 0.0161 [8389] The NMSSM Solution to the Fine-Tuning Problem, Precision Electroweak   Constraints an  (BM25 #2, вектор #-)
    5. 0.0159 [6795] Abstract Convexity and Cone-Vexing Abstractions  (BM25 #-, вектор #3)

  Гібридний RRF (k=1):
    1. 0.5000 [6243] A New Measure of Fine Tuning  (BM25 #1, вектор #-)
    2. 0.5000 [6406] Misere quotients for impartial games: Supplementary material  (BM25 #-, вектор #1)
    3. 0.3333 [2535] Introduction to Phase Transitions in Random Optimization Problems  (BM25 #-, вектор #2)
    4. 0.3333 [8389] The NMSSM Solution to the Fine-Tuning Problem, Precision Electroweak   Constraints an  (BM25 #2, вектор #-)
    5. 0.2500 [6795] Abstract Convexity and Cone-Vexing Abstractions  (BM25 #-, вектор #3)
================================================================================
Запит: 'Yann LeCun convolutional networks'

  BM25:
    1. [281] On Punctured Pragmatic Space-Time Codes in Block Fading Channel
    2. [1410] Trellis-Coded Quantization Based on Maximum-Hamming-Distance Binary   Codes
    3. [1848] Response of degree-correlated scale-free networks to stimuli
    4. [1143] Optimization in Gradient Networks
    5. [391] Simulation of Robustness against Lesions of Cortical Networks

  Векторний:
    1. [4213] Multilayer Perceptron with Functional Inputs: an Inverse Regression   Approach
    2. [4821] The Netsukuku network topology
    3. [8935] The Compositions of the Differential Operations and Gateaux Directional   Derivative
    4. [610] Modeling the field of laser welding melt pool by RBFNN
    5. [7372] Adaptive classification of temporal signals in fixed-weights recurrent   neural netwo

  Гібридний RRF (k=60):
    1. 0.0308 [1143] Optimization in Gradient Networks  (BM25 #4, вектор #6)
    2. 0.0164 [281] On Punctured Pragmatic Space-Time Codes in Block Fading Channel  (BM25 #1, вектор #-)
    3. 0.0164 [4213] Multilayer Perceptron with Functional Inputs: an Inverse Regression   Approach  (BM25 #-, вектор #1)
    4. 0.0161 [1410] Trellis-Coded Quantization Based on Maximum-Hamming-Distance Binary   Codes  (BM25 #2, вектор #-)
    5. 0.0161 [4821] The Netsukuku network topology  (BM25 #-, вектор #2)

  Гібридний RRF (k=1):
    1. 0.5000 [281] On Punctured Pragmatic Space-Time Codes in Block Fading Channel  (BM25 #1, вектор #-)
    2. 0.5000 [4213] Multilayer Perceptron with Functional Inputs: an Inverse Regression   Approach  (BM25 #-, вектор #1)
    3. 0.3429 [1143] Optimization in Gradient Networks  (BM25 #4, вектор #6)
    4. 0.3333 [1410] Trellis-Coded Quantization Based on Maximum-Hamming-Distance Binary   Codes  (BM25 #2, вектор #-)
    5. 0.3333 [4821] The Netsukuku network topology  (BM25 #-, вектор #2)
================================================================================
Запит: 'making computers understand human emotions from text'

  BM25:
    1. [3664] On the Development of Text Input Method - Lessons Learned
    2. [3661] An Automated Evaluation Metric for Chinese Text Entry
    3. [7897] Towards Understanding the Origin of Genetic Languages
    4. [7321] Detecting anchoring in financial markets
    5. [3710] Maximal C*-algebras of quotients and injective envelopes of C*-algebras

  Векторний:
    1. [4893] Opinion Dynamics and Sociophysics
    2. [3664] On the Development of Text Input Method - Lessons Learned
    3. [5681] Extracting the hierarchical organization of complex systems
    4. [1157] Novelty and Collective Attention
    5. [9981] Reaction Time of a Group of Physics Students

  Гібридний RRF (k=60):
    1. 0.0325 [3664] On the Development of Text Input Method - Lessons Learned  (BM25 #1, вектор #2)
    2. 0.0164 [4893] Opinion Dynamics and Sociophysics  (BM25 #-, вектор #1)
    3. 0.0161 [3661] An Automated Evaluation Metric for Chinese Text Entry  (BM25 #2, вектор #-)
    4. 0.0159 [5681] Extracting the hierarchical organization of complex systems  (BM25 #-, вектор #3)
    5. 0.0159 [7897] Towards Understanding the Origin of Genetic Languages  (BM25 #3, вектор #-)

  Гібридний RRF (k=1):
    1. 0.8333 [3664] On the Development of Text Input Method - Lessons Learned  (BM25 #1, вектор #2)
    2. 0.5000 [4893] Opinion Dynamics and Sociophysics  (BM25 #-, вектор #1)
    3. 0.3333 [3661] An Automated Evaluation Metric for Chinese Text Entry  (BM25 #2, вектор #-)
    4. 0.2500 [5681] Extracting the hierarchical organization of complex systems  (BM25 #-, вектор #3)
    5. 0.2500 [7897] Towards Understanding the Origin of Genetic Languages  (BM25 #3, вектор #-)
```

### Порівняння методів (перше місце та оцінка топ-5)

| Запит | BM25 | Векторний | Гібридний (k=60) |
|---|---|---|---|
| BERT fine-tuning | «A New Measure of Fine Tuning»: збіг слів, але це фізика | «Misere quotients…»: нерелевантно | чергування обох списків |
| Yann LeCun convolutional networks | згорткові **коди**, мережі | MLP, нейромережі — ближче за темою | «Optimization in Gradient Networks» |
| making computers understand human emotions from text | «Text Input Method»: про текст, не про емоції | «Opinion Dynamics and Sociophysics»: соціальна тема | «Text Input Method» |

**1. Який метод кращий.** Однозначного переможця немає, бо потрібних статей у корпусі 2007 року просто немає: BERT з'явився 2018-го, LeCun не згадується, слова emotion немає жодного разу. До того ж BM25 за умовою індексує лише назви й анотації, без авторів, тож пошук за іменем не міг спрацювати. BM25 передбачувано чіпляється за окремі слова (fine tuning, convolutional), а векторний пошук на запиті про нейромережі дав тематично ближчі результати.

**2. Документи, яких немає в топ-5 окремих методів.** У цих трьох запитах таких немає: «Optimization in Gradient Networks» виглядає несподівано першим, але має BM25 #4 і вектор #6, тобто в топ-5 BM25 він є. Загалом таке можливо: RRF сумує внески з обох списків, і документ із позиціями 6 та 6 отримує `2/66 ≈ 0.0303`, що більше за `1/61 ≈ 0.0164` у документа, який перший лише в одному списку.

**3. k=60 проти k=1.** При k=60 внески сусідніх позицій майже рівні, тому виграє присутність в обох списках: стаття про gradient networks перша (0.0308). При k=1 домінують перші місця (`1/2 = 0.5`), і та сама стаття опускається на третє. Мале k — довіряємо лідерам кожного методу, велике — згоді між методами.

## Частина 6. Аналіз і висновки

### 1. Семантичний пошук і пошук за ключовими словами

Семантичний пошук корисний, коли користувач описує ідею своїми словами й не знає термінів авторів. BM25 кращий для точних рядків: абревіатур, назв методів, формул, ідентифікаторів, імен (якщо поле з іменами проіндексоване). Мої результати показують і межу семантики: коли модель слабка для коротких запитів або в корпусі нема відповіді, вона все одно повертає п'ять результатів із високими score (0.8+), а BM25 принаймні чесно відсікає документи без жодного спільного слова. Правило, яке я для себе виніс: точний термін — ключові слова, перефразування — вектори, невідомий тип запиту в реальній системі — гібрид із RRF, і в будь-якому разі перевіряти видачу на власних запитах, а не довіряти значенню cosine.

### 2. Вплив розміру чанка

Чанк на 10–15 слів майже не несе контексту: займенники й посилання («this result», «the former») незрозумілі, а топ заповнюється уривками, схожими лише за кількома словами. Це видно навіть на «хвостах» fixed-size у моєму експерименті. Чанк на 500+ слів має протилежну проблему: один вектор усереднює кілька тем, тому конкретне питання «розмивається», а для SPECTER2 усе понад 512 токенів взагалі обрізається. Універсального оптимуму немає: для пошуку конкретного факту підходять коротші фрагменти (приблизно 50–150 слів), для пошуку схожих статей — уся анотація цілою. Анотації arXiv і так короткі, тому в цьому завданні chunking радше тренувальний; для PDF цілих статей він був би обов'язковим.

### 3. Індекс `euclidean` для нормалізованих векторів

Нехай `‖a‖ = ‖b‖ = 1`. Тоді

```text
‖a − b‖² = (a − b)·(a − b)
         = ‖a‖² + ‖b‖² − 2(a · b)
         = 1 + 1 − 2·cos(a, b)
         = 2 − 2·cos(a, b)
```

Звідси `‖a − b‖ = √(2 − 2·cos(a, b))`. Функція строго спадає зі зростанням cosine, тому найменша L2-відстань відповідає найбільшій косинусній схожості, і ранжування ідентичне. Зміниться лише інтерпретація score: для `euclidean` Pinecone повертає квадрат відстані, де менше значення означає ближчий результат, тому пороги, підібрані для cosine, треба перерахувати. Якби вектори **не** були нормалізовані, еквівалентність зникла б, що й показав експеримент у частині 3.

### 4. Обмеження Pinecone Starter і масштабування до 10 млн статей

В умові сказано про один індекс і 100 000 векторів, але на момент виконання в моєму акаунті без проблем створилися три serverless-індекси (10 000, 190 і 206 векторів). Наскільки я знаю, зараз Starter обмежує кількість індексів (кілька штук), сховище (близько 2 ГБ), місячні read/write units і регіон (AWS `us-east-1`); актуальні цифри треба перевіряти на сторінці тарифів. Самих обмежень у цій роботі я не досяг; незручність була лише одна — статистика індексу оновлюється із затримкою, тому після upsert скрипт чекає.

Для 10 млн статей самі вектори — це `10⁷ × 768 × 4 Б ≈ 30.7 ГБ`, плюс близько 7 ГБ метаданих (≈680 байт на запис), тобто безкоштовного тіру не вистачить. Мої заміри: кодування 10 000 текстів зайняло близько 2 хв 50 с на MPS, отже 10 млн — приблизно 47 годин на цьому ноутбуці; завантаження 10 000 векторів — 40 с, тобто близько 11 годин послідовно. Я б рахував ембеддинги на GPU кількома воркерами з чекпойнтами, завантажував паралельно або через import із об'єктного сховища, повні тексти тримав в окремій базі, а в індексі лишив тільки поля для фільтрації. Для економії варто розглянути меншу розмірність або квантизацію; за вимоги self-hosting — Qdrant із квантизацією та шардуванням.
