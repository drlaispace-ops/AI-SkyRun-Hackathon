# Послідовність запуску AI SkyRun

Що вже зроблено, що лишилось, і в якому порядку це робити.
Кожен крок закінчується перевіркою — не переходь далі, доки вона не пройшла.

---

## Стан на зараз

| Фаза | Статус | Перевірка |
|---|---|---|
| 0 Тулчейн | ✅ | `.venv`, `pytest` бачить тести |
| 1 Середовище (MDP) | ✅ | `tests/test_env.py`, `test_forest.py` |
| 2 Оракул (L*, feasibility) | ✅ | `tests/test_oracle.py` |
| 3 Еталонний Q-learning + shaping | ✅ | `tests/test_qlearning.py` |
| 3b APF + residual (контрприклад) | ✅ | `tests/test_apf.py` |
| 4 Візуалізатор V(s) | ✅ | `reports/04_value_surface.png`, `.gif`, `lab.html` |
| 5 Scoring-harness | ✅ | `python -m scoring.harness` |
| 6 Скаффолд для учнів | ✅ | `tests/test_scaffold.py` |
| 7 Webots-міст | ⚠️ частково | логіка в тестах; симулятора немає |
| 8 Пакування / M4 dry-run | ❌ | — |

**125 тестів зелені за ~11 с.** Навчання 3000 епізодів — 0.2 с.

---

## A. Локальна перевірка (5 хв, робиться зараз)

```bash
cd "AI SkyRun"
python3.11 -m venv .venv && source .venv/bin/activate
pip install -U pip && pip install -r requirements.txt

pytest                        # 1. 125 тестів мають бути зелені
python -m scoring.precompute  # 2. кеш L* + feasibility
python -m scoring.harness     # 3. табло на прихованих seed-ах
python -m viz.report          # 4. усі фігури + GIF
python -m apf.compare         # 5. APF vs residual vs Q-learning
```

Готово, коли: `pytest` зелений, у табло reference має `success 1.00`,
а random — `0.00`.

## B. Методичні матеріали (для команд)

Повинні бути в роздатці:
- `scaffold/README.md` — теорія RL
- `scaffold/GAMEPLAY_GUIDE.md` — діагностика, Tier 2–3 ідеї, чек-лист
- `scaffold/starter.ipynb` — три TODO для заповнення
- `scaffold/validate_team.py` — самоперевірка на PUBLIC_SEEDS

## B1. Демо-матеріали (за потреби, для організаторів)

```bash
python -m viz.training_film --seed 0   # плівка навчання (mp4 + gif)
python -m viz.export_runs              # навчити 10 карт -> runs.json
python -m viz.build_lab                # інтерактивна лабораторія
python -m viz.optimize_assets && python -m viz.build_artifact
open viz/field_scanner.html            # Tier 0, APF у браузері
```

---

## C. Що лишилось ДО події

> **Дивись також:** `ORGANIZERS_GUIDE.md` — 3-денна розписання змагання, рубрика журі, діагностика на дні подієї.

### C1. Дисципліна seed-ів · **обовʼязково, інваріант 5**

`HIDDEN_SEEDS` зараз лежить у `scoring/seeds.py`, який їде разом з китом до команд.

- [ ] Винести `HIDDEN_SEEDS` у файл, якого немає в роздатці (напр. `scoring/_hidden.py`,
      додати в `.gitignore` роздаткової гілки).
- [ ] Перегенерувати фінальні набори `PUBLIC_SEEDS` / `HIDDEN_SEEDS`.
- [ ] `python -m scoring.precompute` — перерахувати кеш.
- [ ] Вручну переглянути прихований набір на баланс складності (`L*` у межах 11.3–13.0).
- [ ] Перевірити, що `is_feasible` не викинув жодного seed-а (зараз їх нуль — див. нижче).

> Тест на неперетин наборів пройде **в обох випадках**, тож цей крок сам про себе не нагадає.

### C2. Webots (фаза 7)

Симулятора на цій машині немає, тому міст написаний **без жодного імпорту Webots**
і протестований окремо (`tests/test_bridge.py`, 118 тіків A→B).

- [ ] Встановити Webots на M4.
- [ ] Написати `.wbt` світ: ліс із того самого seed (`env.forest.make_forest`),
      квадрокоптер, сталa висота.
- [ ] Контролер: щотік викликає `webots.bridge.next_waypoint(Q, xy)`,
      віддає результат у ваш готовий PID.
- [ ] Перевірка: одна демо-політика долітає A→B на спільному seed.

Якщо Webots не встигаєте — **демо вже є**: `reports/flight_3d.gif` і 3D-сцена
в `viz/forest3d.py`. Це не блокер.

### C3. Пакування (фаза 8)

- [ ] **M4 dry-run end-to-end** за розділом A вище. Заміряти час.
- [ ] `pip freeze > requirements.lock` — **тільки після** успішного dry-run.
- [ ] Локальне дзеркало pip-пакетів (жодного `pip` з мережі під час події).
- [ ] Перевірити, що `node` є на M4 — інакше `tests/test_js_parity.py` просто
      пропуститься (skip), і розбіжність JS↔Python не буде спіймана.
- [ ] Прогнати `pytest` повністю на M4.

### C4. Матеріали події

- [ ] Рубрика журі (30%) — критерії з `scaffold/README.md` §8.
- [ ] Фінальне табло (70%) — `python -m scoring.harness` + CSV.
- [ ] Кікоф-лекція: `reports/03_reward_and_shaping.png`, `value_surface.gif`,
      `06_apf_vs_rl.png` (чому RL, а не APF).
- [ ] Tier 0 на перший вечір: `viz/field_scanner.html`.
- [ ] Роздатка командам: `scaffold/starter.ipynb` + `scaffold/README.md` + `env/`,
      `oracle/`, `viz/` — **без** `agent/qlearning.py` (це відповідь) і **без** hidden seeds.

---

## D. Що НЕ треба роздавати командам

| Файл | Чому |
|---|---|
| `agent/qlearning.py` | еталонне рішення — це відповідь на TODO у ноутбуці |
| `scoring/seeds.py` (з hidden) | інваріант 5 |
| `apf/` | читає координати дерев; спокуса зробити «half-RL» (§8.6 концепту) |
| `reports/` | містить розвʼязані карти й табло |

Мінімальна роздатка: `env/`, `oracle/`, `viz/` (без `report.py`), `scaffold/`,
`requirements.txt`.

---

## E. Три речі, що зламають подію, якщо їх не перевірити

1. **Розріджена винагорода.** Shaping увімкнено за замовчуванням у скаффолді
   (`USE_SHAPING = True`). Якщо хтось його вимкне «щоб чесніше» — команда не навчиться
   і згорить. Це не читерство, це частина кору.

2. **Setup-фрикція.** Заморожені версії + локальне дзеркало (C3). Без цього перша
   година події піде на `pip`.

3. **Розбіжність радіусів.** Будь-яка зміна `TREE_R`, `CELL`, `GRID_N` у
   `env/constants.py` **інвалідує `scoring/cache_Lstar.json`**. Після будь-якої такої
   зміни — обовʼязково `python -m scoring.precompute`, інакше `efficiency` рахується
   проти старого оракула.

---

## F. Відомі гострі кути (для організаторів)

**Самогубство майже раціональне.** При `γ = 0.99` нескінченне блукання коштує
`−1/(1−γ) = −100` — рівно стільки ж, скільки колізія. Розвʼязує нічию лише `+100`
за ціль. Якщо піднімете `max_steps` або знизите `γ` — переперевірте, що
`collision rate` лишився `0.00`.

**Жоден згенерований ліс не є непрохідним.** `TREE_R = CELL = 0.40`, а
`MIN_TREE_SEP = 0.85`, тож суцільну стіну сітка згенерувати не може. `is_feasible`
на згенерованих лісах завжди `True` (на рукотворному частоколі — коректно `False`).
Фільтр лишаємо: він нічого не коштує й ловить майбутні зміни констант.

**Seed 0 сходиться до `η = 0.857`** — трохи за межею порогу `1.15·L*`. Поріг
правильний: його долають 90% прихованих seed-ів, тому метрика розрізняє команди,
а не насичується.
