# Deep Learning FA — شبکهٔ عصبی از صفر

**شبکهٔ عصبی (MLP) از صفر با پایتون خالص: پس‌انتشار خطا، فعال‌سازهای
ReLU/tanh/sigmoid، بهینه‌ساز Adam، آموزش مینی‌بچ، بررسی عددی گرادیان و
منحنی زیان — روی داده‌های کاملاً مصنوعی و با رابط وب فارسی راست‌چین.**

*A neural network (MLP) from scratch in pure Python: backpropagation,
ReLU/tanh/sigmoid activations, the Adam optimizer, mini-batch training,
numerical gradient checking and loss curves — on clearly-labelled
synthetic data, with a Persian RTL web UI.*

[![CI](https://github.com/AtillaAiGroup/deep-learning-fa/actions/workflows/ci.yml/badge.svg)](https://github.com/AtillaAiGroup/deep-learning-fa/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![AtillAI](https://img.shields.io/badge/by-AtillAI-orange)](https://atillai.ir)

![Measured two-moons training run: learned decision surface with validation points, loss curves, and run readouts including the gradient check](docs/assets/results.svg)

![Architecture: the 2-16-2 MLP drawn in full, 82 parameters, ReLU hidden layer and softmax output](docs/assets/architecture.svg)

*Figures are generated from a real seeded run on the synthetic two-moons
demo (seed 42, validation accuracy 1.000) by
[`scripts/make_figures.py`](scripts/make_figures.py) — regenerate with
`pip install -e ".[figures]" && python scripts/make_figures.py`.*

---

## فارسی

### دامنهٔ صادقانهٔ این دمو

این مخزن یک **پیاده‌سازی آموزشی از صفر** است، نه سامانهٔ تولیدی:

- **بدون NumPy و بدون PyTorch** — فقط کتابخانهٔ استاندارد پایتون و
  حلقه‌های صریح. هدف، شفافیت آموزشی است، نه سرعت؛ روی دادهٔ بزرگ کند است.
- همهٔ داده‌ها **مصنوعی**‌اند و در کد تولید می‌شوند: دو ماه
  (two-moons)، چهار خوشهٔ XOR، و الگوهای ۸×۸ شبیه ارقام فارسی
  ۰۱۲۳۴۵۶۷۸۹ که از قالب‌های دستی با نویز ساخته می‌شوند. این الگوها
  **دست‌خط واقعی نیستند** و نباید به‌عنوان دیتاست واقعی ارقام معرفی شوند.
- همهٔ اعداد این README خروجی واقعی اجرای کد با بذر ثابت‌اند و با همان
  بذر دقیقاً تکرار می‌شوند؛ هیچ عددی ساختگی نیست.
- سامانه‌های تولیدی آتیلا با **PyTorch** ساخته می‌شوند:
  **[atillai.ir](https://atillai.ir)**

### چطور کار می‌کند؟

```text
دادهٔ مصنوعی ──► تقسیم آموزش/اعتبارسنجی (با بذر)
                     │
        MLP: ورودی ─► پنهان (ReLU/tanh/sigmoid) ─► softmax
                     │
        زیان cross-entropy ─► پس‌انتشار خطا ─► Adam / SGD (مینی‌بچ)
                     │
        تاریخچهٔ هر دوره: زیان و دقت آموزش + اعتبارسنجی (متن/JSON/SVG)
```

1. **فعال‌سازها** (`activations.py`): ReLU، tanh و sigmoid با مشتق‌های
   صریح؛ sigmoid برای ورودی‌های بزرگ از نظر عددی پایدار است.
2. **شبکه** (`nn.py`): MLP با مقداردهی He (برای ReLU) یا Xavier،
   خروجی softmax و زیان cross-entropy؛ گرادیان‌ها با پس‌انتشار دستی.
   وزن‌ها به‌صورت JSON خوانا ذخیره/بارگذاری می‌شوند.
3. **بهینه‌سازها** (`optimizer.py`): Adam با تصحیح بایاس
   (Kingma & Ba) و SGD با مومنتوم اختیاری.
4. **بررسی گرادیان** (`gradcheck.py`): گرادیان تحلیلی با مشتق عددی
   (تفاضل مرکزی) مقایسه می‌شود؛ خطای نسبی بیشینه باید زیر `1e-5` باشد.
5. **منحنی زیان** (`chart.py`): نمودار SVG بدون وابستگی (آموزش نارنجی،
   اعتبارسنجی آبی) و نسخهٔ متنی ASCII برای ترمینال.

### نصب و اجرا

پایتون ۳٫۱۰+ و **بدون هیچ وابستگی اجرایی**:

```bash
git clone https://github.com/AtillaAiGroup/deep-learning-fa.git
cd deep-learning-fa
pip install -e .          # دستور atillai-dl را نصب می‌کند
# یا بدون نصب:
PYTHONPATH=src python -m deep_learning_fa demo
```

### مثال (خروجی واقعی، بذر ۴۲)

```bash
atillai-dl demo
```

```text
Dataset: moons (SYNTHETIC, seed=42)
Architecture: 2x16x2 activation=relu optimizer=adam parameters=82
Samples: train=300 validation=100
Initial train loss: 0.9347
After 60 epochs: train loss=0.0692 train accuracy=0.980 | validation loss=0.0360 validation accuracy=1.000
...
Gradient check (tanh 2x5x2, 27 parameters): max relative error=8.942e-10 (PASS)
```

دو اجرای دیگر با همان بذر (اعداد واقعی همین کد):

```bash
atillai-dl train --dataset xor --epochs 80
# Initial train loss: 1.0894
# After 80 epochs: train loss=0.0014 train accuracy=1.000 | validation loss=0.0022 validation accuracy=1.000

atillai-dl train --dataset digits --hidden 32 --epochs 30
# Initial train loss: 2.5568
# After 30 epochs: train loss=0.0005 train accuracy=1.000 | validation loss=0.0035 validation accuracy=1.000
```

دقت کامل روی این داده‌های مصنوعیِ جداشدنی انتظار می‌رود و هیچ ادعایی
دربارهٔ دادهٔ واقعی نیست. اجرای `digits` در پایتون خالص حدود یک دقیقه
طول می‌کشد.

### دستورها

| دستور | کار |
|---|---|
| `atillai-dl demo` | دموی بذردار دو ماه + بررسی گرادیان (`--format json`) |
| `atillai-dl train --dataset moons\|xor\|digits` | آموزش با `--hidden/--epochs/--lr/--activation/--optimizer/--seed` |
| `atillai-dl train ... --save w.json --curve curve.svg --history-json h.json` | ذخیرهٔ وزن‌ها، منحنی SVG و تاریخچهٔ JSON |
| `atillai-dl gradcheck` | راستی‌آزمایی پس‌انتشار با گرادیان عددی |
| `atillai-dl evaluate w.json --dataset moons` | ارزیابی وزن‌های ذخیره‌شده روی بخش اعتبارسنجی |
| `atillai-dl serve` | رابط وب فارسی راست‌چین روی `http://127.0.0.1:8000` |

رابط وب فقط با `http.server` کتابخانهٔ استاندارد ساخته شده
(سفید/نارنجی، راست‌چین، بدون جاوااسکریپت): داده و ابرپارامترها را
انتخاب می‌کنید، آموزش در همان فرایند انجام می‌شود و معیارها + منحنی
زیان SVG نمایش داده می‌شود. `/api/train?dataset=xor&epochs=10` همان
اجرا را JSON برمی‌گرداند.

### استفاده به‌عنوان کتابخانه

```python
from deep_learning_fa import MLP, gradient_check, make_moons, train_test_split

X, y = make_moons(n_samples=400, noise=0.15, seed=42)   # SYNTHETIC
X_train, y_train, X_val, y_val = train_test_split(X, y, seed=42)

model = MLP([2, 16, 2], activation="relu", seed=42)
history = model.fit(X_train, y_train, X_val=X_val, y_val=y_val,
                    epochs=60, batch_size=32, lr=0.01, optimizer="adam", seed=42)
print(history.records[-1].val_accuracy)   # 1.0

check = gradient_check(MLP([2, 5, 2], activation="tanh", seed=42), X[:8], y[:8])
print(check.max_relative_error, check.passed)   # ~8.9e-10 True
```

نمونهٔ کامل در `examples/train_moons.py`.

### آزمون‌ها

```bash
pip install -e ".[dev]"
python -m pytest -q
```

۴۲ آزمون: مقادیر و مشتق فعال‌سازها، درستی گام Adam در برابر محاسبهٔ
دستی، بررسی گرادیان برای هر سه فعال‌ساز و شبکهٔ عمیق‌تر، کاهش زیان روی
دو ماه، تکرارپذیری با بذر، ذخیره/بارگذاری وزن‌ها، شکل و بذر داده‌های
مصنوعی، CLI و رابط وب.

### نسخهٔ تولیدی

این دمو اسکلت شفافِ ایده است. سامانه‌های تولیدی آتیلا — مدل‌های
یادگیری عمیق با PyTorch روی دادهٔ واقعی، آموزش روی GPU و استقرار —
در **[atillai.ir](https://atillai.ir)** ارائه می‌شوند.

---

## English

### Honest scope

This repository is an **educational from-scratch implementation**, not a
production system:

- **No NumPy, no PyTorch** — standard library only, explicit loops.
  The goal is teaching transparency, not speed; it is slow on large data.
- All data is **synthetic** and generated in code: two-moons, four XOR
  blobs, and 8x8 Persian-digit-*like* patterns (۰۱۲۳۴۵۶۷۸۹) built from
  hand-drawn templates with pixel-flip noise. Those patterns are **not
  real handwriting** and must never be presented as a real digit dataset.
- Every number in this README is real output from running the code with a
  fixed seed and reproduces exactly with that seed; nothing is invented.
- AtillAI's production systems use **PyTorch**:
  **[atillai.ir](https://atillai.ir)**

### How it works

1. **Activations** (`activations.py`): ReLU, tanh, sigmoid with explicit
   derivatives; the sigmoid is numerically stable for large inputs.
2. **Network** (`nn.py`): MLP with He (ReLU) or Xavier initialisation,
   softmax output, cross-entropy loss, hand-written backpropagation.
   Weights save/load as human-readable JSON.
3. **Optimizers** (`optimizer.py`): Adam with bias correction
   (Kingma & Ba) and SGD with optional momentum.
4. **Gradient checking** (`gradcheck.py`): analytic gradients vs central
   finite differences; max relative error must stay below `1e-5`.
5. **Loss curves** (`chart.py`): dependency-free SVG (train orange,
   validation blue) plus an ASCII version for the terminal.
6. **Data** (`data.py`): seeded synthetic generators and a seeded
   train/validation split. Same seed ⇒ bit-for-bit identical runs.

### Install and usage

Python 3.10+, **zero runtime dependencies**:

```bash
git clone https://github.com/AtillaAiGroup/deep-learning-fa.git
cd deep-learning-fa
pip install -e .          # installs the atillai-dl command
atillai-dl demo           # seeded two-moons run + gradient check
atillai-dl train --dataset digits --hidden 32 --epochs 30
atillai-dl train --dataset xor --epochs 80 --save w.json --curve curve.svg
atillai-dl gradcheck
atillai-dl evaluate w.json --dataset xor
atillai-dl serve          # RTL web UI on http://127.0.0.1:8000
```

Demo output (seed 42, real measured numbers):

```text
Dataset: moons (SYNTHETIC, seed=42)
Architecture: 2x16x2 activation=relu optimizer=adam parameters=82
Samples: train=300 validation=100
Initial train loss: 0.9347
After 60 epochs: train loss=0.0692 train accuracy=0.980 | validation loss=0.0360 validation accuracy=1.000
Gradient check (tanh 2x5x2, 27 parameters): max relative error=8.942e-10 (PASS)
```

Perfect accuracy on these separable synthetic sets is expected and says
nothing about real data. The `digits` run takes about a minute in pure
Python. The web UI is stdlib `http.server` only (white/orange, RTL, no
JavaScript); `/api/train?dataset=xor&epochs=10` returns JSON.

### Tests

```bash
pip install -e ".[dev]"
python -m pytest -q
```

42 tests covering activation values/derivatives, Adam step correctness
against hand computation, gradient checking for all three activations
and a deeper network, loss decreasing on two-moons, seed
reproducibility, weight save/load, synthetic-data shapes/seeds, the CLI
and the web UI.

### Production

This demo is the transparent skeleton of the idea. AtillAI's production
systems — PyTorch deep-learning models on real data, GPU training and
deployment — are at **[atillai.ir](https://atillai.ir)**.

## License

[MIT](LICENSE) © AtillAI (atillai.ir)
