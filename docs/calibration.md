# گزارش خطا، اصلاح و آموزش دوباره

## ۱. گزارش یک تلفظ غلط

```bash
pve report "رنگ دیوارها کرم است." کرم --reading kerem
```

```text
کرم: said korom, wanted kerem
layer: scorer — the reading was there and the context evidence chose another one
    -2.0  word
    -2.0  collocation
to do: keep it as a training example; more sentences of this sense are the real cure
override: {"word": "کرم", "reading": "kerem", "when": {"left": ["دیوارها"]}, "scope": "user", "source": "report"}
```

- کلمه را همان‌طور که نوشته شده بدهید، یا شمارهٔ آن در میان کلمه‌های گفته‌شده (از صفر).
- `--reading` تلفظ درست بدون اضافه است (نشانه‌ها در [pronunciation.md](pronunciation.md)). برای اضافه از `--ezafe` یا `--no-ezafe` استفاده کنید.

این دستور چیزی را عوض نمی‌کند؛ فقط ثبت می‌کند. برای اعمال:

```bash
pve report "رنگ دیوارها کرم است." کرم --reading kerem --accept
pve phones "رنگ دیوارها کرم است."      # r'ang-e divArh'A ker'em ?ast .
```

## ۲. لایهٔ خطا

| `layer` | یعنی | کار پیشنهادی موتور |
|---|---|---|
| `none` | همین حالا درست می‌گوید | هیچ |
| `normaliser` | لایهٔ متن کلمه را طور دیگری بریده یا باز کرده | اصلاح `pve/text` و افزودن آزمون |
| `marks` | اِعراب متن یا اصلاحی قبلی خوانش را قفل کرده | برداشتن آن |
| `missing reading` | واژگان این تلفظ را ندارد | افزودن به واژگان؛ تا آن زمان override |
| `lexicon` | خوانش هست ولی بسیار نادر شمرده شده | بررسی فراوانی |
| `scorer` | خوانش هست، بافت دیگری را برگزیده | نمونهٔ آموزشی و جمله‌های بیشتر |
| `ezafe` | کلمه درست، اضافه غلط | نمونهٔ آموزشی اضافه |
| `ezafe constraint` | دستور این اضافه را منع می‌کند | فهرست‌های `data/grammar.tsv` |

override ترمیم **همان مورد** است، نه درمان ریشه‌ای. برای همنگاره، موتور شرط می‌گذارد (بالا: فقط وقتی «دیوارها» در سمت چپ باشد)، تا بقیهٔ جمله‌ها دست‌نخورده بمانند. جملهٔ «یک کرم در باغچه بود.» پس از پذیرش همچنان `kerm` خوانده می‌شود. پس همان خطا در جمله‌ای دیگر ممکن است باقی بماند.

## ۳. محافظت از اصلاح‌ها

`--accept` پیش از ذخیره بررسی می‌کند که override جملهٔ خودش را درست کند و هیچ جملهٔ `golden.tsv` **همان پوشه** را نشکند. اگر بشکند، چیزی ذخیره نمی‌شود و فهرست جمله‌ها چاپ می‌شود. این بررسی آزمون‌های `tests/golden` مخزن را اجرا نمی‌کند.

پوشهٔ اصلاح‌ها `$PVE_CORRECTIONS` است (پیش‌فرض: `~/.local/share/pve/corrections`):

| فایل | محتوا |
|---|---|
| `cases.jsonl` | همهٔ گزارش‌ها با تشخیص |
| `overrides.jsonl` | اصلاح‌های پذیرفته‌شده |
| `golden.tsv` | یک سطر آزمون برای هر اصلاح پذیرفته |
| `examples.jsonl` | نمونه‌های آموزشی وزن‌دار |

**توجه:** این فایل‌ها متن جمله‌های گزارش‌شده را نگه می‌دارند. اگر متن کاربران حساس است، دسترسی و مدت نگه‌داری را خودتان تعیین کنید.

بررسی دوبارهٔ همهٔ سطرهای golden (مثلاً پس از ارتقا):

```python
from pathlib import Path
from pve.calibrate import Calibrator
from pve.compiler import Compiler

k = Calibrator(Compiler.load(), Path("corrections"))
d = k.report("رنگ دیوارها کرم است.", "کرم", "kerem")
print(d.layer, d.override)
print(k.accept(d))     # [] یعنی پذیرفته شد؛ وگرنه جمله‌هایی که می‌شکنند
print(k.check())       # سطرهای golden که دیگر برقرار نیستند
```

برچسبی که از **گفتار ضبط‌شده** آمده باشد (`source="speech"`) هرگز override نمی‌شود و فقط نمونهٔ آموزشی است، چون گوینده و بازشناس هر دو ممکن است خطا کنند.

## ۴. override دستی و دامنه‌ها

هر سطر یک JSON است؛ سطر خالی و سطر `#` نادیده گرفته می‌شود:

```json
{"word": "زرلیو", "reading": "zarlio", "pos": "PROPN", "scope": "user"}
{"word": "کشتی", "reading": "kaSti", "when": {"right": ["سوار"], "window": 3}, "scope": "global"}
{"phrase": "ملک الموت", "reading": "malak olmowt", "scope": "user"}
```

```python
from pve.compiler import Compiler

c = Compiler.load(overrides=["overrides.jsonl"])
print(c.phones(c.compile("زرلیو آمد.")))   # zarlio ?Amad.   (بدون override: zarliyo ?Amad.)
```

- ترتیب دامنه‌ها: `core` < `global` = `calibrated` < `project` < `user` < `doc` < `request`؛ بالاتر برنده است. درون یک دامنه، مدخل شرط‌دار بر بی‌شرط و سپس سطر بعدی بر قبلی غلبه می‌کند.
- شرط‌ها (`when`): `left`، `right`، `not_left`، `not_right`، `left_pos`، `right_pos`، `window`.
- مدخلِ یک‌کلمه‌ایِ بی‌شرط صورت‌های صرف‌شدهٔ همان کلمه را هم پوشش می‌دهد.
- دامنهٔ دارای شناسه (`project:x`، `doc:42`) فقط وقتی فعال است که نامش برده شود. برای فایل `overrides.jsonl` پوشهٔ اصلاح‌ها چهار راه هست:
  1. در خط فرمان: `--scope ID` (قابل تکرار) در `say`، `phones`، `explain` و `serve`.
  2. متغیر `PVE_SCOPES=project:a,doc:42`. اگر `--scope` داده شود، جای این متغیر را می‌گیرد.
  3. در درخواست HTTP: فیلد `scope` (یک شناسه یا فهرست) در `/synthesize`، `/stream` و `/analyze`.
  4. در Python: `scopes=` در `Engine.load`، `say` و `stream`.
- اگر فایل مدخلی داشته باشد که دامنه‌اش در سطح موتور نام برده نشده، موتور هنگام خواندن فایل هشدار می‌دهد، مثلاً:

```text
.../overrides.jsonl: 1 corrections count only when their scope is named (--scope, PVE_SCOPES, "scope" in a request): project:demo (1)
```

  چنین مدخلی تا وقتی دامنه‌اش نام برده نشود اثری ندارد.

## ۵. برازش دوباره و آموزش دوبارهٔ مدل

**دستورهای این بخش در این نسخه از مستندات اجرا نشده‌اند** (فقط `--help` آن‌ها). به دادهٔ خام نیاز دارند که در مخزن نیست: `$PVE_SCRATCH` با `data/work/homorich.pkl`، `data/work/label_fixes.jsonl`، `data/dicts` و `data/own`.

### scorerها و وزن‌ها

```bash
export PVE_SCRATCH=/path/to/scratch
nice -n 10 python tools/passes/refit.py --work DIR              # آموزش و مقایسه روی مجموعه‌های توسعه
nice -n 10 python tools/passes/refit.py --work DIR --install    # و نصب در src/pve/data
```

`DIR` نباید از قبل وجود داشته باشد. همه‌چیز روی یک رونوشت از کد اجرا می‌شود و مخزن فقط با `--install` و پس از موفقیت همهٔ مرحله‌ها تغییر می‌کند. خروجی‌ها: `scorers.npz`، `senses.npz`، `light_verbs.tsv`، `compounds.tsv`، `pairs.tsv`، `weights.json`. با `--from STAGE` از یک مرحله ادامه دهید.

برای افزودن نمونه‌های اصلاح‌شده به نمونه‌های آموزش (مرحلهٔ `refit.py` این کار را خودش نمی‌کند):

```bash
python tools/passes/prep.py --examples corrections/examples.jsonl --out DIR/prep
```

خود این دستور اجرا شده است؛ ادامهٔ آموزش با `refit.py --work DIR --from scorers` از روی کد نتیجه گرفته شده و آزموده نشده است.

پس از آموزش، فهرست خطاهای شناخته‌شده را بازنویسی و تغییرش را بازبینی کنید:

```bash
python tools/eval/run.py --known-failures
```

### مدل ساختاری

پس از تغییر واژگان، scorerها یا `weights.json`، با جدول‌های تازه (`--tables` خروجی `prep.py` است):

```bash
python tools/structure/product.py --name NAME --tables PASSES_PREP_DIR
```

مرحله‌ها: اصلاح برچسب، جدول‌ها، رمزگذار، ویژگی‌ها، آموزش، بسته‌بندی، calibration روی دادهٔ توسعه، گزارش گروهی و آزمون parity. ساختن رمزگذار به `torch` و `transformers` نیاز دارد که جزو وابستگی‌های بسته نیستند. خروجی در `$PVE_SCRATCH/models/structure/NAME` است؛ برای آزمودن آن `PVE_STRUCTURE` را روی همان پوشه بگذارید. اگر فقط واژگان عوض شده، `tools/structure/pt_glosses.py` بردارهای معنی را بدون آموزش تازه می‌کند.

## ۶. آزمون‌ها

```bash
pip install -e ".[dev]"
python -m pytest tests/test_compiler_golden.py tests/test_server.py tests/test_synth_files.py
```

آزمون golden می‌گذارد فقط جمله‌های `known_failures.txt` غلط باشند؛ هیچ خطای تازه‌ای پذیرفته نمی‌شود. (در اجرای این سه فایل ۵۷ آزمون گذشت؛ کل مجموعه اجرا نشد.)
