# مجوزها و اعتباردهی

این صفحه آنچه در مخزن ثبت شده است را گزارش می‌کند (`src/pve/data/sources.json`، `lexicon/store.py`، `voices.json` و docstringها). **مشاورهٔ حقوقی نیست.**

## پیش از عرضه حل کنید

1. مخزن فایل `LICENSE` ندارد. «project licence» در داده‌ها و کد تعریف نشده است.
2. مجوز صدای `parisa` تأیید کتبی می‌خواهد.
3. بخشی از داده‌های CC BY-SA 4.0 شرط share-alike دارد. `sources.json` در فیلد `built_with` ثبت کرده است که `scorers.npz`، `senses.npz`، `pairs.tsv` و `compounds.tsv` با دادهٔ CC BY-SA 4.0 ساخته شده‌اند. برای `light_verbs.tsv` و `weights.json` چنین فیلدی نیست، هرچند منشأ ثبت‌شده‌شان می‌گوید دادهٔ ورودی با فهرست‌های واژگان منتشرشده (که Wiktionary جزو آن‌هاست) خوانده شده است. این که جدول‌های آموخته‌شده مشمول share-alike می‌شوند **هنوز پرسش حقوقیِ باز است**.
4. بخش بزرگی از داده‌های دست‌نوشته را مدل هوش مصنوعی نوشته و گویشور بومی بازبینی نکرده است.

## داده‌های واژگان

| فایل | منشأ | مجوز | مدخل | منتشرشده / پیش‌فرض |
|---|---|---|---|---|
| `curated.tsv`، `verbs.tsv`، `preverbs.tsv` | نوشته‌شده برای پروژه با مدل هوش مصنوعی (شمارش فعل‌ها از HomoRich) | project licence | | بله |
| `own.tsv` | نوشتهٔ یک مدل هوش مصنوعی، بازبینی‌شده با مدل دوم | project licence | 12538 | بله |
| `guess.tsv` | آمار املایی از `cc0.tsv` و `own.tsv` | project licence | | بله |
| `wiktionary.tsv` | Wiktionary انگلیسی و فارسی، IPA ویکی‌پدیای انگلیسی | CC BY-SA 4.0 | 17923 | بله |
| `cc0.tsv` | HomoRich-G2P-Persian و نام‌های Wikidata | CC0-1.0 | 54813 | بله |
| `geonames.tsv` | GeoNames، مکان‌های ایران | CC BY 4.0 | 55964 | بله |

### فهرست‌هایی که منتشر نمی‌شوند

این سه فایل در git نیستند (`.gitignore`)، به‌طور پیش‌فرض بارگذاری نمی‌شوند و جدول‌های آموزشیِ منتشرشده بدون آن‌ها ساخته شده‌اند:

| فایل | منشأ | وضعیت ثبت‌شده |
|---|---|---|
| `moein.tsv` (21986) | فرهنگ معین، فقط اِعراب | به تشخیص مالک مالکیت عمومی؛ نسخهٔ دیجیتال را بارگذارش CC0 برچسب زده |
| `dehkhoda.tsv` (113950) | لغت‌نامهٔ دهخدا، فقط اِعراب | به تشخیص مالک مالکیت عمومی؛ برچسب مجوز نسخهٔ دیجیتال تأیید نشده |
| `names.tsv` (3563) | فهرست نام پروژه، آوانویسی ماشینی | project data |

`store.py` دو منبع دیگر (`sokhan`، `aryanpour`) را هم نام می‌برد که هنوز داده‌ای ندارند.

## مدل‌ها

| جزء | مجوز | یادداشت |
|---|---|---|
| `structure/encoder.onnx`، `pieces.npy`، `sentencepiece.bpe.model` | MIT | از `intfloat/multilingual-e5-small`، کوچک‌شده و int8 |
| `structure/glosses.npz` و معنی‌های `meta.json` | CC BY-SA 4.0 | بخشی از معنی‌ها از Wiktionary |
| `structure.onnx`، `ezafe.onnx` | project licence | آموزش روی HomoRich و جمله‌های پروژه |
| tiny-ava v2 (`mana`، `parisa`) | CC-BY-4.0 | ضبط‌های `mana`: CC0-1.0 |
| Piper `reza_ibrahim` | CC0-1.0 | |
| Pokka | Apache-2.0 | فایل‌های `LICENSES.md` و `ATTRIBUTION.md` همراه مدل را هم ببینید |
| S3Gen (Chatterbox-Turbo)، فقط برای شبیه‌سازی | MIT | |

نشانی دریافت، اندازه و `sha256` هر فایل صدا در `src/pve/data/voices.json` است.

## هنگام عرضهٔ موتور چه باید نشان داده شود

موتور اعتبار داده‌ها، صداها و مدل‌ها را خودش گزارش می‌دهد:

```bash
pve credits          # متن خوانا
pve credits --json   # کلیدها: notices، data، voices، models
```

سرور همان JSON را در `GET /credits` می‌دهد (اگر `PVE_API_KEY` تنظیم شده باشد، کلید می‌خواهد). `notices` جمله‌هایی است که مجوزها می‌خواهند محصول نشان دهد؛ آن‌ها را در صفحهٔ «درباره» یا مستندات محصول بگذارید.

حدهای این گزارش:

- اعتبار هر صدایی که فایل‌هایش **موجود است** در `notices` می‌آید، چه آن را عرضه کنید چه نه؛ صدای دریافت‌نشده در آن نیست. پس آن را روی همان نصبی بگیرید که عرضه می‌کنید.
- فهرست‌هایی که به‌طور پیش‌فرض بارگذاری نمی‌شوند (بالا) در آن نمی‌آیند، حتی اگر خودتان فعالشان کرده باشید.
- صداهای شبیه‌سازی‌شده فهرست نمی‌شوند؛ صدای پایه و مبدل فهرست می‌شوند.
- گزارش ثبت‌شده‌ها را بازمی‌گوید و جای بررسی حقوقی نیست.

متن‌هایی که برای داده‌ها و رمزگذار نشان داده می‌شود:

۱. Wiktionary (متن عین `store.py`؛ فایل `wiktionary.tsv` باید زیر همین مجوز عرضه شود):

```text
Pronunciations from Wiktionary (en.wiktionary.org, fa.wiktionary.org) and Wikipedia (en.wikipedia.org), by their contributors, CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Changed: converted to the engine's phoneme alphabet and to today's Tehran standard, merged, filtered. This file is offered under the same licence.
```

۲. GeoNames:

```text
Place names from GeoNames (https://www.geonames.org), CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Changed: readings derived from the romanised names.
```

۳. رمزگذار و معنی‌ها:

```text
multilingual-e5-small, Copyright (c) Microsoft Corporation, MIT licence; meanings partly from Wiktionary, by its contributors, CC BY-SA 4.0
```

متن مجوز MIT هم باید همراه محصول باشد.

۴. برای هر صدایی که عرضه می‌کنید، متن `attribution` آن را عیناً نشان دهید (دستور `pve credits` یا `pve voices`). برای `mana` و `parisa` مجوز CC-BY است و اعتباردهی الزامی است.

۵. اگر شبیه‌سازی صدا عرضه می‌شود: مجوز MIT مبدل، و مجوز و اعتبار صدای پایه.

وابستگی‌های Python (`numpy`، `onnxruntime`، `sentencepiece`، اختیاری `pokka-tts`) و `ffmpeg` مجوز خودشان را دارند. مخزن فقط Apache-2.0 را برای `sentencepiece` ثبت کرده است؛ بقیه را جداگانه بررسی کنید.

## فقط برای اندازه‌گیری، در محصول نیاید

- مدل‌های بازشناسی ZIPA: CC-BY-NC-SA (استفادهٔ تجاری ممنوع).
- SentenceBench و KaamelDict: GPL؛ فقط برای سنجش خوانده می‌شوند، در مخزن ذخیره نمی‌شوند و چیزی از آن‌ها ساخته نمی‌شود.

`variants.json` (که همراه موتور است) طبق `sources.json` با گوش‌دادن مدل ZIPA small (CC BY-NC-SA) به صداها انتخاب شده است؛ خود مدل همراه موتور نیست.
