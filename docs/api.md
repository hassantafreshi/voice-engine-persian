# API

## سرور HTTP

```bash
pve serve --port 5000                 # --host --voice --workers
```

| متغیر محیطی | پیش‌فرض | معنی |
|---|---|---|
| `PVE_HOST` | `127.0.0.1` | نشانی گوش دادن |
| `PORT` | `5000` | درگاه |
| `PVE_VOICE` | `mana` | صدای پیش‌فرض |
| `PVE_API_KEY` | خالی | اگر باشد همهٔ درخواست‌ها جز `/health` آن را می‌خواهند |
| `PVE_WORKERS` | از تعداد CPU | ساخت‌های هم‌زمان |
| `PVE_QUEUE` | `16` | درخواست‌های منتظر؛ بیشتر از آن `503` |
| `PVE_CORRECTIONS` | `~/.local/share/pve/corrections` | پوشهٔ اصلاح‌ها |
| `PVE_SCOPES` | خالی | شناسه‌های دامنه، جدا با ویرگول (`project:a,doc:42`)؛ اصلاح‌های آن‌ها در همهٔ درخواست‌ها اعمال می‌شود. `pve serve --scope ID` (قابل تکرار) جای آن را می‌گیرد |
| `PVE_ACCEPT_FEEDBACK` | خاموش | با `1`، اصلاح با `accept` فوراً برای **همهٔ** درخواست‌ها اعمال می‌شود |

کلید در سرآیند `xi-api-key: KEY` یا `Authorization: Bearer KEY`.

سرور TLS و محدودیت نرخ ندارد. برای دسترسی از شبکه کلید بگذارید و پشت یک reverse proxy قرارش دهید. ساخت و حذف صدا بدون `PVE_API_KEY` همیشه `403` است.

محدودیت‌ها: متن ۱ تا ۲۰۰۰ نویسه؛ بدنهٔ درخواست 64 KB؛ درخواست ساخت صدا 20 MB. متن در لاگ ثبت نمی‌شود (ولی `/feedback` آن را در پوشهٔ اصلاح‌ها می‌نویسد).

### مسیرها

| مسیر | کار |
|---|---|
| `GET /health` | `200 ok` وقتی صدا آماده است، پیش از آن `503 loading` |
| `POST /synthesize` | یک فایل WAV (16-bit mono 24 kHz) |
| `POST /stream` | همان نمونه‌ها بدون سرآیند، chunked؛ نرخ در `X-Sample-Rate` |
| `POST /analyze` | کلمه‌ها، خوانش‌ها، احتمال‌ها، پرچم‌ها |
| `POST /feedback` | گزارش خطا؛ `scope` اختیاری (یک شناسه) |
| `GET /voices` | صداها با مجوز و اعتبار |
| `POST /voices`، `DELETE /voices/{id}` | ساخت و حذف صدای شبیه‌سازی‌شده |

فیلدهای اختیاری `/synthesize` و `/stream`: `voice`، `style` (نام سبک یا شیء)، `speed`، `tone` (فقط اگر نام سبک باشد)، `emphasis`، `notation`، `colloquial`، `accurate`، `scope`. فیلدهای دیگر نادیده گرفته می‌شوند.

`scope` یک شناسه یا فهرستی از شناسه‌ها است (`"project:demo"` یا `["project:demo","doc:42"]`) و در `/synthesize`، `/stream`، `/analyze` و `/feedback` پذیرفته می‌شود. به شناسه‌های خود سرور افزوده می‌شود. مقدار بدشکل (مثلاً `"demo"` یا عدد) `400` می‌گیرد. در `/feedback` فقط **یک** شناسه پذیرفته است (فهرست `400` می‌گیرد): اصلاح در همان دامنه تشخیص داده و فقط برای آن ذخیره می‌شود. مسیر هم‌شکل ElevenLabs چنین فیلدی ندارد و آن را نادیده می‌گیرد؛ آن‌جا فقط `PVE_SCOPES` یا `--scope` اثر دارد. جزئیات دامنه‌ها در [calibration.md](calibration.md).

`GET /credits` همان خروجی `pve credits --json` است؛ `notices` جمله‌هایی است که محصول باید نشان دهد ([licences.md](licences.md)).

### نمونه‌ها

```bash
export PVE_API_KEY=secret          # سرور را با همین متغیر اجرا کنید
B=http://127.0.0.1:5000
H="xi-api-key: $PVE_API_KEY"

curl -H "$H" -d '{"text":"علی سوار کشتی شد.","voice":"mana","style":"calm"}' $B/synthesize -o s.wav
curl -H "$H" -d '{"text":"سلام. امروز هوا خوب است."}' $B/stream -o s.pcm
curl -H "$H" -d '{"text":"سلام","style":{"preset":"news","speed":1.1}}' $B/synthesize -o n.wav
curl -H "$H" $B/voices
curl -H "$H" -d '{"text":"علی سوار کشتی شد.","nbest":1}' $B/analyze
curl -H "$H" -d '{"text":"رنگ دیوارها کرم است.","word":"کرم","reading":"kerem"}' $B/feedback
```

پاسخ `/feedback`:

```json
{"layer": "scorer", "reason": "...", "advice": "...", "said": "korom", "p": 0.1724,
 "override": {"word": "کرم", "reading": "kerem", "when": {"left": ["دیوارها"]}, "scope": "user", "source": "report"},
 "accepted": false, "would_break": []}
```

`"accept": true` بدون `PVE_ACCEPT_FEEDBACK=1` پاسخ `403` می‌دهد. خطاها در مسیرهای خودی `{"error": "..."}` و در مسیرهای `/v1/` به شکل `{"detail": {"status": "...", "message": "..."}}` هستند.

### ساخت و حذف صدا

```bash
curl -H "$H" -F name=NAME -F consent_granted=true -F consent_speaker="WHO" \
     -F consent_statement="STATEMENT" -F files=@clip.wav $B/v1/voices/add
curl -H "$H" -X DELETE $B/v1/voices/CLONE_ID
```

همین کار با JSON: `POST /voices` با `name`، `audio_base64`، `consent: {"granted": true, "speaker": "...", "statement": "..."}` و اختیاری `gender` و `base`. در فرم multipart فقط اولین فایل استفاده می‌شود.

## سازگاری با ElevenLabs

هدف این است که کلاینت فقط نشانی پایه و کلید را عوض کند، ولی **سازگاری کامل نیست** و با SDK رسمی ElevenLabs آزموده نشده است.

```bash
curl -H "$H" -d '{"text":"سلام","voice_settings":{"speed":1.1,"style":0.5}}' \
     "$B/v1/text-to-speech/mana?output_format=mp3_44100_128" -o e.mp3
curl -H "$H" -d '{"text":"سلام"}' \
     "$B/v1/text-to-speech/mana/stream?output_format=pcm_24000" -o es.pcm
curl -H "$H" $B/v1/voices
curl -H "$H" $B/v1/voices/mana
curl -H "$H" $B/v1/models
```

تفاوت‌ها:

- `voice_id` شناسه‌های خود موتور است (`mana`، ...)، نه شناسه‌های ElevenLabs.
- از `voice_settings` فقط `speed` و `style` خوانده می‌شود. `style` عددی (۰ تا ۱) فقط دامنهٔ آهنگ را بیشتر می‌کند (نام سبک هم پذیرفته است). بقیهٔ تنظیمات و `model_id` نادیده گرفته می‌شوند.
- `output_format`: خانوادهٔ `wav`، `pcm`، `mp3`، `opus` با نرخ‌های 8000، 16000، 22050، 24000، 32000، 44100، 48000 (برای `mp3` بدون 8000)، مانند `mp3_44100_128` (پیش‌فرض) یا `opus_48000_64`. `mp3` و `opus` به `ffmpeg` نیاز دارند، وگرنه `501`.
- `GET /v1/voices` فقط صداهایی را برمی‌گرداند که فایلشان موجود است.
- ساخت صدا فیلدهای `consent_*` را الزاماً می‌خواهد؛ کلاینتی که آن‌ها را نفرستد `403` می‌گیرد.
- زمان‌بندی کلمه‌ها (`with-timestamps`) و WebSocket پیاده نشده‌اند.

## Python API

```python
from pve.engine import Engine

engine = Engine.load(voice="mana")
engine.say("علی سوار کشتی شد.").save("out.wav")        # .wav .mp3 .opus .pcm

for chunk in engine.stream("سلام. امروز هوا خوب است.", style="calm"):
    chunk.audio        # float32, 24 kHz
    chunk.words        # WordTime: text, phones, start, end, char_start, char_end
    chunk.last

print(engine.phonemes("علی سوار کشتی شد."))             # ?al'i sav'Ar-e keSt'i S'od .
engine.say("?al'i sav'Ar-e koSt'i S'od .", notation=True).save("n.wav")   # دقیقاً همین آواها

info = engine.analyse("علی سوار کشتی شد.", nbest=2)     # کلیدها: text, phones, ipa, sentences, trace_ms, notation
print(engine.explain("علی سوار کشتی شد.", "کشتی"))
```

- `say` و `stream`: `voice`، `style`، `emphasis`، `notation`، `colloquial`، `accurate`، `scopes`.
- `Engine.load(voice, corrections=...)`: بدون `corrections`، اصلاح‌ها اعمال نمی‌شوند و `report` خطا می‌دهد (`pve` و سرور این پوشه را خودشان می‌دهند).
- `Engine.load(..., scopes=["project:demo"])` شناسه‌هایی را برای همهٔ فراخوانی‌ها فعال می‌کند؛ `scopes=` در `say` و `stream` فقط برای همان فراخوانی به آن‌ها می‌افزاید. شناسهٔ بدشکل `ValueError` می‌دهد.
- `report(text, word, reading, ezafe, accept=..., scope="project:demo")`: اصلاح فقط برای آن دامنه ذخیره و در آن تشخیص داده می‌شود؛ `scope` یک شناسه است.
- دیگر متدها: `report`، `voices`، `clone(clip_bytes, name, consent, gender, base)`، `delete_voice`.
- یک نمونهٔ `Engine` برای چند صدا و چند thread کافی است.

فقط متن (بدون صدا):

```python
from pve.compiler import Compiler

c = Compiler.load()
u = c.compile("علی سوار کشتی شد.")
print(c.phones(u))        # ?ali savAre keSti Sod.
print(c.ipa(u))
print(c.nbest(u, 3))
print(c.explain(u))
```
