# معلّقة لبيد بن ربيعة العامري (خط عمل آلي للفيديو)

خط عمل آلي متكامل يعمل داخل **GitHub Actions** (`ubuntu-latest`) لمزامنة أبيات معلّقة لبيد بن ربيعة (88 بيتًا — رواية الأصمعي) مع الإلقاء الصوتي وتصيير فيديو بدقة **1920×1080** عبر **FFmpeg** و**PangoCairo (HarfBuzz/FriBidi)** بخط **Scheherazade New**.

## هيكل المستودع

- `assets/verses.txt`: الأبيات الـ 88 بالتشكيل الكامل (`رقم. الشطر الأول | الشطر الثاني`).
- `assets/audio.opus`: ملف الإلقاء الصوتي.
- `assets/bg1.jpg`، `assets/bg2.jpg`، `assets/bg3.jpg`: الخلفيات الثلاث (الأبيات 1–21 بتعتيم 50%، 22–53 بتعتيم 55%، 54–88 بتعتيم 30%).
- `scripts/align.py`: مزامنة الأبيات مع الصوت عبر `faster-whisper` ومحاذاة حرفيّة رتيبة لإنتاج `out/timings.json` و`out/verses.srt`.
- `scripts/render.py`: تصيير النص العربي بالتدرّج الشعري والظهور/الاختفاء الناعم (0.5 ثانية) والانتقال الناعم بين الخلفيات، مع ترميز H.264 بخيار `-tune stillimage`.
- `.github/workflows/render.yml`: سير عمل GitHub Actions الذي يثبّت التبعيات ويشغّل المزامنة والتصيير ويرفع المخرجات في **Artifacts**.

## المخرجات (GitHub Actions Artifacts)

بعد انتهاء التشغيل، ستجد في حزمة `labid-muallaqah-1080p`:
- `labid_muallaqah_1080p.mp4`: الفيديو النهائي بدقة 1080p.
- `timings.json`: توقيت بداية ونهاية كل بيت مع درجة الثقة (`confidence`).
- `verses.srt`: ملف الترجمة المتزامن.
- `previews/*.png`: 3 لقطات معاينة للخلفيات الثلاث والخط والتشكيل.

## تعديل التوقيتات وإعادة التصيير بسرعة

إن أردت تعديل توقيت أي بيت بعد مراجعة `timings.json`:
1. عدّل `timings.json` وضعه في `assets/timings.json`.
2. شغّل سير العمل يدويًّا (`Run workflow`) مع تفعيل خيار `skip_align = true` لإعادة التصيير خلال نحو دقيقة واحدة دون إعادة تشغيل Whisper.
