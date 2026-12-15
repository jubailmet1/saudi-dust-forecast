# التنبؤ بالغبار في السعودية (Streamlit)

تطبيق بايثون يعتمد على نموذج ناسا المدرَّب في مستودع tabrejmsc/SAdustapp، بعد توسيعه إلى 23 مدينة (منها الكويت) وإعادة تدريبه.

## التشغيل
```bash
pip install -r requirements.txt
streamlit run app.py
```

## الملفات
- `app.py` الواجهة (5 تبويبات: توقع مباشر، محاكاة، استكشاف، أداء، عن المشروع)
- `dustlib.py` تشغيل النموذج وقراءة البيانات وجلب Open-Meteo
- `data/model.json` نموذج Gradient Boosting (250 شجرة) ومقاييسه
- `.streamlit/config.toml` ثيم الألوان (فاتح وداكن)
- `data/series.json` AOD اليومي واحتمال النموذج 2015–2024
- `data/fds.json` سجل MODIS للعواصف الغبارية 2003–2022

## النشر
ارفع المجلد إلى GitHub ثم انشره مجاناً على Streamlit Community Cloud (الملف الرئيسي `app.py`).
التوقع المباشر يحتاج وصولاً إلى api.open-meteo.com و air-quality-api.open-meteo.com.

ليس نشرة رسمية؛ لتحذيرات الغبار تابع المركز الوطني للأرصاد.
