# مكتبة jax_jumpy للغة APL

مكتبة jumpy للغة APL. كلمات عربية للغة APL تلف حزمة Python الحقيقية `jumpy`.

## التثبيت

```
عمار مكتبة تحميل jax_jumpy
```

أو من داخل مشروعك:

```apl
استورد jumpy
```

## الاستخدام

المكتبة بتلف حزمة Python اسمها `jumpy`، فلازم تكون متسطبة:

```
pip install jax-jumpy
```

## الكلمات اللي بتضيفها

**24 عنصراً عربياً** (الدوال: 21، الثوابت: 3).

| الكلمة | تقابل في Python | النوع |
|---|---|---|
| `جومبي_عشوائي_PRNG_مفتاح` | `jumpy.random.PRNGKey` | دالة |
| `جومبي_عشوائي_تشويك` | `jumpy.random.choice` | دالة |
| `جومبي_عشوائي_راندينت` | `jumpy.random.randint` | دالة |
| `جومبي_عشوائي_قسّم` | `jumpy.random.split` | دالة |
| `جومبي_عشوائي_ونيفورم` | `jumpy.random.uniform` | دالة |
| `جومبي_كور_كوستوم_جفب` | `jumpy.core.custom_jvp` | دالة |
| `جومبي_كور_كوستوم_جفب_ديفجفب` | `jumpy.core.custom_jvp.defjvp` | دالة |
| `جومبي_كور_هل_جيتيد` | `jumpy.core.is_jitted` | دالة |
| `جومبي_كور_وهيتش_دتيب` | `jumpy.core.which_dtype` | دالة |
| `جومبي_كور_وهيتش_نب` | `jumpy.core.which_np` | دالة |
| `جومبي_لاكس_إيقاف_جرادينت` | `jumpy.lax.stop_gradient` | دالة |
| `جومبي_لاكس_توب_ك` | `jumpy.lax.top_k` | دالة |
| `جومبي_لاكس_سكان` | `jumpy.lax.scan` | دالة |
| `جومبي_لاكس_سويتش` | `jumpy.lax.switch` | دالة |
| `جومبي_لاكس_فوري_لوب` | `jumpy.lax.fori_loop` | دالة |
| `جومبي_لاكس_كوند` | `jumpy.lax.cond` | دالة |
| `جومبي_لاكس_وهيل_لوب` | `jumpy.lax.while_loop` | دالة |
| `جومبي_نومبي_لينالج_ساف_نورم` | `jumpy.numpy.linalg.safe_norm` | دالة |
| `جومبي_نومبي_لينالج_نورم` | `jumpy.numpy.linalg.norm` | دالة |
| `جومبي_نومبي_لينالج_ينف` | `jumpy.numpy.linalg.inv` | دالة |
| `جومبي_وبس_سيجمينت_مجموع` | `jumpy.ops.segment_sum` | دالة |
| `جومبي_عشوائي_TYPE_تشيكينج` | `jumpy.random.TYPE_CHECKING` | ثابت |
| `جومبي_لاكس_TYPE_تشيكينج` | `jumpy.lax.TYPE_CHECKING` | ثابت |
| `جومبي_وبس_TYPE_تشيكينج` | `jumpy.ops.TYPE_CHECKING` | ثابت |
