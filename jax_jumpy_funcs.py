"""مولّد تلقائياً — مكتبة jax_jumpy لـ APL.

مكتبة jumpy للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية jumpy، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

JAX_JUMPY_FUNCS = {
    "جومبي_عشوائي_PRNG_مفتاح": "jumpy.random.PRNGKey",
    "جومبي_عشوائي_تشويك": "jumpy.random.choice",
    "جومبي_عشوائي_راندينت": "jumpy.random.randint",
    "جومبي_عشوائي_قسّم": "jumpy.random.split",
    "جومبي_عشوائي_ونيفورم": "jumpy.random.uniform",
    "جومبي_كور_كوستوم_جفب": "jumpy.core.custom_jvp",
    "جومبي_كور_كوستوم_جفب_ديفجفب": "jumpy.core.custom_jvp.defjvp",
    "جومبي_كور_هل_جيتيد": "jumpy.core.is_jitted",
    "جومبي_كور_وهيتش_دتيب": "jumpy.core.which_dtype",
    "جومبي_كور_وهيتش_نب": "jumpy.core.which_np",
    "جومبي_لاكس_إيقاف_جرادينت": "jumpy.lax.stop_gradient",
    "جومبي_لاكس_توب_ك": "jumpy.lax.top_k",
    "جومبي_لاكس_سكان": "jumpy.lax.scan",
    "جومبي_لاكس_سويتش": "jumpy.lax.switch",
    "جومبي_لاكس_فوري_لوب": "jumpy.lax.fori_loop",
    "جومبي_لاكس_كوند": "jumpy.lax.cond",
    "جومبي_لاكس_وهيل_لوب": "jumpy.lax.while_loop",
    "جومبي_نومبي_لينالج_ساف_نورم": "jumpy.numpy.linalg.safe_norm",
    "جومبي_نومبي_لينالج_نورم": "jumpy.numpy.linalg.norm",
    "جومبي_نومبي_لينالج_ينف": "jumpy.numpy.linalg.inv",
    "جومبي_وبس_سيجمينت_مجموع": "jumpy.ops.segment_sum",
}

JAX_JUMPY_CONSTS = {
    "جومبي_عشوائي_TYPE_تشيكينج": "jumpy.random.TYPE_CHECKING",
    "جومبي_لاكس_TYPE_تشيكينج": "jumpy.lax.TYPE_CHECKING",
    "جومبي_وبس_TYPE_تشيكينج": "jumpy.ops.TYPE_CHECKING",
}

IMPORT_MODULES = ['jumpy', 'jumpy.core', 'jumpy.lax', 'jumpy.numpy.linalg', 'jumpy.ops', 'jumpy.random']
IMPORT_CHECK = r"(?<![\w.])(?:jumpy)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

JAX_JUMPY_HELP = [
    "# jax_jumpy - مكتبة jumpy للغة APL",
]

_JAX_JUMPY_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _jax_jumpy_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in JAX_JUMPY_CONSTS:
        return JAX_JUMPY_CONSTS[word]
    if word in JAX_JUMPY_FUNCS:
        return JAX_JUMPY_FUNCS[word] + (open_paren or "")
    return match.group(0)


def JAX_JUMPY_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _JAX_JUMPY_TOKEN.sub(_jax_jumpy_replace, text)
