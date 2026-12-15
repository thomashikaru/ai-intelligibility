"""Pivot languages: which codes each translator accepts.

A pivot is named by its FLORES-200 code (language_Script, e.g. `deu_Latn` for German),
whichever translator is used, so version names stay uniform (`rt:nllb:deu_Latn`,
`rt:tgemma:deu_Latn`).

* NLLB-200 translates between all 202 FLORES-200 languages (`NLLB_CODES`, the list
  NLLB's tokenizer defines).
* TranslateGemma names languages by ISO codes in its chat template. `TGEMMA_CODES` maps
  the FLORES-200 codes of 75 widely used languages to them; every entry is checked
  against both models' lists. TranslateGemma's own evaluation covers 55 languages, so
  check its output on a sample before relying on a rarer pivot.
"""
from __future__ import annotations

ENGLISH = "eng_Latn"
DEFAULT_PIVOT = "jpn_Jpan"

NLLB_CODES = frozenset({
    "ace_Arab", "ace_Latn", "acm_Arab", "acq_Arab", "aeb_Arab", "afr_Latn", "ajp_Arab",
    "aka_Latn", "amh_Ethi", "apc_Arab", "arb_Arab", "ars_Arab", "ary_Arab", "arz_Arab",
    "asm_Beng", "ast_Latn", "awa_Deva", "ayr_Latn", "azb_Arab", "azj_Latn", "bak_Cyrl",
    "bam_Latn", "ban_Latn", "bel_Cyrl", "bem_Latn", "ben_Beng", "bho_Deva", "bjn_Arab",
    "bjn_Latn", "bod_Tibt", "bos_Latn", "bug_Latn", "bul_Cyrl", "cat_Latn", "ceb_Latn",
    "ces_Latn", "cjk_Latn", "ckb_Arab", "crh_Latn", "cym_Latn", "dan_Latn", "deu_Latn",
    "dik_Latn", "dyu_Latn", "dzo_Tibt", "ell_Grek", "eng_Latn", "epo_Latn", "est_Latn",
    "eus_Latn", "ewe_Latn", "fao_Latn", "pes_Arab", "fij_Latn", "fin_Latn", "fon_Latn",
    "fra_Latn", "fur_Latn", "fuv_Latn", "gla_Latn", "gle_Latn", "glg_Latn", "grn_Latn",
    "guj_Gujr", "hat_Latn", "hau_Latn", "heb_Hebr", "hin_Deva", "hne_Deva", "hrv_Latn",
    "hun_Latn", "hye_Armn", "ibo_Latn", "ilo_Latn", "ind_Latn", "isl_Latn", "ita_Latn",
    "jav_Latn", "jpn_Jpan", "kab_Latn", "kac_Latn", "kam_Latn", "kan_Knda", "kas_Arab",
    "kas_Deva", "kat_Geor", "knc_Arab", "knc_Latn", "kaz_Cyrl", "kbp_Latn", "kea_Latn",
    "khm_Khmr", "kik_Latn", "kin_Latn", "kir_Cyrl", "kmb_Latn", "kon_Latn", "kor_Hang",
    "kmr_Latn", "lao_Laoo", "lvs_Latn", "lij_Latn", "lim_Latn", "lin_Latn", "lit_Latn",
    "lmo_Latn", "ltg_Latn", "ltz_Latn", "lua_Latn", "lug_Latn", "luo_Latn", "lus_Latn",
    "mag_Deva", "mai_Deva", "mal_Mlym", "mar_Deva", "min_Latn", "mkd_Cyrl", "plt_Latn",
    "mlt_Latn", "mni_Beng", "khk_Cyrl", "mos_Latn", "mri_Latn", "zsm_Latn", "mya_Mymr",
    "nld_Latn", "nno_Latn", "nob_Latn", "npi_Deva", "nso_Latn", "nus_Latn", "nya_Latn",
    "oci_Latn", "gaz_Latn", "ory_Orya", "pag_Latn", "pan_Guru", "pap_Latn", "pol_Latn",
    "por_Latn", "prs_Arab", "pbt_Arab", "quy_Latn", "ron_Latn", "run_Latn", "rus_Cyrl",
    "sag_Latn", "san_Deva", "sat_Beng", "scn_Latn", "shn_Mymr", "sin_Sinh", "slk_Latn",
    "slv_Latn", "smo_Latn", "sna_Latn", "snd_Arab", "som_Latn", "sot_Latn", "spa_Latn",
    "als_Latn", "srd_Latn", "srp_Cyrl", "ssw_Latn", "sun_Latn", "swe_Latn", "swh_Latn",
    "szl_Latn", "tam_Taml", "tat_Cyrl", "tel_Telu", "tgk_Cyrl", "tgl_Latn", "tha_Thai",
    "tir_Ethi", "taq_Latn", "taq_Tfng", "tpi_Latn", "tsn_Latn", "tso_Latn", "tuk_Latn",
    "tum_Latn", "tur_Latn", "twi_Latn", "tzm_Tfng", "uig_Arab", "ukr_Cyrl", "umb_Latn",
    "urd_Arab", "uzn_Latn", "vec_Latn", "vie_Latn", "war_Latn", "wol_Latn", "xho_Latn",
    "ydd_Hebr", "yor_Latn", "yue_Hant", "zho_Hans", "zho_Hant", "zul_Latn",
})

TGEMMA_CODES = {
    "afr_Latn": "af", "amh_Ethi": "am", "arb_Arab": "ar", "azj_Latn": "az",
    "bel_Cyrl": "be", "ben_Beng": "bn", "bul_Cyrl": "bg", "cat_Latn": "ca",
    "ces_Latn": "cs", "cym_Latn": "cy", "dan_Latn": "da", "deu_Latn": "de",
    "ell_Grek": "el", "eng_Latn": "en", "est_Latn": "et", "eus_Latn": "eu",
    "fin_Latn": "fi", "fra_Latn": "fr", "gle_Latn": "ga", "glg_Latn": "gl",
    "guj_Gujr": "gu", "hau_Latn": "ha", "heb_Hebr": "he", "hin_Deva": "hi",
    "hrv_Latn": "hr", "hun_Latn": "hu", "hye_Armn": "hy", "ibo_Latn": "ig",
    "ind_Latn": "id", "isl_Latn": "is", "ita_Latn": "it", "jpn_Jpan": "ja",
    "kan_Knda": "kn", "kat_Geor": "ka", "kaz_Cyrl": "kk", "khk_Cyrl": "mn",
    "khm_Khmr": "km", "kor_Hang": "ko", "lao_Laoo": "lo", "lit_Latn": "lt",
    "lvs_Latn": "lv", "mal_Mlym": "ml", "mar_Deva": "mr", "mkd_Cyrl": "mk",
    "mya_Mymr": "my", "nld_Latn": "nl", "nob_Latn": "nb", "npi_Deva": "ne",
    "pan_Guru": "pa", "pes_Arab": "fa", "pol_Latn": "pl", "por_Latn": "pt",
    "ron_Latn": "ro", "rus_Cyrl": "ru", "sin_Sinh": "si", "slk_Latn": "sk",
    "slv_Latn": "sl", "som_Latn": "so", "spa_Latn": "es", "srp_Cyrl": "sr",
    "swe_Latn": "sv", "swh_Latn": "sw", "tam_Taml": "ta", "tel_Telu": "te",
    "tgl_Latn": "tl", "tha_Thai": "th", "tur_Latn": "tr", "ukr_Cyrl": "uk",
    "urd_Arab": "ur", "uzn_Latn": "uz", "vie_Latn": "vi", "yor_Latn": "yo",
    "zho_Hans": "zh", "zho_Hant": "zh-Hant", "zsm_Latn": "ms", "zul_Latn": "zu",
}


def check_pivot(translator: str, pivot: str) -> None:
    """Raise ValueError unless `translator` can translate English to `pivot` and back."""
    if pivot == ENGLISH:
        raise ValueError("the pivot must be a language other than English")
    if pivot not in NLLB_CODES:
        near = sorted(c for c in NLLB_CODES if c.split("_")[0] == pivot.split("_")[0])
        hint = f"; did you mean {', '.join(near)}?" if near else ""
        raise ValueError(f"pivot {pivot!r} is not a FLORES-200 code (language_Script, e.g. "
                         f"deu_Latn for German, zho_Hans for simplified Chinese){hint}")
    if translator == "tgemma" and pivot not in TGEMMA_CODES:
        known = ", ".join(sorted(set(TGEMMA_CODES) - {ENGLISH}))
        raise ValueError(f"the toolkit has no TranslateGemma code for {pivot!r}; use "
                         f"translator: nllb, or one of: {known}")
