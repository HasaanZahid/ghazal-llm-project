"""Shared constants: the meter catalogue and the project's target meters."""

# Weight of every rukn (foot) spelling used in METER_CATALOGUE: 1 = short, 2 = long.
# Diacritics matter: فعِلن (112) and فعْلن (22) are different feet.
RUKN_WEIGHTS = {
    "مفاعیلن": "1222", "مفاعیل": "1221", "مفاعلن": "1212", "مفاعلتن": "12112",
    "مفاعلاتن": "12122",
    "فعولن": "122", "فعول": "121", "فعَل": "12", "فعْلُ": "21", "فعلُ": "21", "فع": "2",
    "فاعلن": "212", "فاعلاتن": "2122", "فاعلاتُ": "2121", "فاعلات": "2121", "فاعلان": "2121",
    "فعلاتن": "1122", "فعِلاتن": "1122", "فَعِلاتن": "1122", "فعِلاتُ": "1121",
    "فعِلن": "112", "فعِلُن": "112", "فعْلن": "22", "فعلن": "22",
    "مفعولُ": "221", "مفعول": "221", "مفعولن": "222", "مفعولاتُ": "2221",
    "مستفعلن": "2212", "مفتعلن": "2112", "متفاعلن": "11212",
    # Spellings used by aruuz.com (other diacritics on the same feet).
    "فاعِلاتن": "2122", "مفاعِلن": "1212", "فاعِلن": "212", "فِعْلن": "22", "فَعُولن": "122",
    "فَعِلن": "112", "مَفاعلاتن": "12122", "متَفاعلن": "11212", "فَعِلات": "1121",
    "مفتَعِلن": "2112", "فَعُول": "121", "مستفعِلن": "2212", "فِع": "2", "فَعَل": "12", "فِعْل": "21",
    # Split spellings (مس تفع لن، فاع لاتن) weigh the same as the joined rukn.
    "مس": "2", "تفع": "21", "لن": "2", "فاع": "21", "لاتن": "22", "لاتُ": "21",
}

# (bahr, form, afail) for every meter we can label. Source: Muzammil Shaikh Bismil,
# "اردو میں مستعمل اور مانوس بحور کی فہرست", Urdu Mehfil forum, thread 71091 (2014, rev. 2015).
# Sālim forms that are not used in Urdu (Muzari, Mujtath, Munsarih, Muqtazab, Sari,
# Khafif, Qarib) are left out.
METER_CATALOGUE = [
    ("Hazaj", "مثمن سالم", "مفاعیلن مفاعیلن مفاعیلن مفاعیلن"),
    ("Hazaj", "مثمن محذوف", "مفاعیلن مفاعیلن مفاعیلن فعولن"),
    ("Hazaj", "مثمن مقبوض", "مفاعلن مفاعلن مفاعلن مفاعلن"),
    ("Hazaj", "مثمن اشتر", "فاعلن مفاعیلن فاعلن مفاعیلن"),
    ("Hazaj", "مثمن مقبوض سالم", "مفاعلن مفاعیلن مفاعلن مفاعیلن"),
    ("Hazaj", "مثمن اخرب مکفوف سالم", "مفعولُ مفاعیل مفاعیل مفاعیلن"),
    ("Hazaj", "مثمن اخرب سالم", "مفعولُ مفاعیلن مفعولُ مفاعیلن"),
    ("Hazaj", "مثمن اخرب مکفوف محذوف", "مفعول مفاعیل مفاعیل فعولن"),
    ("Hazaj", "مسدس سالم", "مفاعیلن مفاعیلن مفاعیلن"),
    ("Hazaj", "مسدس محذوف", "مفاعیلن مفاعیلن فعولن"),
    ("Hazaj", "مسدس اخرب مقبوض محذوف", "مفعول مفاعلن فعولن"),
    ("Hazaj", "مسدس اخرم اشتر محذوف", "مفعولن فاعلن فعولن"),
    ("Hazaj", "مربع اشتر مقبوض مضاعف", "فاعلن مفاعلن فاعلن مفاعلن"),
    ("Hazaj", "مربع محذوف", "مفاعیلن فعولن"),
    ("Hazaj", "مربع محذوف مضاعف", "مفاعیلن فعولن مفاعیلن فعولن"),

    ("Rajaz", "مثمن سالم", "مستفعلن مستفعلن مستفعلن مستفعلن"),
    ("Rajaz", "مثمن مطوی", "مفتعلن مفتعلن مفتعلن مفتعلن"),
    ("Rajaz", "مثمن مطوی مخبون", "مفتعلن مفاعلن مفتعلن مفاعلن"),
    ("Rajaz", "مثمن مخبون مطوی", "مفاعلن مفتعلن مفاعلن مفتعلن"),
    ("Rajaz", "مسدس سالم", "مستفعلن مستفعلن مستفعلن"),
    ("Rajaz", "مسدس مطوی", "مفتعلن مفتعلن مفتعلن"),

    ("Ramal", "مثمن سالم", "فاعلاتن فاعلاتن فاعلاتن فاعلاتن"),
    ("Ramal", "مثمن محذوف", "فاعلاتن فاعلاتن فاعلاتن فاعلن"),
    ("Ramal", "مثمن سالم مخبون محذوف", "فاعلاتن فعِلاتن فعِلاتن فعِلن"),
    ("Ramal", "مثمن سالم مخبون محذوف مسکن", "فاعلاتن فعِلاتن فعِلاتن فعْلن"),
    ("Ramal", "مثمن مخبون محذوف", "فعِلاتن فعِلاتن فعِلاتن فعِلن"),
    ("Ramal", "مثمن مخبون محذوف مسکن", "فعِلاتن فعِلاتن فعِلاتن فعْلن"),
    ("Ramal", "مثمن مشکول", "فعِلاتُ فاعلاتن فعِلاتُ فاعلاتن"),
    ("Ramal", "مثمن مشکول مسکن", "مفعول فاعلاتن مفعول فاعلاتن"),
    ("Ramal", "مثمن مخبون", "فعلاتن فعلاتن فعلاتن فعلاتن"),
    ("Ramal", "مسدس سالم", "فاعلاتن فاعلاتن فاعلاتن"),
    ("Ramal", "مسدس محذوف", "فاعلاتن فاعلاتن فاعلن"),
    ("Ramal", "مسدس سالم مخبون محذوف", "فاعلاتن فعِلاتن فعِلن"),
    ("Ramal", "مسدس سالم مخبون محذوف مسکن", "فاعلاتن فعِلاتن فعْلن"),
    ("Ramal", "مسدس مخبون محذوف", "فعِلاتن فعِلاتن فعِلن"),
    ("Ramal", "مسدس مخبون محذوف مسکن", "فعِلاتن فعِلاتن فعْلن"),
    ("Ramal", "مسدس مخبون", "فعلاتن فعلاتن فعلاتن"),

    ("Mutaqarib", "مثمن سالم", "فعولن فعولن فعولن فعولن"),
    ("Mutaqarib", "مثمن سالم مضاعف", "فعولن فعولن فعولن فعولن فعولن فعولن فعولن فعولن"),
    ("Mutaqarib", "مثمن محذوف", "فعولن فعولن فعولن فعَل"),
    ("Mutaqarib", "مثمن اثرم مقبوض", "فعْلُ فعول فعول فعولن"),
    ("Mutaqarib", "مثمن اثرم مقبوض محذوف", "فعْلُ فعول فعول فعَل"),
    ("Mutaqarib", "مثمن اثرم مقبوض محذوف مضاعف", "فعلُ فعول فعول فعول فعول فعول فعول فعَل"),
    ("Mutaqarib", "مثمن اثرم مقبوض مضاعف", "فعلُ فعول فعول فعول فعول فعول فعول فعولن"),
    ("Mutaqarib", "مسدس سالم", "فعولن فعولن فعولن"),
    ("Mutaqarib", "مسدس محذوف", "فعولن فعولن فعَل"),
    ("Mutaqarib", "مربع اثلم سالم مضاعف", "فعلن فعولن فعلن فعولن"),

    ("Mutadarik", "مثمن سالم", "فاعلن فاعلن فاعلن فاعلن"),
    ("Mutadarik", "مثمن مخبون", "فعِلن فعِلن فعِلن فعِلن"),
    ("Mutadarik", "مثمن مخبون مضاعف", "فعِلن فعِلن فعِلن فعِلن فعِلن فعِلن فعِلن فعِلن"),
    ("Mutadarik", "مثمن سالم مقطوع", "فاعلن فاعلن فاعلن فعلن"),
    ("Mutadarik", "مسدس سالم", "فاعلن فاعلن فاعلن"),
    ("Mutadarik", "مربع مخلع مضاعف", "فاعلن فعَل فاعلن فعَل"),

    ("Kamil", "مثمن سالم", "متفاعلن متفاعلن متفاعلن متفاعلن"),
    ("Kamil", "مسدس سالم", "متفاعلن متفاعلن متفاعلن"),

    ("Wafir", "مثمن سالم", "مفاعلتن مفاعلتن مفاعلتن مفاعلتن"),
    ("Wafir", "مسدس سالم", "مفاعلتن مفاعلتن مفاعلتن"),
    ("Wafir", "مسدس مقطوف", "مفاعلتن مفاعلتن فعولن"),

    ("Muzari", "مثمن مکفوف محذوف", "مفاعیل فاعلات مفاعیل فاعلن"),
    ("Muzari", "مثمن اخرب", "مفعول فاعلاتن مفعول فاعلاتن"),
    ("Muzari", "مثمن اخرب مکفوف محذوف", "مفعول فاعلاتُ مفاعیل فاعلن"),
    ("Muzari", "مثمن اخرب محذوف", "مفعول فاعلاتن مفعول فاعلن"),
    ("Muzari", "مسدس اخرب مکفوف", "مفعول فاع لاتُ مفاعیلن"),

    ("Mujtath", "مثمن مخبون", "مفاعلن فعلاتن مفاعلن فعلاتن"),
    ("Mujtath", "مثمن مخبون محذوف", "مفاعلن فعلاتن مفاعلن فعِلن"),
    ("Mujtath", "مثمن مخبون محذوف مسکن", "مفاعلن فعلاتن مفاعلن فعْلن"),
    ("Mujtath", "مسدس مخبون", "مفاعلن فعلاتن مفاعلن"),

    ("Munsarih", "مثمن مطوی مکسوف", "مفتعلن فاعلن مفتعلن فاعلن"),
    ("Munsarih", "مثمن مطوی موقوف", "مفتعلن فاعلاتُ مفتعلن فاعلان"),
    ("Munsarih", "مثمن مطوی منحور", "مفتعلن فاعلاتُ مفتعلن فع"),
    ("Munsarih", "مسدس مطوی مکسوف", "مفتعلن فاعلن مفتعلن"),

    ("Muqtazab", "مثمن مطوی", "فاعلاتُ مفتعلن فاعلاتُ مفتعلن"),

    ("Sari", "مسدس مطوی مکسوف", "مفتعلن مفتعلن فاعلن"),
    ("Sari", "مسدس مخبون مکسوف", "مستفعلن مستفعلن فعولن"),

    ("Khafif", "مسدس مخبون", "فعلاتن مفاعلن فعلاتن"),
    ("Khafif", "مسدس مخبون محذوف", "فَعِلاتن مفاعلن فعِلُن"),
    ("Khafif", "مسدس سالم مخبون محذوف", "فاعلاتن مفاعلن فعِلُن"),
    ("Khafif", "مسدس سالم مخبون محجوف", "فاعلاتن مفاعلن فع"),
    ("Khafif", "مسدس مخبون محجوف", "فعلاتن مفاعلن فع"),

    ("Tawil", "مثمن سالم", "فعولن مفاعیلن فعولن مفاعیلن"),
    ("Tawil", "مثمن سالم مقبوض", "فعولن مفاعیلن فعولن مفاعلن"),
    ("Tawil", "مثمن مقبوض", "فعولن مفاعلن فعولن مفاعلن"),

    ("Madid", "مثمن سالم", "فاعلاتن فاعلن فاعلاتن فاعلن"),
    ("Madid", "مثمن مخبون", "فعلاتن فعِلُن فعلاتن فعِلُن"),
    ("Madid", "مثمن سالم مخبون", "فاعلاتن فعِلُن فاعلاتن فعِلُن"),

    ("Basit", "مثمن سالم", "مستفعلن فاعلن مستفعلن فاعلن"),
    ("Basit", "مثمن مخبون", "مفاعلن فعِلُن مفاعلن فعِلُن"),

    ("Qarib", "مسدس اخرب مکفوف", "مفعول مفاعیل فاع لاتن"),

    ("Jadid", "مسدس سالم", "فاعلاتن فاعلاتن مس تفع لن"),
    ("Jadid", "مسدس مخبون", "فعلاتن فعلاتن مفاعلن"),

    ("Mushakil", "مسدس سالم", "فاع لاتن مفاعیلن مفاعیلن"),
    ("Mushakil", "مسدس مکفوف محذوف", "فاعلاتُ مفاعیل فعولن"),

    ("Jamil", "مثمن سالم", "مفاعلاتن مفاعلاتن مفاعلاتن مفاعلاتن"),
]

# Permitted changes (تصرفات و اجازات), from the same source. The article states every
# permission in brackets under its meter, so anything not listed here is NOT allowed.
#
# A group is a set of forms that may be mixed inside one ghazal; behr labels are per group.
# Every catalogue form that is not in a group below is its own group with no rules.
# Rules are applied to every member form and only change a foot where they fit:
#   swap:    a foot may switch between the two rukns of a pair (compared by weight).
#            "feet" are 1-based positions or "all"; "max" caps how many feet change;
#            "not_all" forbids changing every eligible foot at once.
#   taskeen: taskeen-e-awsat across the boundary after foot k (1-based): the short
#            ending foot k and the short starting foot k+1 merge into one long (1|1 → 2).
# One extra final consonant (note 9: مفاعیلن → مفاعیلان) is allowed in every meter and
# is handled by the matcher, not listed here.
ALL_BOUNDARIES = "all"
METER_GROUPS = [
    {"id": "hazaj_akhrab_salim",
     "members": [("Hazaj", "مثمن اخرب مکفوف سالم"), ("Hazaj", "مثمن اخرب سالم")],
     "rules": [{"taskeen": [2]}]},
    {"id": "hazaj_akhrab_mahzuf",
     "members": [("Hazaj", "مثمن اخرب مکفوف محذوف")],
     "rules": [{"taskeen": [1, 2, 3]}]},
    {"id": "hazaj_musaddas_akhrab",
     "members": [("Hazaj", "مسدس اخرب مقبوض محذوف"), ("Hazaj", "مسدس اخرم اشتر محذوف")],
     "rules": [{"taskeen": [1]}]},
    {"id": "rajaz_matvi",
     "members": [("Rajaz", "مثمن مطوی"), ("Rajaz", "مثمن مطوی مخبون"), ("Rajaz", "مثمن مخبون مطوی")],
     "rules": [{"swap": [["مفتعلن", "مفاعلن"]], "feet": "all"}]},
    {"id": "ramal_musamman_makhboon",
     "members": [("Ramal", "مثمن سالم مخبون محذوف"), ("Ramal", "مثمن سالم مخبون محذوف مسکن"),
                 ("Ramal", "مثمن مخبون محذوف"), ("Ramal", "مثمن مخبون محذوف مسکن")],
     "rules": [{"swap": [["فاعلاتن", "فعِلاتن"]], "feet": [1]},
               {"swap": [["فعِلاتن", "مفعولن"]], "feet": [2, 3], "max": 1},
               {"swap": [["فعِلن", "فعْلن"]], "feet": [4]}]},
    {"id": "ramal_mashkool_muzari_akhrab",  # the article: the same meter under two names
     "members": [("Ramal", "مثمن مشکول مسکن"), ("Muzari", "مثمن اخرب")],
     "rules": []},
    *[{"id": f"mutaqarib_athram_{n}",
       "members": [("Mutaqarib", form)],
       "rules": [{"taskeen": ALL_BOUNDARIES}]}
      for n, form in enumerate(["مثمن اثرم مقبوض", "مثمن اثرم مقبوض محذوف",
                                "مثمن اثرم مقبوض محذوف مضاعف", "مثمن اثرم مقبوض مضاعف"], 1)],
    *[{"id": f"mutadarik_makhboon_{n}",
       "members": [("Mutadarik", form)],
       "rules": [{"swap": [["فعِلن", "فعْلن"]], "feet": "all"}]}
      for n, form in enumerate(["مثمن مخبون", "مثمن مخبون مضاعف"], 1)],
    *[{"id": f"kamil_{n}",
       "members": [("Kamil", form)],
       "rules": [{"swap": [["متفاعلن", "مستفعلن"]], "feet": "all", "not_all": True}]}
      for n, form in enumerate(["مثمن سالم", "مسدس سالم"], 1)],
    *[{"id": f"wafir_{n}",
       "members": [("Wafir", form)],
       "rules": [{"swap": [["مفاعلتن", "مفاعیلن"]], "feet": "all", "not_all": True}]}
      for n, form in enumerate(["مثمن سالم", "مسدس سالم", "مسدس مقطوف"], 1)],
    {"id": "muzari_akhrab_mahzuf",
     "members": [("Muzari", "مثمن اخرب مکفوف محذوف"), ("Muzari", "مثمن اخرب محذوف")],
     "rules": [{"taskeen": [2]}]},
    {"id": "mujtath_musamman",
     "members": [("Mujtath", "مثمن مخبون محذوف"), ("Mujtath", "مثمن مخبون محذوف مسکن")],
     "rules": [{"swap": [["فعلاتن", "مفعولن"]], "feet": "all"},
               {"swap": [["فعِلن", "فعْلن"]], "feet": [4]}]},
    *[{"id": f"mujtath_{name}",
       "members": [("Mujtath", form)],
       "rules": [{"swap": [["فعلاتن", "مفعولن"]], "feet": "all"}]}
      for name, form in [("musamman_makhboon", "مثمن مخبون"), ("musaddas", "مسدس مخبون")]],
    {"id": "munsarih_matvi",
     "members": [("Munsarih", "مثمن مطوی مکسوف"), ("Munsarih", "مثمن مطوی موقوف")],
     "rules": [{"swap": [["فاعلن", "فاعلاتُ"]], "feet": [2]}]},
    {"id": "khafif_mahzuf",
     "members": [("Khafif", "مسدس مخبون محذوف"), ("Khafif", "مسدس سالم مخبون محذوف")],
     "rules": [{"swap": [["فعلاتن", "فاعلاتن"]], "feet": [1]},
               {"swap": [["فعِلن", "فعْلن"]], "feet": [3]}]},
    {"id": "khafif_majhuf",
     "members": [("Khafif", "مسدس سالم مخبون محجوف"), ("Khafif", "مسدس مخبون محجوف")],
     "rules": [{"swap": [["فعلاتن", "فاعلاتن"]], "feet": [1]}]},
    {"id": "madid_makhboon",  # taskeen at any one place only, never more than one
     "members": [("Madid", "مثمن مخبون")],
     "rules": [{"swap": [["فعلاتن", "مفعولن"], ["فعِلن", "فعْلن"]], "feet": "all", "max": 1}]},
]

# Two filters keep training data clean without losing whole ghazals to one scanner error.
# Ghazal level: share of misras that must match one meter group for the ghazal to get that
# label. 0.8 allows 2 misses in a typical 14-misra ghazal. Kept after the gold set
# (95.5% scanner accuracy): 0.9 would cost ~8% of couplets for little gain.
BEHR_MIN_SHARE = 0.8
# Couplet level: train only on couplets whose both misras match the ghazal's group.
COUPLET_REQUIRE_MATCH = True

# The project's five target meters (CLAUDE.md). Each names one catalogue form; the target
# is that form's whole group, so M3 and M4 include their permitted variants.
TARGET_METERS = {
    "M1": ("Ramal", "مثمن محذوف"),
    "M2": ("Hazaj", "مثمن سالم"),
    "M3": ("Khafif", "مسدس سالم مخبون محذوف"),
    "M4": ("Mujtath", "مثمن مخبون محذوف مسکن"),
    # Mutaqarib musamman mahzuf had only ~800 couplets (< 2,000), so M5 is now
    # Ramal musamman makhboon, the most common meter outside M1–M4.
    "M5": ("Ramal", "مثمن مخبون محذوف"),
}

# Splits (src/dataset/build_splits.py): whole ghazals go to one split, so no ghazal is in two.
SPLIT_SEED = 13
VAL_COUPLETS_PER_BEHR = 100
TEST_COUPLETS_PER_BEHR = 100    # CLAUDE.md: 500 test couplets, 100 per behr
# Train couplets per behr. None balances train fully (every behr gets as many as the smallest,
# ~3,100, dropping half the data). A cap keeps most of the data at a mild imbalance; behrs with
# fewer keep all of theirs. Val/test stay balanced either way, so the metrics stay fair.
TRAIN_COUPLETS_PER_BEHR = 6000
