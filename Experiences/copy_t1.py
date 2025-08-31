import shutil

src = "/tsi/medical/SSL-Brain/ADNI-Carlo/T1-Only"
dst = "/tsi/medical/SSL-Brain/ADNI-Carlo/Experiences/T1-Only"

shutil.copytree(src, dst, dirs_exist_ok=True)  # Python 3.8+
