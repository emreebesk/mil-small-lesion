import pandas as pd, h5py, zipfile, glob, os

lab = pd.read_excel("data/labels_4class.xlsx")
print("== ETİKETLER ==", lab.shape); print(lab.head(10)); print(lab.columns.tolist())
for c in lab.columns:
    if lab[c].nunique() < 20: print(c, lab[c].value_counts().to_dict())

nc = pd.read_excel("data/name-convert.xlsx")
print("\n== İSİM EŞLEŞMESİ ==", nc.shape); print(nc.head())

os.makedirs("data/h5", exist_ok=True); zipfile.ZipFile("data/h5py-files.zip").extractall("data/h5")
files = glob.glob("data/h5/**/*.h5", recursive=True)
print("\n== H5 ==", len(files), "dosya; örnek:", files[:3])
with h5py.File(files[0]) as h:
    def show(name, obj):
        if isinstance(obj, h5py.Dataset): print(name, obj.shape, obj.dtype, dict(obj.attrs))
    h.visititems(show)

z = zipfile.ZipFile("data/pixel-annotations.zip")
print("\n== ANNOTASYONLAR ==", len(z.namelist()), "dosya; örnek:", z.namelist()[:5])