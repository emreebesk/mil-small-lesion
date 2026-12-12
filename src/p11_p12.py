"""P11 + P12 koşu akışı (Colab). Öznitelikler /content altında yoksa Drive'daki zip'lerden açılır.

Sıra: (1) ucuz adımlar: P11c çap kontrolü ve P12 ön izleme, P10 seed 0'ın mevcut slides.csv'si üzerinde;
(2) CONCH özniteliklerini aç, P11b kapısı (CONCH seed 2); (3) UNI özniteliklerini aç, P11a eğitimi
(UNI seed 1 ve 2); (4) UNI kapıları (seed 1, 2 ve P12b için seed 0 yeniden); (5) birleşik rapor.
Biten adımlar atlanır; kesilirse aynı komutla devam eder. Günlükler: {results}/logs_p11_p12/.

Kullanım (Colab, repo kökünden): python -u -m src.p11_p12
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import time

from .dataset import index_features

T0 = time.time()


def say(msg):
    print(f"\n[{(time.time() - T0) / 60:6.1f} dk] {msg}", flush=True)


def ensure_feats(name, feat_dir, zip_path, dry):
    ok_flag = os.path.join(feat_dir, ".acildi")
    n = len(index_features(feat_dir)) if os.path.exists(ok_flag) else 0
    if n:
        say(f"{name}: {feat_dir} hazır ({n} dosya)")
        return
    if not os.path.exists(zip_path):
        raise SystemExit(f"{name}: {feat_dir} boş ve {zip_path} yok")
    say(f"{name}: {zip_path} ({os.path.getsize(zip_path) / 1e9:.1f} GB) -> {feat_dir}")
    if dry:
        return
    tmp = os.path.join("/content/_zip" if os.path.isdir("/content") else "/tmp/_zip", os.path.basename(zip_path))
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    shutil.copyfile(zip_path, tmp)
    say(f"{name}: kopyalandı, açılıyor")
    os.makedirs(feat_dir, exist_ok=True)
    subprocess.run(["unzip", "-q", "-o", tmp, "-d", feat_dir], check=True)
    os.remove(tmp)
    n = len(index_features(feat_dir))
    say(f"{name}: {n} öznitelik dosyası")
    if n == 0:
        raise SystemExit(f"{name}: zip açıldı ama .pt/.h5 bulunamadı")
    open(ok_flag, "w").write(f"{zip_path}\n{n}\n")  # yarıda kalan açma bir sonraki çalıştırmada baştan yapılır


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="/content/drive/MyDrive/camelyonplus/results")
    ap.add_argument("--zips", default=None, help="zip klasörü (varsayılan: results'ın bir üstü)")
    ap.add_argument("--dry-run", action="store_true", help="komutları yazdır, çalıştırma (öznitelikleri de açma)")
    a = ap.parse_args()
    R = a.results
    Z = a.zips or os.path.dirname(R.rstrip("/"))
    logs = os.path.join(R, "logs_p11_p12")
    os.makedirs(logs, exist_ok=True)

    def run(name, cmd, show=None, skip_if=None):
        if skip_if and os.path.exists(skip_if):
            say(f"[atlandı] {name}: {skip_if} var")
            return
        say(f"{name}\n$ {cmd}")
        if a.dry_run:
            return
        log, tail = os.path.join(logs, f"{name}.log"), []
        with open(log, "a") as f, subprocess.Popen(cmd, shell=True, text=True, stdout=subprocess.PIPE,
                                                   stderr=subprocess.STDOUT) as p:
            for line in p.stdout:
                f.write(line)
                tail = (tail + [line])[-40:]
                if show is None or re.search(show, line):
                    print(line, end="", flush=True)
        if p.returncode:
            print("".join(tail), flush=True)
            raise SystemExit(f"{name} hata verdi (kod {p.returncode}); günlük: {log}")

    # Öznitelik klasörleri: P9 (UNI) ve P0 seed 2 (CONCH) koşularının kendi config.json'larından
    f_uni = json.load(open(f"{R}/p9uni_abmil_s0/config.json"))["feat_dir"]
    f_conch = json.load(open(f"{R}/p0_abmil_s0_seed2/config.json"))["feat_dir"]

    # 1) Ucuz adımlar (dakikalar)
    run("p11c_diam_s0", f'python -m src.diam_check --slides "{R}/p10/slides.csv" --out "{R}/p11_diam_s0.txt"')
    run("p12_s0_onizleme", f'python -m src.size_ablation --run "UNI s0" "{R}/p10" --out "{R}/p12_s0_onizleme.txt"')

    # 2) P11b: CONCH seed 2, mevcut ağırlıklar
    if not os.path.exists(f"{R}/p11_conch_s2/summary.txt"):
        ensure_feats("CONCH", f_conch, os.path.join(Z, "CONCH.zip"), a.dry_run)
    run("p11_conch_s2", f'python -m src.stage_gate --feat-dir "{f_conch}" --runs "{R}/p0_abmil_s{{k}}_seed2" '
        f'--out "{R}/p11_conch_s2"', skip_if=f"{R}/p11_conch_s2/summary.txt")

    # 3) P11a: UNI-ABMIL seed 1 ve 2, P9 ayarlarıyla (10 eğitim)
    ensure_feats("UNI", f_uni, os.path.join(Z, "UNI.zip"), a.dry_run)
    run("p11_uni_egitim", f'python -m src.run_seeds --base "{R}/p9uni_abmil_s{{k}}" '
        f'--out "{R}/p9uni_abmil_s{{k}}_seed{{s}}" --seeds 1 2 --feat-dir "{f_uni}"',
        show=r"bölünme \d:|atlandı|kural epoch|bitti|Error|Traceback")

    # 4) UNI kapıları: seed 1, 2 (P11a) ve seed 0 yeniden (P12b dikkat payı; P10'u yeniden üretmeli)
    for s, out in ((1, "p11_uni_s1"), (2, "p11_uni_s2"), (0, "p12_uni_s0")):
        runs = f"{R}/p9uni_abmil_s{{k}}" + (f"_seed{s}" if s else "")
        run(out, f'python -m src.stage_gate --feat-dir "{f_uni}" --runs "{runs}" --out "{R}/{out}"',
            skip_if=f"{R}/{out}/summary.txt")

    # 5) Birleşik rapor: P12 ve P11 kararları; P11c diğer koşularda da
    for out in ("p11_uni_s1", "p11_uni_s2", "p11_conch_s2"):
        run(f"diam_{out}", f'python -m src.diam_check --slides "{R}/{out}/slides.csv" --out "{R}/{out}/diam.txt"')
    run("p11_p12_rapor", f'python -m src.size_ablation --run "UNI s0" "{R}/p12_uni_s0" --run "UNI s1" "{R}/p11_uni_s1" '
        f'--run "UNI s2" "{R}/p11_uni_s2" --run "CONCH s2" "{R}/p11_conch_s2" '
        f'--p11 "UNI s1" "UNI s2" "CONCH s2" --out "{R}/p11_p12_rapor.txt"')
    say(f"tamam. Rapor: {R}/p11_p12_rapor.txt")


if __name__ == "__main__":
    main()
