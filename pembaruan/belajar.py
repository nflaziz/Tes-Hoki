"""Belajar dari prediksi yang benar-benar tayang.

Dasar: peluang sebelum koreksi yang tersimpan di catatan.json, beserta hasil laganya.
Koreksi ditarik kuat ke "tanpa koreksi" (ridge), dan hanya dipakai kalau
1. sudah ada minimal MIN laga selesai, dan
2. koreksi yang dilatih dari 70% laga terlama lebih baik di 30% laga terbaru.
Semua laga dipakai, bukan hanya yang direkomendasikan, supaya tidak bias.
"""
import csv
import numpy as np
from scipy.optimize import minimize

MIN, RIDGE, AMBANG = 200, 200., .001


def _soft(q, P):
    f = np.log(np.clip(P, 1e-6, 1))
    z = np.c_[q[0] * (f[:, 0] - f[:, 1]) + q[1], np.zeros(len(f)), q[0] * (f[:, 2] - f[:, 1]) + q[2]]
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def _biner(q, P):
    p = np.clip(P[:, 0], 1e-6, 1 - 1e-6)
    v = 1 / (1 + np.exp(-(q[0] * np.log(p / (1 - p)) + q[1])))
    return np.c_[v, 1 - v]


def _rugi(P, y):
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-9, 1))


class Koreksi:
    def __init__(self, P, y, jenis):
        """P: peluang tayang urut waktu. y: indeks hasil."""
        self.f, q0 = (_soft, np.array([1., 0, 0])) if jenis == 'hasil' else (_biner, np.array([1., 0]))
        self.q, self.n, self.aktif, self.dasar, self.baru = q0, len(y), False, None, None
        if len(y) < MIN:
            return
        P, y = np.asarray(P, float), np.asarray(y, int)
        latih = lambda a, b: minimize(lambda q: _rugi(self.f(q, a), b).sum() + RIDGE * ((q - q0) ** 2).sum(), q0, method='L-BFGS-B').x
        k = int(.7 * len(y))
        self.dasar = float(_rugi(P[k:], y[k:]).mean())
        self.baru = float(_rugi(self.f(latih(P[:k], y[:k]), P[k:]), y[k:]).mean())
        if self.baru < self.dasar - AMBANG:
            self.aktif, self.q = True, latih(P, y)

    def __call__(self, p):
        return self.f(self.q, np.asarray(p, float)[None])[0] if self.aktif else np.asarray(p, float)

    def status(self):
        r = lambda v: None if v is None else round(v, 5)
        return dict(n=self.n, min=MIN, aktif=self.aktif, dasar=r(self.dasar), koreksi=r(self.baru), q=[round(float(v), 4) for v in self.q])


def dari_catatan(catat):
    """Koreksi untuk menang/seri/kalah dan over/under dari semua laga yang sudah selesai."""
    L = sorted((x for x in catat.values() if x.get('hasil') and x.get('dasar')), key=lambda x: x['kick'])
    yh = [0 if a > b else 1 if a == b else 2 for a, b in (x['hasil'] for x in L)]
    G = [x for x in L if x.get('dasar_ou') is not None]
    return (Koreksi([x['dasar'] for x in L], yh, 'hasil'),
            Koreksi([[x['dasar_ou'], 1 - x['dasar_ou']] for x in G], [0 if sum(x['hasil']) > 2.5 else 1 for x in G], 'gol'))


# --- menu Pilihan ---
def tebakan(x, semua_garis):
    """Pilihan yang tampil di menu Pilihan untuk satu laga: (jenis, kode, peluang)."""
    if not x.get('odds'):
        return []
    w, g = x['web'], x.get('gol')
    out = [('menang', '1' if w[0] >= w[2] else '2', max(w[0], w[2]))]
    if g:
        for k, o in (('1.5', g['over15']), ('2.5', g['over']), ('3.5', g['over35'])):
            if semua_garis or k == '2.5':
                out.append(('gol', ('O' if o >= 100 - o else 'U') + k, max(o, 100 - o)))
    return out


def benar(kode, hasil):
    a, b = hasil
    if kode in '12':
        return a > b if kode == '1' else b > a
    return (a + b > float(kode[1:])) == (kode[0] == 'O')


def susun_parlay(laga, n):
    """Sama dengan susunan awal di website: separuh menang/kalah, separuh over/under, satu tebakan per laga."""
    A = sorted(((p, x['kick'], c, j, k) for c, x in laga.items() for j, k, p in tebakan(x, True)), key=lambda r: (-r[0], r[1]))
    pakai, L, sisa = set(), [], dict(menang=(n + 1) // 2, gol=n // 2)
    while sum(sisa.values()):
        j = 'menang' if sisa['menang'] >= sisa['gol'] else 'gol'
        r = next((r for r in A if r[3] == j and r[2] not in pakai), None)
        if r is None:
            return None
        pakai.add(r[2]); L.append([r[2], r[4], r[0]]); sisa[j] -= 1
    return L


def nilai_pilihan(catat, parlay):
    """Ringkasan hasil nyata tiap kategori di menu Pilihan."""
    out = []
    S = [x for x in catat.values() if x.get('hasil')]
    for id_, nama, lo, hi in (('tinggi', '66% ke atas', 66, 100), ('sedang', '55–65%', 55, 65)):
        for j, t in (('menang', 'Menang/kalah'), ('gol', 'Over/under 2,5')):
            z = [(p, benar(k, x['hasil'])) for x in S for jj, k, p in tebakan(x, False) if jj == j and lo <= p <= hi]
            out.append(dict(kategori=nama, jenis=t, n=len(z), tepat=sum(b for _, b in z), janji=round(sum(p for p, _ in z) / len(z), 1) if z else None))
    for n in ('8', '10', '12', '15'):
        z = []
        for h in parlay.values():
            L = h.get(n)
            if L and all(c in catat and catat[c].get('hasil') for c, _, _ in L):
                z.append((float(np.prod([p / 100 for _, _, p in L])), all(benar(k, catat[c]['hasil']) for c, k, _ in L)))
        out.append(dict(kategori=f'Parlay {n} tim', jenis='Semua tepat', n=len(z), tepat=sum(b for _, b in z), janji=round(100 * sum(p for p, _ in z) / len(z), 1) if z else None))
    return out


def arsip_odds(berkas, baris):
    """Tambahkan odds yang berubah sejak pembaruan sebelumnya. Arsip ini tidak pernah ditimpa."""
    kepala = ['waktu', 'laga', 'mulai', 'tuan', 'seri', 'tamu', 'garis', 'over']
    akhir = {}
    if berkas.exists():
        with open(berkas, newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                akhir[r['laga']] = [r[k] for k in kepala[3:]]
    baru = [r for r in baris if akhir.get(r[1]) != [str(v) for v in r[3:]]]
    ada = berkas.exists()
    berkas.parent.mkdir(exist_ok=True)
    with open(berkas, 'a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        if not ada:
            w.writerow(kepala)
        w.writerows(baru)
    return len(baru)
