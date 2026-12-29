"""Ambil data terbaru, latih ulang model, lalu tulis index.html.

Kalau data tidak lengkap atau hasilnya janggal, skrip berhenti dengan galat
dan index.html yang lama tidak disentuh.

Model sendiri = Dixon-Coles dari gol, Dixon-Coles dari campuran gol, xG, dan tembakan,
serta Elo. Peluang utama = odds bandar yang dikoreksi, ditambah model sendiri dengan
bobot yang dihitung ulang tiap pembaruan. Bobotnya nol selama model tidak menambah
ketepatan. Laga yang belum punya odds memakai model sendiri saja.
"""
import datetime as dt, difflib, io, json, sys, time, unicodedata, urllib.error, urllib.request, gzip
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from model import fit_dc, dc_prob, walk_dc, elo, roster, res, ll
from nama_tim import M, SHOW, FPL, XG
from skor import ringkas
import belajar

DIR = Path(__file__).resolve().parent
CACHE = DIR / 'cache'
KELUARAN = DIR.parent / 'index.html'
RINGKAS = DIR / 'ringkasan.json'
CATATAN = DIR / 'catatan.json'
PARLAY = DIR / 'parlay.json'
BELAJAR = DIR / 'belajar.json'

# Setelan dipilih dari musim 2021-24 di tujuh liga, lalu diuji di musim 2024-25 ke atas.
GOL = (.002, 3)                  # peluruhan waktu, ridge
CAMPUR = (.004, 1)
W_GOL, W_TEMBAK, W_XG = .25, .25, .5
C = .1
ARSIP_XG = {'E0': 'epl', 'SP1': 'la-liga', 'I1': 'serie-a', 'D1': 'bundesliga', 'F1': 'ligue-1'}
LIGA = {'E0': ('Liga Inggris', 'eng.1'), 'SP1': ('La Liga', 'esp.1'), 'I1': ('Serie A', 'ita.1'),
        'D1': ('Bundesliga', 'ger.1'), 'F1': ('Ligue 1', 'fra.1'), 'N1': ('Eredivisie', 'ned.1'),
        'P1': ('Primeira Liga', 'por.1')}
MULAI, UJI = 2014, 2024          # musim pertama data, musim pertama rekam jejak
HARI = 'Sen Sel Rab Kam Jum Sab Min'.split()
BULAN = 'Jan Feb Mar Apr Mei Jun Jul Agu Sep Okt Nov Des'.split()
WIB = dt.timedelta(hours=7)
kode = lambda t: f'{t % 100:02d}{(t + 1) % 100:02d}'
tgl = lambda d: f'{d.day} {BULAN[d.month - 1]}'
tampil = lambda t: SHOW.get(t, t)


def ambil(url, coba=4):
    for k in range(coba):
        try:
            q = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0', 'Accept-Encoding': 'gzip'})
            with urllib.request.urlopen(q, timeout=40) as r:
                b = r.read()
            return gzip.decompress(b) if b[:2] == b'\x1f\x8b' else b
        except urllib.error.HTTPError as e:
            if e.code == 404 or k == coba - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if k == coba - 1:
                raise
        time.sleep(5 * (k + 1))


def musim_kini(now):
    return now.year if now.month >= 8 else now.year - 1


def muat_liga(l, th):
    R = []
    for t in range(MULAI, th + 1):
        f = CACHE / f'{l}_{kode(t)}.csv'
        if t < th and f.exists():
            b = f.read_bytes()
        else:
            try:
                b = ambil(f'https://football-data.co.uk/mmz4281/{kode(t)}/{l}.csv')
            except urllib.error.HTTPError as e:
                if t == th and e.code == 404:
                    return None          # musim baru belum tersedia
                raise
            if t < th:
                CACHE.mkdir(exist_ok=True)
                f.write_bytes(b)
        x = pd.read_csv(io.BytesIO(b), encoding='utf-8-sig', encoding_errors='replace', on_bad_lines='skip')
        if 'HomeTeam' not in x or 'FTHG' not in x:
            raise SystemExit(f'Format data {l} {kode(t)} tidak dikenali')
        x = x.dropna(subset=['HomeTeam', 'AwayTeam', 'FTHG', 'FTAG'])
        q = lambda *c: next((pd.to_numeric(x[k], errors='coerce') for k in c if k in x), np.nan)
        R.append(pd.DataFrame(dict(
            season=kode(t), date=pd.to_datetime(x.Date, dayfirst=True, format='mixed'),
            home=x.HomeTeam.str.strip(), away=x.AwayTeam.str.strip(),
            hg=x.FTHG.astype(float), ag=x.FTAG.astype(float), hs=q('HST'), as_=q('AST'), hx=q('HxG'), ax=q('AxG'),
            oh=q('AvgH', 'BbAvH'), od=q('AvgD', 'BbAvD'), oa=q('AvgA', 'BbAvA'))))
    d = pd.concat(R)
    if d.duplicated(['season', 'home', 'away']).any():
        raise SystemExit(f'Ada laga ganda di data {l}')
    d = tambah_xg(d, l)
    return d.sort_values(['date', 'home'], kind='stable').reset_index(drop=True)


def tambah_xg(d, l):
    """xG musim 2017-18 sampai 2025-26 dari arsip Understat. Musim berikutnya dari Football-Data."""
    if l not in ARSIP_XG:
        return d
    F = []
    for t in range(2017, 2026):
        f = CACHE / f'xg_{l}_{kode(t)}.csv'
        if not f.exists():
            try:
                b = ambil(f'https://www.xgtables.io/history/{ARSIP_XG[l]}/{t}/fixtures.csv')
                x = pd.read_csv(io.BytesIO(b))
                x.loc[x.totals_unreliable.astype(str).str.lower() == 'true', ['home_xg', 'away_xg']] = np.nan
                x = x[['home', 'away', 'home_xg', 'away_xg']]
            except Exception as e:
                print(f'::warning::Arsip xG {l} {kode(t)} tidak bisa diambil, memakai tembakan sebagai gantinya: {e}')
                continue
            CACHE.mkdir(exist_ok=True)
            x.to_csv(f, index=False)
        F.append(pd.read_csv(f).assign(season=kode(t)))
    if not F:
        return d
    F = pd.concat(F)
    F['home'], F['away'] = F.home.replace(XG), F.away.replace(XG)
    d = d.merge(F.drop_duplicates(['season', 'home', 'away']), how='left', on=['season', 'home', 'away'])
    d['hx'], d['ax'] = d.hx.fillna(d.home_xg), d.ax.fillna(d.away_xg)
    return d.drop(columns=['home_xg', 'away_xg'])


def campur(d):
    """Gabungkan gol, tembakan tepat sasaran, dan xG. Data yang kosong diganti komponen lain."""
    ks = d.hs.notna() & d.as_.notna()
    kx = d.hx.notna() & d.ax.notna()
    r = (d.hg[ks].sum() + d.ag[ks].sum()) / (d.hs[ks].sum() + d.as_[ks].sum())
    e = d.copy()
    for g, s, x in (('hg', 'hs', 'hx'), ('ag', 'as_', 'ax')):
        t = np.where(ks, r * d[s], d[g])
        e[g] = np.where(kx, W_GOL * d[g] + W_TEMBAK * t + W_XG * d[x], .5 * d[g] + .5 * t)
    return e


fitur = lambda P: np.c_[np.log(P[:, 0] / P[:, 1]), np.log(P[:, 2] / P[:, 1])]


def dari_odds(O):
    """Odds desimal -> peluang tanpa margin bandar."""
    q = 1 / np.asarray(O, float)
    return q / q.sum(1, keepdims=True)


class Penggabung:
    """Regresi logistik multinomial dengan konstanta per liga."""
    def __init__(self, X, liga, y):
        self.m = LogisticRegression(C=C, max_iter=4000).fit(self.x(X, liga), y)

    @staticmethod
    def x(X, liga):
        return np.c_[X, (np.asarray(liga)[:, None] == np.array(list(LIGA))[None]).astype(float)]

    def __call__(self, X, liga):
        return self.m.predict_proba(self.x(X, liga))


class Gabungan:
    """log peluang = a * odds + b * model + koreksi, dengan a dan b tidak boleh negatif.

    Bobot negatif membuat hasil keluar dari rentang odds dan model, jadi dilarang.
    """
    def __init__(self, PO, PM, y):
        o, m, n = fitur(PO), fitur(PM), np.arange(len(y))
        self.q = minimize(lambda q: -np.log(self.hitung(q, o, m)[n, y]).mean(), [.9, .1, 0, 0], method='L-BFGS-B',
                          bounds=[(0, None)] * 2 + [(None, None)] * 2).x
        self.bobot_model = float(self.q[1] / self.q[:2].sum())

    @staticmethod
    def hitung(q, o, m):
        z = np.c_[q[0] * o[:, 0] + q[1] * m[:, 0] + q[2], np.zeros(len(o)), q[0] * o[:, 1] + q[1] * m[:, 1] + q[3]]
        e = np.exp(z - z.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def __call__(self, PO, PM):
        return self.hitung(self.q, fitur(PO), fitur(PM))


def persen(v):
    v = np.array(v) * 100
    f = np.floor(v).astype(int)
    for k in np.argsort(-(v - f))[:100 - f.sum()]:
        f[k] += 1
    return f.tolist()


def polos(s):
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode().lower()
    return ' '.join(w for w in s.replace('.', ' ').split() if w not in ('fc', 'ac', 'as', 'sc', 'cd', 'cf', 'sv', '1'))


def cocokkan(nama, tim):
    """Nama ESPN -> nama Football-Data. Tim promosi dicocokkan lewat kemiripan nama."""
    if nama in M and M[nama][0] in tim:
        return M[nama][0]
    if nama in tim:
        return nama
    p = {polos(t): t for t in tim}
    m = difflib.get_close_matches(polos(nama), p, 1, .75)
    return p[m[0]] if m else None


def des(v):
    """Odds Amerika -> desimal."""
    v = str(v).upper().replace('+', '')
    v = 100. if v in ('EVEN', 'EV') else float(v)
    return 1 + (v / 100 if v > 0 else 100 / -v)


def baca_total(q):
    """(garis, peluang over) dari odds over/under, hanya untuk garis setengah seperti 2,5."""
    try:
        z = [q['total'][k].get('close') or q['total'][k]['open'] for k in ('over', 'under')]
        garis = float(str(z[0]['line']).lstrip('oO'))
        a, b = 1 / des(z[0]['odds']), 1 / des(z[1]['odds'])
    except (KeyError, TypeError, ValueError, ZeroDivisionError, AttributeError):
        return None
    return (garis, a / (a + b)) if garis % 1 == .5 and 1 < a + b < 1.25 else None


def baca_odds(c):
    """Odds menang-seri-kalah dan over/under dari ESPN, atau None kalau tidak wajar."""
    for q in c.get('odds') or []:
        try:
            m = q['moneyline']
            z = [m[k].get('close') or m[k]['open'] for k in ('home', 'away')]
            seri = q['drawOdds']['moneyLine'] if q.get('drawOdds') else (m['draw'].get('close') or m['draw']['open'])['odds']
            o = (des(z[0]['odds']), des(seri), des(z[1]['odds']))
        except (KeyError, TypeError, ValueError, ZeroDivisionError, AttributeError):
            continue
        if min(o) > 1 and 1 < sum(1 / v for v in o) < 1.25:
            return o, baca_total(q)
    return None


def jadwal_espn(es, now, tim):
    ev = {}
    for k in (0, 1):
        t = now.year * 12 + now.month - 1 + k
        j = json.loads(ambil(f'https://site.api.espn.com/apis/site/v2/sports/soccer/{es}/scoreboard?dates={t // 12}{t % 12 + 1:02d}'))
        ev.update({x['id']: x for x in j.get('events', [])})
    out, odds = [], {}
    for x in ev.values():
        c = x['competitions'][0]
        if x['status']['type']['state'] != 'pre' or not c.get('timeValid', True) or x['status']['type']['name'] != 'STATUS_SCHEDULED':
            continue
        n = {z['homeAway']: z['team']['displayName'] for z in c['competitors']}
        h, a = (cocokkan(n[s], tim) for s in ('home', 'away'))
        if h and a and h != a:
            out.append((dt.datetime.fromisoformat(x['date'][:16]), h, a))
            o = baca_odds(c)
            if o:
                odds[h, a] = o
        else:
            print(f'::warning::Nama tim belum dikenali, laga dilewati: {n}')
    return out, odds


POS = {1: 'Kiper', 2: 'Bek', 3: 'Gelandang', 4: 'Penyerang'}
STATUS = {'i': 'Cedera', 's': 'Skorsing', 'd': 'Diragukan', 'n': 'Tidak tersedia'}
ING = dict(zip('Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(), range(1, 13)))


def tanggal_kembali(berita, now):
    for pola in ('Expected back ', 'Suspended until '):
        if pola in berita:
            w = berita.split(pola)[1].replace('.', ' ').split()
            if len(w) > 1 and w[0].isdigit() and w[1][:3] in ING:
                b = ING[w[1][:3]]
                t = now.year + (1 if b < now.month - 6 else -1 if b > now.month + 6 else 0)
                try:
                    return dt.date(t, b, int(w[0]))
                except ValueError:
                    return None
    return None


def data_fpl(now):
    """Jadwal, cedera, dan nilai dampak pemain Liga Inggris."""
    api = 'https://fantasy.premierleague.com/api/'
    b = json.loads(ambil(api + 'bootstrap-static/'))
    fx = json.loads(ambil(api + 'fixtures/'))
    T = {t['id']: FPL.get(t['name'], t['name']) for t in b['teams']}
    lalu = {t: [f for f in sorted((f for f in fx if f['finished'] and f['kickoff_time'] and t in (f['team_h'], f['team_a'])),
                                  key=lambda f: f['kickoff_time'])][-8:] for t in T}
    starter = {}
    for g in sorted({f['event'] for v in lalu.values() for f in v if f['event']}):
        for x in json.loads(ambil(f'{api}event/{g}/live/'))['elements']:
            ids = [z['fixture'] for z in x['explain']]
            starter.setdefault(x['id'], []).append((ids, x['stats'].get('starts', 0)))
    R = []
    for x in b['elements']:
        if x['status'] == 'u' or x['element_type'] not in POS:
            continue
        F8 = {f['id'] for f in lalu[x['team']]}
        s = sum(min(n, len(F8 & set(i))) for i, n in starter.get(x['id'], []))
        k = tanggal_kembali(x['news'] or '', now)
        R.append(dict(pid=x['id'], pemain=x['web_name'], tim=T[x['team']], posisi=POS[x['element_type']], menit=x['minutes'],
                      starter8=int(s), bps=x['bps'], gol=x['goals_scored'], assist=x['assists'],
                      xgi=round(float(x['expected_goals']) + float(x['expected_assists']), 2), st=x['status'],
                      peluang=int(x['chance_of_playing_next_round'] or 0), tk=k, kembali=tgl(k) if k else ''))
    R = pd.DataFrame(R)
    # Skor kontribusi per 90 menit, ditarik ke rata-rata posisi untuk menit bermain yang sedikit.
    rata = R.groupby('posisi').bps.sum() / R.groupby('posisi').menit.sum().clip(lower=1)
    R['v'] = (R.bps + 900 * R.posisi.map(rata)) / (R.menit + 900) * 90
    cukup = R.menit >= 450
    R['dampak'] = (R[cukup].groupby('posisi').v.rank(pct=True) * 100).round()
    ab = R[R.st.isin(list(STATUS))].copy()
    ab['status'] = ab.st.map(STATUS)
    ab = ab.sort_values(['starter8', 'menit'], ascending=False)
    baris = lambda f, c: json.loads(f[c].to_json(orient='records'))
    absen = baris(ab[(ab.starter8 > 0) | (ab.menit >= 270)], ['pid', 'pemain', 'tim', 'posisi', 'status', 'peluang', 'kembali', 'starter8', 'menit', 'dampak'])
    pemain = baris(R[cukup].sort_values(['dampak', 'v'], ascending=False), ['pid', 'pemain', 'tim', 'posisi', 'dampak', 'menit', 'starter8', 'gol', 'assist', 'xgi'])
    jad = [(dt.datetime.fromisoformat(f['kickoff_time'][:16]), T[f['team_h']], T[f['team_a']])
           for f in fx if f['kickoff_time'] and not f['finished'] and not f['started']]

    def inti(t, hari):
        q = ab[(ab.tim == t) & (ab.starter8 >= 4)]
        return [r.pemain for r in q.itertuples() if not (r.st == 's' and r.tk is not None and r.tk == r.tk and r.tk <= hari)]
    return jad, absen, pemain, inti


def isi_hasil(catat, l, d, now):
    """Lengkapi catatan dengan skor akhir. Catatan yang sudah berisi hasil tidak diubah."""
    kini = (now + WIB).strftime('%Y-%m-%dT%H:%M')
    skor = {(m.season, m.home, m.away): [int(m.hg), int(m.ag)] for m in d.itertuples()}
    for c, x in catat.items():
        q = c.split('|')
        if q[0] == l and 'hasil' not in x and x['kick'] < kini and tuple(q[1:]) in skor:
            x['hasil'] = skor[tuple(q[1:])]


def main():
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    th = musim_kini(now)
    kini = kode(th)
    uji_m = [kode(t) for t in range(UJI, th + 1)]
    semua = {l: muat_liga(l, th) for l in LIGA}
    if any(d is None or (d.season == kini).sum() < 1 for d in semua.values()):
        print(f'::notice::Data musim {kini} belum tersedia di semua liga. Website tidak diubah.')
        return
    lama = json.loads(RINGKAS.read_text()) if RINGKAS.exists() else {}
    jad_e0, absen, pemain, inti = data_fpl(now)
    laga, tim, riw, uji, kal, gab, jumlah = [], [], [], [], [], [], {}

    # Langkah 1: hitung model dasar di tiap liga
    B, X = {}, []
    for l, (nm, es) in LIGA.items():
        d = semua[l]
        cur = d[d.season == kini]
        jumlah[nm] = len(cur)
        if lama.get('musim') == kini and len(cur) < lama['laga'].get(nm, 0):
            raise SystemExit(f'Jumlah laga {nm} berkurang dari {lama["laga"][nm]} ke {len(cur)}')
        S = sorted(d.season.unique())
        y, e, (el, R) = res(d), campur(d), elo(d, 20, 30, 0)
        g, m = walk_dc(d, S[3:], *GOL), walk_dc(e, S[3:], *CAMPUR)
        i = g.index
        O = d.loc[i, ['oh', 'od', 'oa']].values
        ada = np.isfinite(O).all(1) & (np.nan_to_num(O) > 1).all(1)
        pasar = np.full((len(i), 3), np.nan)
        pasar[ada] = dari_odds(O[ada])
        F = np.c_[fitur(g.loc[i].values), fitur(m.loc[i].values), el[i].values / 200]
        B[l] = dict(d=d, e=e, y=y, R=R, cur=cur)
        X.append((np.full(len(i), l), i.values, d.season[i].values, y[i], F, pasar))
        print(f'{nm}: {len(cur)} laga musim ini, terakhir {cur.date.max().date()}', flush=True)
    Lg, Ix, Ms, Y, F, Pasar = (np.concatenate(z) for z in zip(*X))
    ada = np.isfinite(Pasar[:, 0])

    # Langkah 2: rekam jejak, tiap musim hanya memakai musim sebelumnya
    PM = np.full((len(F), 3), np.nan)
    PG = PM.copy()
    for s in sorted(set(Ms))[2:]:
        t, i = Ms < s, Ms == s
        PM[i] = Penggabung(F[t], Lg[t], Y[t])(F[i], Lg[i])
    siap = ada & np.isfinite(PM[:, 0])
    for s in uji_m:
        t, i = siap & (Ms < s), siap & (Ms == s)
        PG[Ms == s] = PM[Ms == s]
        PG[i] = Gabungan(Pasar[t], PM[t], Y[t])(Pasar[i], PM[i])
    # untuk laga mendatang, semua laga yang sudah selesai ikut dilatih, termasuk musim ini
    model_sendiri = Penggabung(F, Lg, Y)
    t = siap
    model_gabung = Gabungan(Pasar[t], PM[t], Y[t])
    print(f'Bobot odds {model_gabung.q[0]:.3f}, bobot model {model_gabung.q[1]:.3f}', flush=True)

    catat = json.loads(CATATAN.read_text(encoding='utf-8')) if CATATAN.exists() else {}
    parlay = json.loads(PARLAY.read_text(encoding='utf-8')) if PARLAY.exists() else {}
    for l in LIGA:                       # isi hasil dulu supaya langsung ikut dipelajari
        isi_hasil(catat, l, semua[l], now)
    kor, kor_ou = belajar.dari_catatan(catat)
    print(f'Belajar dari hasil nyata: {kor.n} laga, koreksi hasil {"aktif" if kor.aktif else "belum aktif"}, koreksi gol {"aktif" if kor_ou.aktif else "belum aktif"}')
    arsip = []

    # Langkah 3: kekuatan tim, klasemen, dan laga berikutnya
    for l, (nm, es) in LIGA.items():
        d, e, y, R, cur = (B[l][k] for k in ('d', 'e', 'y', 'R', 'cur'))
        ro = roster(d)
        S = sorted(ro)
        T = ro[kini] | set(cur.away)
        hari = pd.Timestamp((now + WIB).date())

        def latih(data, xi, lam):
            tr = data[(data.date >= hari - pd.Timedelta(days=1460)) & (data.date < hari)]
            return fit_dc(tr, hari, sorted(set(tr.home) | set(tr.away) | T), xi, lam, T - ro[S[-2]])
        ig, pg = latih(d, *GOL)
        ix, p = latih(e, *CAMPUR)
        n, mu = len(ix), p[2 * len(ix)]

        tb = {t: dict(main=0, poin=0, gm=0, gk=0, s=0., f=[]) for t in T}
        for m in cur.itertuples():
            for t, g, k, s in ((m.home, m.hg, m.ag, m.hs), (m.away, m.ag, m.hg, m.as_)):
                w = tb[t]
                w['main'] += 1; w['gm'] += int(g); w['gk'] += int(k); w['s'] += 0 if s != s else s
                w['poin'] += 3 if g > k else int(g == k)
                w['f'].append('M' if g > k else 'S' if g == k else 'K')
        form = {t: ' '.join(w['f'][-5:]) for t, w in tb.items()}
        for k, (t, w) in enumerate(sorted(tb.items(), key=lambda x: (-x[1]['poin'], x[1]['gk'] - x[1]['gm'], -x[1]['gm'], x[0])), 1):
            tim.append(dict(liga=nm, posisi=k, tim=tampil(t), main=w['main'], selisih=w['gm'] - w['gk'], poin=w['poin'], form=form[t],
                            elo=round(R[t]), serang=round(float(np.exp(mu + p[ix[t]])), 2), bertahan=round(float(np.exp(mu - p[n + ix[t]])), 2),
                            sot=round(w['s'] / max(w['main'], 1), 1)))

        jad, odds = jadwal_espn(es, now, T)
        if l == 'E0':
            jad = jad_e0
        cnt, nu, no = {t: 0 for t in T}, 0, 0
        for u, h, a in sorted(f for f in jad if f[0] > now):
            if h not in T or a not in T:
                print(f'::warning::{nm}: laga {h} v {a} dilewati, tim belum dikenali')
                continue
            g = cnt[h] = cnt[a] = max(cnt[h], cnt[a]) + 1
            if g > 2:
                continue
            nu += 1
            k = u + WIB
            f = np.c_[fitur(np.array([dc_prob(ig, pg, h, a)])), fitur(np.array([dc_prob(ix, p, h, a)])), (R[h] - R[a] + 30) / 200]
            pm = model_sendiri(f, [l])
            vm = persen(pm[0])
            v, vo, gol, awal, o25 = vm, None, None, None, None
            if (h, a) in odds:
                o3, total = odds[h, a]
                po = dari_odds([o3])
                vo, no = persen(po[0]), no + 1
                awal = model_gabung(po, pm)[0]
                pg_ = kor(awal)
                v = persen(pg_)
                gol = ringkas(pg_, total[1], total[0]) if total else None
                o25 = gol['o25'] if gol else None
                if gol and kor_ou.aktif:
                    gol = ringkas(pg_, float(kor_ou([o25, 1 - o25])[0]), 2.5) or gol
                arsip.append([(now + WIB).strftime('%Y-%m-%dT%H:%M'), f'{l}|{kini}|{h}|{a}', k.strftime('%Y-%m-%dT%H:%M'), *[round(float(q), 3) for q in o3],
                              total[0] if total else '', round(float(total[1]), 4) if total else ''])
            j = int(np.argmax(v))
            nama = [tampil(h), 'Seri', tampil(a)]
            # Tertimpa selama laga belum mulai, lalu membeku di prediksi terakhir sebelum kick-off.
            catat[f'{l}|{kini}|{h}|{a}'] = dict(liga=nm, kick=k.strftime('%Y-%m-%dT%H:%M'), pada=(now + WIB).strftime('%Y-%m-%dT%H:%M'),
                                                tuan=nama[0], tamu=nama[2], web=v, model=vm, odds=vo, gol=gol,
                                                dasar=[round(float(q), 5) for q in awal] if awal is not None else None, dasar_ou=o25)
            x = (inti(h, k.date()), inti(a, k.date())) if l == 'E0' else None
            laga.append(dict(id=f'{l}-{nu}', liga=nm, putaran=g, kick=k.strftime('%Y-%m-%dT%H:%M'), hari=f'{HARI[k.weekday()]}, {tgl(k)}',
                             jam=k.strftime('%H.%M'), tuan=nama[0], tamu=nama[2], p1=v[0], px=v[1], p2=v[2],
                             m1=vm[0], mx=vm[1], m2=vm[2], o1=vo[0] if vo else None, ox=vo[1] if vo else None, o2=vo[2] if vo else None,
                             lm=gol['lm'] if gol else None, skor=gol['skor'] if gol else None, ps=gol['ps'] if gol else None,
                             over=gol['over'] if gol else None, over15=gol['over15'] if gol else None, over35=gol['over35'] if gol else None,
                             u15=100 - gol['over15'] if gol else None, u25=100 - gol['over'] if gol else None, u35=100 - gol['over35'] if gol else None,
                             btts=gol['btts'] if gol else None,
                             beda=bool(vo) and int(np.argmax(vm)) != int(np.argmax(vo)),
                             unggul=nama[j], peluang=v[j],
                             yakin='Kuat' if v[j] >= 60 else 'Sedang' if v[j] >= 50 else 'Tipis', elo1=round(R[h]), elo2=round(R[a]),
                             form1=form[h], form2=form[a], absen1=len(x[0]) if x else None, absen2=len(x[1]) if x else None,
                             nama1=', '.join(x[0]) if x else '', nama2=', '.join(x[1]) if x else ''))
        print(f'{nm}: {nu} laga diprediksi, {no} dengan odds', flush=True)

        z = (Lg == l) & np.isin(Ms, uji_m)
        q = z & ada                      # hanya laga yang punya odds, supaya perbandingannya adil
        gab.append((nm, PG[q].argmax(1), PM[q].argmax(1), Pasar[q].argmax(1), Y[q], Ms[q] == kini, PG[q].max(1)))
        for k in np.where(z & (Ms == kini))[0][::-1]:
            v, m = PG[k], d.loc[Ix[k]]
            j = int(v.argmax())
            riw.append(dict(no=f'{l}{Ix[k]}', liga=nm, urut=m.date.strftime('%Y-%m-%d'), tgl=tgl(m.date), tuan=tampil(m.home),
                            skor=f'{int(m.hg)}-{int(m.ag)}', tamu=tampil(m.away), tebakan=[tampil(m.home), 'Seri', tampil(m.away)][j],
                            peluang=round(float(v[j]) * 100), hasil='Tepat' if j == Y[k] else 'Meleset'))

    gab.insert(0, ('Semua liga', *[np.concatenate(z) for z in list(zip(*gab))[1:]]))
    r1 = lambda q: float(round(100 * q.mean(), 1)) if len(q) else 0.
    for nm, V, MV, OV, Y, ini, mx in gab:
        for lk, m in (('semua', np.ones(len(Y), bool)), ('ini', ini)):
            uji.append(dict(id=f'{nm}-{lk}', liga=nm, lingkup=lk, laga=int(m.sum()), gabung=r1((V == Y)[m]), model=r1((MV == Y)[m]), bandar=r1((OV == Y)[m]), kandang=r1((Y == 0)[m])))
        for lo, hi, t in ((0, .4, 'Di bawah 40%'), (.4, .5, '40–49%'), (.5, .6, '50–59%'), (.6, .7, '60–69%'), (.7, 1.1, '70% ke atas')):
            m = (mx >= lo) & (mx < hi)
            if m.any():
                kal.append(dict(id=f'{nm}-{t}', liga=nm, kelompok=t, laga=int(m.sum()), janji=r1(mx[m]), nyata=r1((V == Y)[m])))
    for k in ('gabung', 'model'):
        if not 45 <= uji[0][k] <= 62:
            raise SystemExit(f'Ketepatan {k} janggal: {uji[0][k]}%')
    if any(r['p1'] + r['px'] + r['p2'] != 100 or min(r['p1'], r['px'], r['p2']) < 0 for r in laga):
        raise SystemExit('Ada peluang yang tidak berjumlah 100%')
    laga.sort(key=lambda r: (r['kick'], r['liga']))
    riw.sort(key=lambda r: r['urut'], reverse=True)
    buku = []
    for c, x in catat.items():
        if x['kick'] > (now + WIB).strftime('%Y-%m-%dT%H:%M'):
            continue
        t = dt.datetime.fromisoformat(x['kick'])
        j, hs = int(np.argmax(x['web'])), x.get('hasil')
        y = None if not hs else 0 if hs[0] > hs[1] else 1 if hs[0] == hs[1] else 2
        benar = lambda P: None if y is None or P is None else int(np.argmax(P)) == y
        g = x.get('gol')
        ou = None if not g else 'Over' if g['over'] >= 50 else 'Under'
        ouk = None if not g or not hs else (sum(hs) > 2.5) == (ou == 'Over')
        buku.append(dict(id=c, ou=ou, oup=max(g['over'], 100 - g['over']) if g else None, ouk=ouk,
                         oul='–' if not ou else ou if ouk is None else f'{ou}, ' + ('tepat' if ouk else 'meleset'), liga=x['liga'], urut=x['kick'], tgl=tgl(t), tuan=x['tuan'], tamu=x['tamu'], tebakan=[x['tuan'], 'Seri', x['tamu']][j],
                         peluang=x['web'][j], skor=f'{hs[0]}-{hs[1]}' if hs else None, web=benar(x['web']), model=benar(x['model']), bandar=benar(x['odds']),
                         hasil='Menunggu' if y is None else 'Tepat' if benar(x['web']) else 'Meleset'))
    buku.sort(key=lambda r: r['urut'], reverse=True)
    nyata = []
    for nm in ['Semua liga', *[v[0] for v in LIGA.values()]]:
        q = [r for r in buku if nm in ('Semua liga', r['liga'])]
        nyata.append(dict(liga=nm, **{k: [sum(bool(r[k]) for r in q if r[k] is not None), sum(r[k] is not None for r in q)] for k in ('web', 'model', 'bandar', 'ouk')}))
    buku = buku[:300]

    # parlay harian: dibekukan di pembaruan pertama setiap hari
    wib = (now + WIB).strftime('%Y-%m-%dT%H:%M')
    batas = (now + WIB + dt.timedelta(days=7)).strftime('%Y-%m-%dT%H:%M')
    depan = {c: x for c, x in catat.items() if wib < x['kick'] < batas and x['pada'] == wib}
    if wib[:10] not in parlay:
        L = {str(n): belajar.susun_parlay(depan, n) for n in (8, 10, 12, 15)}
        if any(L.values()):
            parlay[wib[:10]] = {k: v for k, v in L.items() if v}
    pilihan = belajar.nilai_pilihan(catat, parlay)
    n_arsip = belajar.arsip_odds(DIR / 'arsip' / f'odds-{kini}.csv', arsip)
    riw_b = json.loads(BELAJAR.read_text(encoding='utf-8')) if BELAJAR.exists() else {}
    riw_b[wib[:10]] = dict(hasil=kor.status(), gol=kor_ou.status())
    if catat and not sum(1 for x in catat.values() if x['kick'] > (now + WIB).strftime('%Y-%m-%dT%H:%M')) == len(laga):
        print('::warning::Ada prediksi tersimpan yang jadwalnya berubah')
    DATA = dict(catatan=buku, info=[dict(tersimpan=len(catat), mulai='29 Des 2026')], nyata=nyata, pilihan=pilihan, belajar=riw_b[wib[:10]], laga=laga, tim=tim, riwayat=riw, uji=uji, keyakinan=kal, absen=absen, pemain=pemain)
    w = now + WIB
    html = (DIR / 'templat.html').read_text(encoding='utf-8')
    for a, b in (('{{BOBOT}}', f'{100 * model_gabung.bobot_model:.0f}%'), ('{{TANGGAL}}', f'{tgl(w)} {w.year}'), ('{{WAKTU}}', f'{tgl(w)} {w.year} pukul {w:%H.%M}'),
                 ('/*DATA*/', json.dumps(DATA, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c'))):
        assert a in html, a
        html = html.replace(a, b)
    KELUARAN.write_text(html, encoding='utf-8')
    CATATAN.write_text(json.dumps(catat, ensure_ascii=False, indent=0) + '\n', encoding='utf-8')
    PARLAY.write_text(json.dumps(parlay, ensure_ascii=False, indent=0) + '\n', encoding='utf-8')
    BELAJAR.write_text(json.dumps(riw_b, indent=0) + '\n', encoding='utf-8')
    RINGKAS.write_text(json.dumps(dict(musim=kini, laga=jumlah), ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('Ketepatan:', uji[0])
    print(f'Catatan: {len(catat)} tersimpan, {sum("hasil" in x for x in catat.values())} sudah ada hasil, {n_arsip} odds baru diarsipkan, {len(parlay)} parlay harian')
    print(f'Selesai: {len(laga)} prediksi, {len(riw)} riwayat, {len(absen)} pemain absen')


if __name__ == '__main__':
    main()
