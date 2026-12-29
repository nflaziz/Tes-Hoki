"""Ambil data terbaru, latih ulang model, lalu tulis index.html.

Kalau data tidak lengkap atau hasilnya janggal, skrip berhenti dengan galat
dan index.html yang lama tidak disentuh.
"""
import datetime as dt, difflib, io, json, sys, time, unicodedata, urllib.error, urllib.request, gzip
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from model import fit_dc, dc_prob, walk_dc, elo, roster, res, ll
from nama_tim import M, SHOW, FPL

DIR = Path(__file__).resolve().parent
CACHE = DIR / 'cache'
KELUARAN = DIR.parent / 'index.html'
RINGKAS = DIR / 'ringkasan.json'

# Setelan dipilih dari Liga Inggris 2021-24 dan dipakai apa adanya di semua liga.
XI, LAM, BOBOT_GOL, C = .005, 1, .5, 1
LIGA = {'E0': ('Liga Inggris', None), 'SP1': ('La Liga', 'esp.1'), 'I1': ('Serie A', 'ita.1'),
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
            hg=x.FTHG.astype(float), ag=x.FTAG.astype(float), hs=q('HST'), as_=q('AST'),
            oh=q('AvgH', 'BbAvH'), od=q('AvgD', 'BbAvD'), oa=q('AvgA', 'BbAvA'))))
    d = pd.concat(R)
    if d.duplicated(['season', 'home', 'away']).any():
        raise SystemExit(f'Ada laga ganda di data {l}')
    return d.sort_values(['date', 'home'], kind='stable').reset_index(drop=True)


def campur_tembakan(d):
    """Gabungkan gol dengan tembakan tepat sasaran yang disetarakan ke gol."""
    k = d.hs.notna() & d.as_.notna()
    r = (d.hg[k].sum() + d.ag[k].sum()) / (d.hs[k].sum() + d.as_[k].sum())
    e = d.copy()
    e.loc[k, 'hg'] = BOBOT_GOL * d.hg[k] + (1 - BOBOT_GOL) * r * d.hs[k]
    e.loc[k, 'ag'] = BOBOT_GOL * d.ag[k] + (1 - BOBOT_GOL) * r * d.as_[k]
    return e


fitur = lambda P: np.c_[np.log(P[:, 0] / P[:, 1]), np.log(P[:, 2] / P[:, 1])]
kalibrasi = lambda P, y: LogisticRegression(C=C, max_iter=2000).fit(fitur(P), y)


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


def jadwal_espn(es, now, tim):
    ev = {}
    for k in (0, 1):
        t = now.year * 12 + now.month - 1 + k
        j = json.loads(ambil(f'https://site.api.espn.com/apis/site/v2/sports/soccer/{es}/scoreboard?dates={t // 12}{t % 12 + 1:02d}'))
        ev.update({x['id']: x for x in j.get('events', [])})
    out = []
    for x in ev.values():
        c = x['competitions'][0]
        if x['status']['type']['state'] != 'pre' or not c.get('timeValid', True) or x['status']['type']['name'] != 'STATUS_SCHEDULED':
            continue
        n = {z['homeAway']: z['team']['displayName'] for z in c['competitors']}
        h, a = (cocokkan(n[s], tim) for s in ('home', 'away'))
        if h and a and h != a:
            out.append((dt.datetime.fromisoformat(x['date'][:16]), h, a))
        else:
            print(f'::warning::Nama tim belum dikenali, laga dilewati: {n}')
    return out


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

    for l, (nm, es) in LIGA.items():
        d = semua[l]
        y, e, ro = res(d), campur_tembakan(d), roster(d)
        cur = d[d.season == kini]
        jumlah[nm] = len(cur)
        if lama.get('musim') == kini and len(cur) < lama['laga'].get(nm, 0):
            raise SystemExit(f'Jumlah laga {nm} berkurang dari {lama["laga"][nm]} ke {len(cur)}')
        S = sorted(ro)
        T = ro[kini] | set(cur.away)
        H = walk_dc(e, S[3:], XI, LAM)
        P = pd.concat([pd.DataFrame(kalibrasi(H[d.season[H.index].values < s].values, y[H.index[d.season[H.index].values < s]])
                                    .predict_proba(fitur(H[d.season[H.index].values == s].values)), index=H.index[d.season[H.index].values == s]) for s in uji_m])
        _, R = elo(d, 20, 30, 0)

        # kekuatan tim saat ini
        hari = pd.Timestamp((now + WIB).date())
        tr = e[(e.date >= hari - pd.Timedelta(days=1460)) & (e.date < hari)]
        tm = sorted(set(tr.home) | set(tr.away) | T)
        ix, p = fit_dc(tr, hari, tm, XI, LAM, T - ro[S[-2]])
        n, mu = len(tm), p[2 * len(tm)]
        t0 = H.index[d.season[H.index].values < kini]
        kl = kalibrasi(H.loc[t0].values, y[t0])

        # klasemen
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

        # dua laga berikutnya tiap tim
        jad = jad_e0 if l == 'E0' else jadwal_espn(es, now, T)
        cnt, nu = {t: 0 for t in T}, 0
        for u, h, a in sorted(f for f in jad if f[0] > now):
            if h not in T or a not in T:
                print(f'::warning::{nm}: laga {h} v {a} dilewati, tim belum dikenali')
                continue
            g = cnt[h] = cnt[a] = max(cnt[h], cnt[a]) + 1
            if g > 2:
                continue
            nu += 1
            k = u + WIB
            v = persen(kl.predict_proba(fitur(np.array([dc_prob(ix, p, h, a)])))[0])
            j = int(np.argmax(v))
            x = (inti(h, k.date()), inti(a, k.date())) if l == 'E0' else None
            laga.append(dict(id=f'{l}-{nu}', liga=nm, putaran=g, kick=k.strftime('%Y-%m-%dT%H:%M'), hari=f'{HARI[k.weekday()]}, {tgl(k)}',
                             jam=k.strftime('%H.%M'), tuan=tampil(h), tamu=tampil(a), p1=v[0], px=v[1], p2=v[2],
                             unggul=[tampil(h), 'Seri', tampil(a)][j], peluang=v[j],
                             yakin='Kuat' if v[j] >= 60 else 'Sedang' if v[j] >= 50 else 'Tipis', elo1=round(R[h]), elo2=round(R[a]),
                             form1=form[h], form2=form[a], absen1=len(x[0]) if x else None, absen2=len(x[1]) if x else None,
                             nama1=', '.join(x[0]) if x else '', nama2=', '.join(x[1]) if x else ''))

        # rekam jejak; laga tanpa odds dikeluarkan dari perbandingan
        O = 1 / d.loc[P.index, ['oh', 'od', 'oa']]
        ada = O.notna().all(axis=1).values
        ini = d.season[P.index].values == kini
        V = P.values
        gab.append((nm, V[ada].argmax(1), O.values[ada].argmax(1), y[P.index][ada], ini[ada], V[ada].max(1)))
        for k in P.index[ini][::-1]:
            v, m = P.loc[k].values, d.loc[k]
            j = int(v.argmax())
            riw.append(dict(no=f'{l}{k}', liga=nm, urut=m.date.strftime('%Y-%m-%d'), tgl=tgl(m.date), tuan=tampil(m.home),
                            skor=f'{int(m.hg)}-{int(m.ag)}', tamu=tampil(m.away), tebakan=[tampil(m.home), 'Seri', tampil(m.away)][j],
                            peluang=round(v[j] * 100), hasil='Tepat' if j == y[k] else 'Meleset'))
        print(f'{nm}: {len(cur)} laga musim ini, terakhir {cur.date.max().date()}, {nu} laga diprediksi, '
              f'tepat {100 * (V.argmax(1) == y[P.index]).mean():.1f}% dari {len(P)}', flush=True)

    gab.insert(0, ('Semua liga', *[np.concatenate(z) for z in list(zip(*gab))[1:]]))
    r1 = lambda q: float(round(100 * q.mean(), 1)) if len(q) else 0.
    for nm, V, OV, Y, ini, mx in gab:
        for lk, m in (('semua', np.ones(len(Y), bool)), ('ini', ini)):
            uji.append(dict(id=f'{nm}-{lk}', liga=nm, lingkup=lk, laga=int(m.sum()), model=r1((V == Y)[m]), bandar=r1((OV == Y)[m]), kandang=r1((Y == 0)[m])))
        for lo, hi, t in ((0, .4, 'Di bawah 40%'), (.4, .5, '40–49%'), (.5, .6, '50–59%'), (.6, .7, '60–69%'), (.7, 1.1, '70% ke atas')):
            m = (mx >= lo) & (mx < hi)
            if m.any():
                kal.append(dict(id=f'{nm}-{t}', liga=nm, kelompok=t, laga=int(m.sum()), janji=r1(mx[m]), nyata=r1((V == Y)[m])))
    # uji sekali jalan pada 29 Des 2026, tidak dihitung ulang
    for i, v in (('tanpa', 49.7), ('dengan', 50.1)):
        uji.append(dict(id=f'pemain-{i}', liga='Liga Inggris', lingkup='pemain', laga=930, model=v, bandar=None, kandang=None))

    if not 45 <= uji[0]['model'] <= 62:
        raise SystemExit(f'Ketepatan model janggal: {uji[0]["model"]}%')
    if any(r['p1'] + r['px'] + r['p2'] != 100 or min(r['p1'], r['px'], r['p2']) < 0 for r in laga):
        raise SystemExit('Ada peluang yang tidak berjumlah 100%')
    laga.sort(key=lambda r: (r['kick'], r['liga']))
    riw.sort(key=lambda r: r['urut'], reverse=True)
    DATA = dict(laga=laga, tim=tim, riwayat=riw, uji=uji, keyakinan=kal, absen=absen, pemain=pemain)
    w = now + WIB
    html = (DIR / 'templat.html').read_text(encoding='utf-8')
    for a, b in (('{{TANGGAL}}', f'{tgl(w)} {w.year}'), ('{{WAKTU}}', f'{tgl(w)} {w.year} pukul {w:%H.%M}'),
                 ('/*DATA*/', json.dumps(DATA, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c'))):
        assert a in html, a
        html = html.replace(a, b)
    KELUARAN.write_text(html, encoding='utf-8')
    RINGKAS.write_text(json.dumps(dict(musim=kini, laga=jumlah), ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(f'Selesai: {len(laga)} prediksi, {len(riw)} riwayat, {len(absen)} pemain absen')


if __name__ == '__main__':
    main()
