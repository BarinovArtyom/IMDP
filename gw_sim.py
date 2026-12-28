"""Прототип дискретно-событийной имитационной модели шаблона API Gateway.

Сравниваются две схемы:
  A - «агрегирование на шлюзе»: шлюз сам рассылает подзапросы к микросервисам
      и собирает ответ (Gateway Aggregation);
  B - «разгрузка шлюза»: шлюз выполняет только сквозные функции (TLS, аутентификация,
      ограничение частоты, маршрутизация), а агрегирование вынесено на отдельный
      пул агрегаторов (Gateway Offloading). Суммарное число ядер в схемах одинаково.

Единицы: время - мс, интенсивность - запросов/с (внутри модели пересчитывается в 1/мс).
Модельное время продвигается от события к событию (принцип особых состояний).
Запуск:  python gw_sim.py verify|control|e1|e2|e3|e4|e5|e6|e7|plan|plot|all
"""
import heapq, math, random, json, sys, time
from collections import deque
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
import os
OUT = os.path.dirname(os.path.abspath(__file__)) + os.sep
RESULTS = os.path.join(OUT, "results")
FIGURES = os.path.join(OUT, "figures")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(FIGURES, exist_ok=True)

# параметры
BACKENDS = [  # имя, среднее время обслуживания, мс, число обработчиков
    ("Catalog", 10, 6), ("Pricing", 8, 6), ("Inventory", 12, 6), ("Reviews", 20, 8),
    ("Recs", 40, 14), ("Profile", 8, 5), ("Promo", 15, 6), ("Delivery", 25, 8)]

CLASSES = [  # имя, доля, число подзапросов M, агрегируемый?
    ("Главная", 0.25, 5, True), ("Карточка товара", 0.30, 4, True),
    ("Корзина", 0.15, 3, True), ("Одиночный вызов", 0.30, 1, False)]

P0 = dict(
    cores_total=6,       # всего ядер на шлюз (+ агрегаторы)
    cores_gw_B=2,        # из них на шлюзе в схеме B
    t_base=2.0,          # TLS + JWT + лимит запросов + маршрутизация, мс CPU
    t_disp=0.5,          # формирование и отправка одного подзапроса
    t_merge=1.5,         # разбор и слияние одного ответа
    t_ser=1.0,           # сериализация итогового ответа
    t_out=0.5,           # сжатие + TLS на выходе
    t_pass=0.6,          # транзитная передача ответа (без агрегирования)
    t_fwd=0.6,           # проксирование запроса агрегатору (схема B)
    t_in=0.6,            # приём запроса агрегатором (схема B)
    t_back=0.6,          # приём ответа от агрегатора на шлюзе (схема B)
    cv_cpu=0.3,          # коэф. вариации CPU-времени
    lan=0.5, cv_lan=0.3, # задержка одного перехода по ЦОД, мс
    cv_be=1.0,           # коэф. вариации времени сервиса (логнормальное)
    p_slow=0.01, k_slow=6.0,   # редкие «медленные» вызовы
    deadline=250.0,      # крайний срок агрегирования, мс
    slo=300.0,           # целевое время ответа, мс
    qmax=100,            # лимит очереди приёма на шлюзе / агрегаторе
    dM=0,                # сдвиг числа подзапросов агрегируемых классов
    p_simple=None,       # доля одиночных вызовов (None - из CLASSES)
    recs_k=1.0,          # множитель среднего времени сервиса Recs (замедление)
    fixed=None,          # (индекс класса, список сервисов) - для контрольных тестов
)

def class_probs(P):
    """Доли классов; при заданном p_simple агрегируемые классы сохраняют относительные веса."""
    if P.get("p_simple") is None:
        return [c[1] for c in CLASSES]
    wa = sum(c[1] for c in CLASSES if c[3])
    return [c[1] / wa * (1 - P["p_simple"]) if c[3] else P["p_simple"] / sum(1 for c in CLASSES if not c[3]) for c in CLASSES]


def be_means(P):
    return [m * (P["recs_k"] if n == "Recs" else 1.0) for n, m, _ in BACKENDS]


ARR, FIN, SUBARR, SUBRET, DL, AGGARR, GWBACK, WARM, END = range(9)
S_G1D, S_G1F, S_A1, S_G2, S_A2, S_G3, S_BE = range(1, 8)


def ln_par(mean, cv):
    s2 = math.log(1 + cv * cv)
    return math.log(mean) - s2 / 2, math.sqrt(s2)


class Station:
    """Многоканальный прибор с двумя очередями (q2 - приоритетная, для «досчёта» запросов)."""
    __slots__ = ("c", "busy", "q1", "q2", "area", "last", "maxq")

    def __init__(self, c):
        self.c = c; self.busy = 0; self.q1 = deque(); self.q2 = deque()
        self.area = 0.0; self.last = 0.0; self.maxq = 0


class Req:
    __slots__ = ("t0", "cls", "M", "svcs", "pending", "got", "composed", "degraded", "agg")


def simulate(scheme, lam, T=45000.0, warm=10000.0, seed=1, params=None, profile=None, ts=False):
    """scheme: 'A' или 'B'; lam - запр./с (или profile(t_мс) -> запр./с)."""
    P = dict(P0); P.update(params or {})
    rng = random.Random(seed)
    cum = []; s = 0
    for pk in class_probs(P):
        s += pk; cum.append(s)
    ct = [(c[0], c[2] if not c[3] else max(2, min(8, c[2] + P["dM"])), c[3]) for c in CLASSES]

    st = []
    if scheme == "A":
        st.append(Station(P["cores_total"])); st.append(Station(1))
    else:
        st.append(Station(P["cores_gw_B"])); st.append(Station(P["cores_total"] - P["cores_gw_B"]))
    for _, _, c in BACKENDS: st.append(Station(c))
    GW, AG = 0, 1
    be_par = [ln_par(m, P["cv_be"]) for m in be_means(P)]
    cpu_sg = math.sqrt(math.log(1 + P["cv_cpu"] ** 2))
    lan_mu, lan_sg = ln_par(P["lan"], P["cv_lan"])

    def cpu(m):
        return math.exp(math.log(m) - cpu_sg * cpu_sg / 2 + rng.gauss(0, cpu_sg))

    def lan():
        return rng.lognormvariate(lan_mu, lan_sg)

    ev = []; seq = 0
    def push(t, kind, a=None, b=None):
        nonlocal seq
        seq += 1; heapq.heappush(ev, (t, seq, kind, a, b))

    def start(si, t, job, svc):
        s_ = st[si]
        if t_end_area is None:
            s_.area += s_.busy * (t - s_.last); s_.last = t
        s_.busy += 1
        push(t + svc, FIN, si, job)

    def submit(si, t, job, svc, prio=False):
        s_ = st[si]
        if s_.busy < s_.c:
            start(si, t, job, svc)
        else:
            (s_.q2 if prio else s_.q1).append((job, svc))
            n = len(s_.q1) + len(s_.q2)
            if n > s_.maxq: s_.maxq = n

    nb = int((T) // 1000) + 3
    R = dict(arr=0, rej=0, lat=[], lat_agg=[], lat_sim=[], deg=0, err=0,
             rej_agg=0, rej_sim=0, arr_agg=0, arr_sim=0)
    TS = None
    if ts:
        TS = dict(arr=[0] * nb, rej=[0] * nb, done=[0] * nb, ok=[0] * nb,
                  lat=[[] for _ in range(nb)], lat_sim=[[] for _ in range(nb)],
                  lat_agg=[[] for _ in range(nb)], rej_sim=[0] * nb, arr_sim=[0] * nb)

    def reject(req, t):
        if req.t0 >= warm:
            R["rej"] += 1
            if req.agg: R["rej_agg"] += 1
            else: R["rej_sim"] += 1
        if TS is not None:
            b = int(req.t0 // 1000); TS["rej"][b] += 1
            if not req.agg: TS["rej_sim"][b] += 1

    def finish(req, t):
        lat = t - req.t0
        if TS is not None:
            b = min(int(t // 1000), nb - 1)
            TS["done"][b] += 1; TS["lat"][b].append(lat)
            (TS["lat_agg"] if req.agg else TS["lat_sim"])[b].append(lat)
        if req.t0 >= warm:
            R["lat"].append(lat)
            (R["lat_agg"] if req.agg else R["lat_sim"]).append(lat)
            if req.degraded: R["deg"] += 1
            if req.got == 0: R["err"] += 1

    def fan_out(req, t):
        for j in req.svcs:
            push(t + lan(), SUBARR, req, j)
        push(t + P["deadline"], DL, req)

    def compose(req, t):
        req.composed = True
        if req.agg:
            if scheme == "A":
                submit(GW, t, (req, S_G2), cpu(req.got * P["t_merge"] + P["t_ser"] + P["t_out"]) if req.got else cpu(P["t_out"]), True)
            else:
                submit(AG, t, (req, S_A2), cpu(req.got * P["t_merge"] + P["t_ser"]) if req.got else cpu(P["t_ser"]), True)
        else:
            submit(GW, t, (req, S_G2), cpu(P["t_pass"] + P["t_out"]), True)

    t_end_area = None
    lam_f = profile if profile else (lambda t: lam)
    push(rng.expovariate(lam_f(0.0) / 1000.0), ARR)
    push(warm, WARM); push(T, END)

    while ev:
        t, _, kind, a, b = heapq.heappop(ev)
        if kind == ARR:
            if t < T:
                if P["fixed"]:
                    k = P["fixed"][0]
                else:
                    x = rng.random(); k = 0
                    while x > cum[k]: k += 1
                name, M, agg = ct[k]
                req = Req(); req.t0 = t; req.cls = k; req.M = M; req.agg = agg
                req.svcs = list(P["fixed"][1]) if P["fixed"] else rng.sample(range(len(BACKENDS)), M)
                req.pending = M; req.got = 0; req.composed = False; req.degraded = False
                if t >= warm:
                    R["arr"] += 1
                    if agg: R["arr_agg"] += 1
                    else: R["arr_sim"] += 1
                if TS is not None:
                    bb = int(t // 1000); TS["arr"][bb] += 1
                    if not agg: TS["arr_sim"][bb] += 1
                g = st[GW]
                if g.busy >= g.c and len(g.q1) >= P["qmax"]:
                    reject(req, t)
                else:
                    if agg and scheme == "B":
                        submit(GW, t, (req, S_G1F), cpu(P["t_base"] + P["t_fwd"]))
                    elif agg:
                        submit(GW, t, (req, S_G1D), cpu(P["t_base"] + req.M * P["t_disp"]))
                    else:
                        submit(GW, t, (req, S_G1D), cpu(P["t_base"] + P["t_disp"]))
                push(t + rng.expovariate(lam_f(t) / 1000.0), ARR)
        elif kind == FIN:
            s_ = st[a]
            if t_end_area is None:
                s_.area += s_.busy * (t - s_.last); s_.last = t
            s_.busy -= 1
            if s_.q2: nj, ns = s_.q2.popleft(); start(a, t, nj, ns)
            elif s_.q1: nj, ns = s_.q1.popleft(); start(a, t, nj, ns)
            req, stage = b[0], b[1]
            if stage == S_G1D: fan_out(req, t)
            elif stage == S_G1F: push(t + lan(), AGGARR, req)
            elif stage == S_A1: fan_out(req, t)
            elif stage == S_BE: push(t + lan(), SUBRET, req)
            elif stage == S_G2 or stage == S_G3: finish(req, t)
            elif stage == S_A2: push(t + lan(), GWBACK, req)
        elif kind == SUBARR:
            j = b
            sv = rng.lognormvariate(*be_par[j])
            if rng.random() < P["p_slow"]: sv *= P["k_slow"]
            submit(2 + j, t, (a, S_BE), sv)
        elif kind == SUBRET:
            req = a
            if not req.composed:
                req.pending -= 1; req.got += 1
                if req.pending == 0: compose(req, t)
        elif kind == DL:
            req = a
            if not req.composed:
                req.degraded = True; compose(req, t)
        elif kind == AGGARR:
            req = a; ag = st[AG]
            if ag.busy >= ag.c and len(ag.q1) >= P["qmax"]:
                reject(req, t)
            else:
                submit(AG, t, (req, S_A1), cpu(P["t_in"] + req.M * P["t_disp"]))
        elif kind == GWBACK:
            submit(GW, t, (a, S_G3), cpu(P["t_back"] + P["t_out"]), True)
        elif kind == WARM:
            for s_ in st: s_.area = 0.0; s_.last = t
        elif kind == END:
            for s_ in st: s_.area += s_.busy * (t - s_.last); s_.last = t
            t_end_area = t

    lat = np.array(R["lat"]); n = R["arr"]
    la = np.array(R["lat_agg"]); ls = np.array(R["lat_sim"])
    span = T - warm
    def pc(x, q): return float(np.percentile(x, q)) if len(x) else float("nan")
    ok = float((lat <= P["slo"]).sum())
    ok_a = float((la <= P["slo"]).sum()); ok_s = float((ls <= P["slo"]).sum())
    res = dict(
        scheme=scheme, lam=lam if not profile else None, n=n, rej=R["rej"] / max(n, 1),
        mean=float(lat.mean()) if len(lat) else float("nan"), p50=pc(lat, 50), p95=pc(lat, 95), p99=pc(lat, 99),
        slo=ok / max(n, 1), deg=R["deg"] / max(len(lat), 1),
        thr=len(lat) / (span / 1000.0), good=ok / (span / 1000.0),
        u_gw=st[GW].area / (span * st[GW].c), u_ag=st[AG].area / (span * st[AG].c) if scheme == "B" else 0.0,
        mean_agg=float(la.mean()) if len(la) else float("nan"), p95_agg=pc(la, 95),
        mean_sim=float(ls.mean()) if len(ls) else float("nan"), p95_sim=pc(ls, 95),
        slo_agg=ok_a / max(R["arr_agg"], 1), slo_sim=ok_s / max(R["arr_sim"], 1),
        rej_agg=R["rej_agg"] / max(R["arr_agg"], 1), rej_sim=R["rej_sim"] / max(R["arr_sim"], 1),
        maxq_gw=st[GW].maxq, maxq_ag=st[AG].maxq,
        u_be=max(st[2 + j].area / (span * st[2 + j].c) for j in range(len(BACKENDS))))
    if ts:
        res["ts"] = TS
        res["lat_sample"] = lat[:20000].tolist()
    return res


#  аналитика
def demands(scheme, params=None):
    """Средние CPU-затраты на один запрос (мс): шлюз / агрегатор; и ёмкость по ядрам."""
    P = dict(P0); P.update(params or {})
    dg = da = 0.0
    for (_, _, M, agg), p in zip(CLASSES, class_probs(P)):
        M = max(2, min(8, M + P["dM"])) if agg else M
        if not agg:
            dg += p * (P["t_base"] + P["t_disp"] + P["t_pass"] + P["t_out"])
        elif scheme == "A":
            dg += p * (P["t_base"] + M * (P["t_disp"] + P["t_merge"]) + P["t_ser"] + P["t_out"])
        else:
            dg += p * (P["t_base"] + P["t_fwd"] + P["t_back"] + P["t_out"])
            da += p * (P["t_in"] + M * (P["t_disp"] + P["t_merge"]) + P["t_ser"])
    return dg, da


def capacity(scheme, params=None):
    P = dict(P0); P.update(params or {})
    dg, da = demands(scheme, params)
    if scheme == "A":
        return P["cores_total"] / dg * 1000.0
    cg = P["cores_gw_B"]; ca = P["cores_total"] - cg
    return min(cg / dg, ca / da) * 1000.0


#  верификация
def erlang_c_wq(lam, mu, c):
    a = lam / mu; rho = a / c
    s = sum(a ** k / math.factorial(k) for k in range(c))
    top = a ** c / (math.factorial(c) * (1 - rho))
    pw = top / (s + top)
    return pw / (c * mu - lam)


def verify_mmc(c=4, mu=1.0, rhos=(0.5, 0.7, 0.85), n_jobs=300000, seeds=(1, 2, 3)):
    """Проверка механики очереди модели: M/M/c против формулы Эрланга C (единицы - условные)."""
    rows = []
    for rho in rhos:
        lam = rho * c * mu
        wqs = []
        for sd in seeds:
            rng = random.Random(sd); stn = Station(c); ev = []; seq = 0
            t = 0.0; waits = []; arrive = {}
            def push(tt, k, a):
                nonlocal seq
                seq += 1; heapq.heappush(ev, (tt, seq, k, a))
            push(rng.expovariate(lam), 0, 0); cnt = 0
            while ev:
                t, _, k, a = heapq.heappop(ev)
                if k == 0:
                    cnt += 1
                    svc = rng.expovariate(mu)
                    if stn.busy < stn.c:
                        stn.busy += 1; waits.append(0.0); push(t + svc, 1, 0)
                    else:
                        stn.q1.append((t, svc))
                    if cnt < n_jobs: push(t + rng.expovariate(lam), 0, 0)
                else:
                    stn.busy -= 1
                    if stn.q1:
                        t0, sv = stn.q1.popleft(); stn.busy += 1
                        waits.append(t - t0); push(t + sv, 1, 0)
            w = np.array(waits[n_jobs // 10:])
            wqs.append(w.mean())
        rows.append(dict(rho=rho, sim=float(np.mean(wqs)), th=erlang_c_wq(lam, mu, c)))
    return rows


def zero_load(scheme, n=40000, seed=5, params=None):
    """Ожидаемая задержка при пренебрежимо малой нагрузке - независимая оценка методом Монте-Карло."""
    P = dict(P0); P.update(params or {})
    rng = random.Random(seed); tot = 0.0
    be = [ln_par(m, P["cv_be"]) for m in be_means(P)]
    lm, ls = ln_par(P["lan"], P["cv_lan"])
    for _ in range(n):
        x = rng.random(); s = 0
        for c, pk in zip(CLASSES, class_probs(P)):
            s += pk
            if x <= s: break
        _, _, M, agg = c
        M = max(2, min(8, M + P["dM"])) if agg else M
        js = rng.sample(range(len(BACKENDS)), M)
        mx = 0.0
        for j in js:
            sv = rng.lognormvariate(*be[j])
            if rng.random() < P["p_slow"]: sv *= P["k_slow"]
            mx = max(mx, rng.lognormvariate(lm, ls) + sv + rng.lognormvariate(lm, ls))
        mx = min(mx, P["deadline"])
        if not agg:
            cpu_t = P["t_base"] + P["t_disp"] + P["t_pass"] + P["t_out"]; hops = 0
        elif scheme == "A":
            cpu_t = P["t_base"] + M * (P["t_disp"] + P["t_merge"]) + P["t_ser"] + P["t_out"]; hops = 0
        else:
            cpu_t = (P["t_base"] + P["t_fwd"] + P["t_in"] + M * (P["t_disp"] + P["t_merge"]) + P["t_ser"]
                     + P["t_back"] + P["t_out"]); hops = 2
        tot += cpu_t + mx + sum(rng.lognormvariate(lm, ls) for _ in range(hops))
    return tot / n


#  эксперименты
def ci95(x):
    x = np.asarray(x, float); n = len(x)
    if n < 2: return 0.0
    return float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n))


KEYS = ["mean", "p50", "p95", "p99", "slo", "rej", "deg", "thr", "good", "u_gw", "u_ag",
        "slo_agg", "slo_sim", "rej_agg", "rej_sim", "p95_agg", "p95_sim", "mean_agg", "mean_sim", "u_be"]


def replicate(scheme, lam, reps, params=None, base_seed=100, **kw):
    runs = [simulate(scheme, lam, seed=base_seed + r, params=params, **kw) for r in range(reps)]
    out = {}
    for k in KEYS:
        v = np.array([r[k] for r in runs], float)
        out[k] = [float(np.nanmean(v)), ci95(v[~np.isnan(v)])]
    return out


def save(name, obj):
    json.dump(obj, open(os.path.join(RESULTS, f"res_{name}.json"), "w", encoding="utf-8"), ensure_ascii=False)


def load(name):
    return json.load(open(os.path.join(RESULTS, f"res_{name}.json"), encoding="utf-8"))


def exp_verify():
    res = dict(mmc=verify_mmc(), zero={s: zero_load(s) for s in "AB"},
               zero_sim={s: replicate(s, 8.0, 6, T=120000.0, warm=5000.0)["mean"] for s in "AB"},
               cap={s: capacity(s) for s in "AB"}, dem={s: demands(s) for s in "AB"})
    save("verify", res); print(json.dumps(res, ensure_ascii=False, indent=1))


def exp_e1():
    """Базовый сценарий: всплеск нагрузки, динамика во времени (одна реплика)."""
    base, peak = 350.0, 700.0
    prof = lambda t: peak if 20000.0 <= t < 35000.0 else base
    res = {}
    for key, s, pr in [("A", "A", None), ("B", "B", None), ("B33", "B", dict(cores_gw_B=3))]:
        r = simulate(s, 0, T=60000.0, warm=0.0, seed=7, profile=prof, ts=True, params=pr)
        res[key] = dict(ts=r["ts"])
    res["prof"] = dict(base=base, peak=peak)
    save("e1", res)


def exp_e2(reps=15):
    loads = [200, 300, 400, 480, 540, 600, 650, 700, 780]
    res = dict(loads=loads, A=[], B=[])
    for lam in loads:
        for s in "AB":
            t0 = time.time()
            res[s].append(replicate(s, float(lam), reps))
            print("e2", s, lam, round(res[s][-1]["p95"][0], 1), round(res[s][-1]["slo"][0], 3), round(time.time() - t0, 1), flush=True)
        save("e2", res)


def exp_e3(reps=10):
    dMs = [-1, 0, 1, 2, 3]
    res = dict(dM=dMs, lam=380.0, A=[], B=[], capA=[], capB=[])
    for d in dMs:
        pr = dict(dM=d)
        for s in "AB":
            res[s].append(replicate(s, 380.0, reps, params=pr))
            res["cap" + s].append(capacity(s, pr))
            print("e3", s, d, round(res[s][-1]["p95"][0], 1), round(res[s][-1]["slo"][0], 3), flush=True)
        save("e3", res)


def exp_e4(reps=10):
    splits = [1, 2, 3, 4]
    res = dict(split=splits, lams=[520.0, 700.0], B={}, A={})
    for lam in res["lams"]:
        res["A"][str(lam)] = replicate("A", lam, reps)
        res["B"][str(lam)] = []
        for g in splits:
            res["B"][str(lam)].append(replicate("B", lam, reps, params=dict(cores_gw_B=g)))
            r = res["B"][str(lam)][-1]
            print("e4", lam, g, round(r["p95"][0], 1), round(r["slo"][0], 3), flush=True)
        save("e4", res)



#  контрольные расчёты
def node_run(arrivals, services, c):
    """Многоканальный узел с очередью FIFO (класс Station). Возвращает ожидания и моменты завершения."""
    stn = Station(c); ev = []; seq = 0
    def push(tt, k, a):
        nonlocal seq
        seq += 1; heapq.heappush(ev, (tt, seq, k, a))
    for i, t in enumerate(arrivals): push(t, 0, i)
    waits = [0.0] * len(arrivals); fin = [0.0] * len(arrivals); q = deque()
    while ev:
        t, _, k, i = heapq.heappop(ev)
        if k == 0:
            if stn.busy < stn.c:
                stn.busy += 1; push(t + services[i], 1, i); fin[i] = t + services[i]
            else:
                q.append((i, t))
        else:
            stn.busy -= 1
            if q:
                j, t0 = q.popleft(); stn.busy += 1; waits[j] = t - t0
                fin[j] = t + services[j]; push(t + services[j], 1, j)
    return waits, fin


def exp_control():
    """Контрольные расчёты: (1) ручные примеры; (2) узел из двух каналов для сопоставления с GPSS;
    (3) полный маршрут одной заявки без случайности."""
    res = {}
    hand = []
    for c, sv in [(1, [5, 12, 40]), (2, [5, 12, 40]), (3, [12, 40, 5])]:
        w, f = node_run([0, 0, 0], sv, c)
        hand.append(dict(c=c, sv=sv, finish=max(f)))
    res["hand"] = hand
    ctrl = []
    for interval in (2.0, 1.5):
        arr = [interval * (k + 1) for k in range(100)]
        w, f = node_run(arr, [3.7] * 100, 2)
        ctrl.append(dict(interval=interval, n=len(w), nowait=sum(1 for x in w if x < 1e-9),
                         mean_wait=sum(w) / len(w), last_wait=w[-1], last_finish=f[-1]))
    res["control"] = ctrl
    # одна заявка класса «Главная» (M=5, сервисы 0..4), без случайности
    det = dict(cv_cpu=0.0, cv_lan=0.0, cv_be=0.0, p_slow=0.0, fixed=(0, [0, 1, 2, 3, 4]))
    route = {}
    for sc in "AB":
        r = simulate(sc, 1.0, T=20000.0, warm=0.0, seed=3, params=det)
        route[sc] = dict(sim=r["mean"], n=r["n"])
    P = dict(P0); M = 5
    route["A"]["calc"] = (P["t_base"] + M * P["t_disp"]) + P["lan"] + 40.0 + P["lan"] + (M * P["t_merge"] + P["t_ser"] + P["t_out"])
    route["B"]["calc"] = (P["t_base"] + P["t_fwd"]) + P["lan"] + (P["t_in"] + M * P["t_disp"]) + P["lan"] + 40.0 + P["lan"] \
        + (M * P["t_merge"] + P["t_ser"]) + P["lan"] + (P["t_back"] + P["t_out"])
    res["route"] = route
    save("control", res); print(json.dumps(res, ensure_ascii=False, indent=1))


def exp_plan(reps=20):
    """Обоснование числа реплик: полуширина ДИ показателей около порога насыщения при росте числа реплик."""
    res = {}
    for sc in "AB":
        runs = [simulate(sc, 540.0, seed=100 + r) for r in range(reps)]
        out = []
        for n in (3, 5, 10, 15, 20):
            p95 = [r["p95"] for r in runs[:n]]; sl = [r["slo"] * 100 for r in runs[:n]]
            out.append(dict(n=n, p95=float(np.mean(p95)), p95_ci=ci95(p95), slo=float(np.mean(sl)), slo_ci=ci95(sl)))
        res[sc] = out
    save("plan", res)


def exp_e5(reps=10):
    """Состав потока: доля одиночных вызовов."""
    ps = [0.1, 0.3, 0.5, 0.7]
    res = dict(ps=ps, lam=480.0, A=[], B=[], capA=[], capB=[])
    for p in ps:
        pr = dict(p_simple=p)
        for sc in "AB":
            res[sc].append(replicate(sc, 480.0, reps, params=pr)); res["cap" + sc].append(capacity(sc, pr))
            print("e5", sc, p, round(res[sc][-1]["p95"][0], 1), round(res[sc][-1]["slo"][0], 3), flush=True)
        save("e5", res)


def exp_e6(reps=10):
    """Замедление сервиса рекомендаций (множитель среднего времени)."""
    ks = [1.0, 1.5, 2.0, 3.0, 4.0]
    res = dict(ks=ks, lam=400.0, A=[], B=[])
    for k in ks:
        pr = dict(recs_k=k)
        for sc in "AB":
            res[sc].append(replicate(sc, 400.0, reps, params=pr))
            print("e6", sc, k, round(res[sc][-1]["p95"][0], 1), round(res[sc][-1]["deg"][0], 3), flush=True)
        save("e6", res)


def exp_e7(reps=10):
    """Срок агрегирования при замедленных рекомендациях (recs_k = 2)."""
    ds = [100.0, 150.0, 250.0, 400.0, 800.0]
    res = dict(ds=ds, lam=400.0, A=[], B=[])
    for d in ds:
        pr = dict(deadline=d, recs_k=2.0)
        for sc in "AB":
            res[sc].append(replicate(sc, 400.0, reps, params=pr))
            print("e7", sc, d, round(res[sc][-1]["p95"][0], 1), round(res[sc][-1]["deg"][0], 3), flush=True)
        save("e7", res)


#  графики
CA, CB = "#3b7dd8", "#d9534f"
LA, LB = "А: агрегирование на шлюзе", "Б: разгрузка шлюза"


def band(ax, x, series, color, label, ls="-", scale=1.0, marker="o"):
    m = np.array([v[0] for v in series]) * scale; e = np.array([v[1] for v in series]) * scale
    ax.errorbar(x, m, yerr=e, color=color, ls=ls, marker=marker, ms=4, capsize=3, label=label, lw=1.8)


def plot_all():
    # --- E1: динамика
    e1 = load("e1"); pr = e1["prof"]
    fig, axs = plt.subplots(3, 1, figsize=(7.5, 7.2), sharex=True)
    for s, col, lab, ls in [("A", CA, LA, "-"), ("B", CB, LB + " (2+4 ядра)", "-"), ("B33", "#e8a33d", LB + " (3+3 ядра)", "--")]:
        ts = e1[s]["ts"]
        nb = 60
        p95 = [np.percentile(ts["lat"][b], 95) if len(ts["lat"][b]) > 5 else np.nan for b in range(nb)]
        p95s = [np.percentile(ts["lat_sim"][b], 95) if len(ts["lat_sim"][b]) > 5 else np.nan for b in range(nb)]
        rej = [ts["rej"][b] / max(ts["arr"][b], 1) * 100 for b in range(nb)]
        axs[0].plot(range(nb), p95, color=col, lw=1.8, ls=ls, label=lab)
        axs[1].plot(range(nb), p95s, color=col, lw=1.8, ls=ls, label=lab)
        axs[2].plot(range(nb), rej, color=col, lw=1.8, ls=ls, label=lab)
    for ax in axs:
        ax.axvspan(20, 35, color="#999", alpha=.15); ax.grid(alpha=.3)
    axs[0].set_ylabel("p95 задержки,\nвсе запросы, мс"); axs[0].set_yscale("log")
    axs[1].set_ylabel("p95 задержки,\nодиночные вызовы, мс"); axs[1].set_yscale("log")
    axs[2].set_ylabel("Доля отказов, %"); axs[2].set_xlabel("Модельное время, с (серая зона - всплеск нагрузки)")
    axs[0].legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "fig_dyn.png"), dpi=200); plt.close()

    # --- E2: кривые нагрузки
    e2 = load("e2"); x = e2["loads"]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.4))
    for s, col, lab in [("A", CA, LA), ("B", CB, LB)]:
        band(axs[0], x, [r["p95"] for r in e2[s]], col, lab)
        band(axs[1], x, [r["slo"] for r in e2[s]], col, lab, scale=100)
        band(axs[2], x, [r["rej"] for r in e2[s]], col, lab, scale=100)
    axs[0].set_yscale("log"); axs[0].set_ylabel("p95 задержки, мс")
    axs[1].set_ylabel("Доля запросов в SLO, %"); axs[2].set_ylabel("Доля отказов, %")
    for ax in axs:
        ax.set_xlabel("Интенсивность входного потока, запр./с"); ax.grid(alpha=.3)
        ax.axvline(capacity("A"), color=CA, ls=":", lw=1); ax.axvline(capacity("B"), color=CB, ls=":", lw=1)
    axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "fig_load.png"), dpi=200); plt.close()

    # --- E2b: загрузка и разрез по классам
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4))
    band(axs[0], x, [r["u_gw"] for r in e2["A"]], CA, "А: шлюз (все 6 ядер)", scale=100)
    band(axs[0], x, [r["u_gw"] for r in e2["B"]], CB, "Б: шлюз (2 ядра)", scale=100)
    band(axs[0], x, [r["u_ag"] for r in e2["B"]], "#e8a33d", "Б: агрегаторы (4 ядра)", ls="--", scale=100, marker="s")
    axs[0].set_ylabel("Загрузка ядер, %"); axs[0].legend(frameon=False, fontsize=8)
    band(axs[1], x, [r["slo_sim"] for r in e2["A"]], CA, LA + ", одиночные", scale=100)
    band(axs[1], x, [r["slo_sim"] for r in e2["B"]], CB, LB + ", одиночные", scale=100)
    band(axs[1], x, [r["slo_agg"] for r in e2["A"]], CA, LA + ", агрегир.", ls="--", scale=100, marker="s")
    band(axs[1], x, [r["slo_agg"] for r in e2["B"]], CB, LB + ", агрегир.", ls="--", scale=100, marker="s")
    axs[1].set_ylabel("Доля запросов в SLO, %"); axs[1].legend(frameon=False, fontsize=7)
    for ax in axs: ax.set_xlabel("Интенсивность входного потока, запр./с"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "fig_util.png"), dpi=200); plt.close()

    # --- E3: веер подзапросов
    e3 = load("e3")
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4))
    xm = [4.14 + d if False else d for d in e3["dM"]]
    xm = [sum(c[1] * (max(2, min(8, c[2] + d))) for c in CLASSES if c[3]) / sum(c[1] for c in CLASSES if c[3]) for d in e3["dM"]]
    band(axs[0], xm, [r["p95"] for r in e3["A"]], CA, LA); band(axs[0], xm, [r["p95"] for r in e3["B"]], CB, LB)
    axs[0].set_ylabel("p95 задержки, мс"); axs[0].set_yscale("log")
    band(axs[1], xm, [r["slo"] for r in e3["A"]], CA, LA, scale=100); band(axs[1], xm, [r["slo"] for r in e3["B"]], CB, LB, scale=100)
    axs[1].set_ylabel("Доля запросов в SLO, %")
    for ax in axs: ax.set_xlabel("Среднее число подзапросов M агрегируемого запроса"); ax.grid(alpha=.3)
    axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "fig_fan.png"), dpi=200); plt.close()

    # --- E4: распределение ядер
    e4 = load("e4"); sp = e4["split"]
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for lam, mk in zip(e4["lams"], ["o", "s"]):
        key = str(lam); ls = "-" if mk == "o" else "--"
        band(axs[0], sp, [r["slo"] for r in e4["B"][key]], CB, f"Б, λ = {int(lam)}", scale=100, marker=mk, ls=ls)
        axs[0].axhline(e4["A"][key]["slo"][0] * 100, color=CA, ls=ls, lw=1.2, label=f"А, λ = {int(lam)}")
        band(axs[1], sp, [r["slo_sim"] for r in e4["B"][key]], CB, f"Б, λ = {int(lam)}", scale=100, marker=mk, ls=ls)
        axs[1].axhline(e4["A"][key]["slo_sim"][0] * 100, color=CA, ls=ls, lw=1.2, label=f"А, λ = {int(lam)}")
    axs[0].set_ylabel("Доля запросов в SLO, %\n(все запросы)"); axs[1].set_ylabel("Доля запросов в SLO, %\n(одиночные вызовы)")
    for ax in axs:
        ax.set_xlabel("Ядер на шлюзе в схеме Б (из 6)"); ax.set_xticks(sp); ax.grid(alpha=.3)
    axs[0].legend(frameon=False, fontsize=7, ncol=2, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "fig_split.png"), dpi=200); plt.close()

    # --- E5: состав потока
    e5 = load("e5"); x = [p * 100 for p in e5["ps"]]
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4))
    band(axs[0], x, [r["p95"] for r in e5["A"]], CA, LA); band(axs[0], x, [r["p95"] for r in e5["B"]], CB, LB)
    axs[0].set_ylabel("p95 задержки, мс"); axs[0].set_yscale("log")
    band(axs[1], x, [r["slo"] for r in e5["A"]], CA, LA, scale=100); band(axs[1], x, [r["slo"] for r in e5["B"]], CB, LB, scale=100)
    axs[1].set_ylabel("Доля запросов в SLO, %")
    for ax in axs: ax.set_xlabel("Доля одиночных вызовов в потоке, %"); ax.grid(alpha=.3)
    axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "fig_mix.png"), dpi=200); plt.close()

    # --- E6: замедление рекомендаций
    e6 = load("e6"); x = e6["ks"]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.4))
    for key, ax, sc_, yl in [("p95", axs[0], 1, "p95 задержки, мс"), ("deg", axs[1], 100, "Доля частичных ответов, %"), ("slo", axs[2], 100, "Доля запросов в SLO, %")]:
        band(ax, x, [r[key] for r in e6["A"]], CA, LA, scale=sc_); band(ax, x, [r[key] for r in e6["B"]], CB, LB, scale=sc_)
        ax.set_ylabel(yl); ax.set_xlabel("Замедление Recs, раз"); ax.grid(alpha=.3)
        if key == "slo": ax.set_ylim(90, 101)
    axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "fig_recs.png"), dpi=200); plt.close()

    # --- E7: срок агрегирования
    e7 = load("e7"); x = e7["ds"]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.4))
    for key, ax, sc_, yl in [("p95", axs[0], 1, "p95 задержки, мс"), ("deg", axs[1], 100, "Доля частичных ответов, %"), ("slo", axs[2], 100, "Доля запросов в SLO, %")]:
        band(ax, x, [r[key] for r in e7["A"]], CA, LA, scale=sc_); band(ax, x, [r[key] for r in e7["B"]], CB, LB, scale=sc_)
        ax.set_ylabel(yl); ax.set_xlabel("Срок агрегирования D, мс"); ax.grid(alpha=.3)
    axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "fig_deadline.png"), dpi=200); plt.close()


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.time()
    if stage in ("verify", "all"): exp_verify()
    if stage in ("e1", "all"): exp_e1()
    if stage in ("e2", "all"): exp_e2()
    if stage in ("e3", "all"): exp_e3()
    if stage in ("e4", "all"): exp_e4()
    if stage in ("control", "all"): exp_control()
    if stage in ("e5", "all"): exp_e5()
    if stage in ("e6", "all"): exp_e6()
    if stage in ("e7", "all"): exp_e7()
    if stage in ("plan", "all"): exp_plan()
    if stage in ("plot", "all"): plot_all()
    print("готово за", round(time.time() - t0), "с")
