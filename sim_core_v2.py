''' Creating a .py file I will import later? Why a .py file? Writes contents of the cell to a file. Why?
 So ProcessPoolExecutor can import it from worker processes across platforms (not just in Google Colab)'''

import heapq
import time
from dataclasses import dataclass, field
import numpy as np

MONTH_LEN = 30.44      # days/month (~365/12)
N_MONTHS = 36           # 36-month observation window
DEFAULT_T = 365 * 3     # 1,095 days = 3 years

class Person:
    __slots__ = (
        "amIhomeless", "num_eps", "num_months", "num_undetected_months",
        "consecutive", "episodic", "months_homeless", "months_detected",
        "this_episode_months", "ep_and_cons", "p_exit", "ever_episodic",
        "ever_consecutive", "ever_homeless", "index", "currently_chronic",
        "currently_consecutive", "currently_episodic", "currently_both",
        "episode_starts"
    )
    # __slots__ is a small memory/speed optimization for large populations

    def __init__(self):
        self.amIhomeless = False
        self.num_eps = 0
        self.num_months = 0
        self.num_undetected_months = 0
        self.consecutive = False
        self.episodic = False
        self.months_homeless = [False] * N_MONTHS
        self.months_detected = [True] * N_MONTHS
        self.currently_chronic = [False] * N_MONTHS
        self.currently_consecutive = [False] * N_MONTHS
        self.currently_episodic = [False] * N_MONTHS
        self.currently_both = [False] * N_MONTHS
        self.episode_starts = [0] * N_MONTHS   # number of episodes begun in each month
        self.this_episode_months = 0
        self.ep_and_cons = False
        self.ever_episodic = False
        self.ever_consecutive = False
        self.ever_homeless = False
        self.index = 0

    def _month_index(self, t):
        return min(int(t // MONTH_LEN), N_MONTHS - 1)    # // is a floor division
                                                    # operator - returns the
                                                    # rounded-down integer from
                                                    # division

    def shouldIaddmonth(self, t):
        this_month = self._month_index(t)
        if not self.months_homeless[this_month]:  # checks to make sure two nights in a single month aren't counted as two separate months
            for month in range(this_month, N_MONTHS):
                self.months_homeless[month] = True
            self.num_eps += 1
            self.episode_starts[this_month] += 1   # lets episodic_test() count episodes exactly
            self.amIhomeless = True
            self.this_episode_months += 1

    def addundetectedmonth(self, t):
        this_month = self._month_index(t)
        if self.months_detected[this_month]:
            self.months_detected[this_month] = False
            self.num_undetected_months += 1

    def makemehomeless(self, t, p_undetected, p_exit, rng, fix_known_bugs=True):    # I can include rng as an argument?!
        self.shouldIaddmonth(t)
        self.amIhomeless = True
        self.ever_homeless = True
        if rng.random() < (p_exit / (p_undetected + p_exit)):
            return "exit"
        return "undetected"

    def exit_homelessness(self, t, fix_known_bugs=True):
        self.amIhomeless = False
        this_month = self._month_index(t)
        for month in range(this_month + 1, N_MONTHS):
            self.months_homeless[month] = False
        self.this_episode_months = 0

def consecutive_test(H, fix_known_bugs=True):

    H = np.asarray(H, dtype=int)
    counts = np.zeros_like(H)
    if fix_known_bugs:
        for k in range(13):                     # add each row shifted k months to the right
            counts[:, k:] += H[:, :H.shape[1] - k]
    else:
        for k in range(14):
            counts += np.roll(H, k, axis=1)
    return counts > 12


def episodic_test(H, episode_starts=None, require_homeless_now=True):

    H = np.asarray(H, dtype=bool)
    months_so_far = np.cumsum(H, axis=1)               # running total of homeless months

    if episode_starts is None:
        prev = np.zeros((H.shape[0], 1), dtype=bool)
        shifted = np.concatenate([prev, H[:, :-1]], axis=1)   # each row moved one month right
        episode_starts = H & ~shifted                         # homeless this month, not last month
    eps_so_far = np.cumsum(episode_starts, axis=1)     # running total of episodes

    meets = (months_so_far > 12) & (eps_so_far >= 4)   # same thresholds as amIchronic()
    if require_homeless_now:
        meets &= H
    return meets


def _draw_tau(rng, p_h, p_u, p_e, event_type):    # DEFINITELY CHECK THIS!!!
    if event_type == "exit":
        return rng.exponential(1.0 / p_e)
    elif event_type == "undetected":
        return rng.exponential(1.0 / p_u)
    else:
        return rng.exponential(1.0 / p_h)


@dataclass                # Creates a class primarily used to "hold state"
class RunResult:
    p_h: float
    p_e: float
    p_u: float
    sim: int
    n_consecutive: int
    n_episodic: int
    n_chronic: int
    n_ever_homeless: int
    n_undetected_chronic: int
    frac_undetected_chronic: float
    wall_time_sec: float
    # Average # of months homeless-but-undetected ("missed" months) per person
    avg_missed_months_episodic: float = float("nan")      # among ever-episodic people
    avg_missed_months_ever_homeless: float = float("nan") # among ever-homeless people
    # Status conversions, TRUE homelessness (detection ignored). C-start paths are
    # % of ever-consecutive people; E-start paths are % of ever-episodic people.
    CtoE: int = 0
    EtoC: int = 0
    CtoC: int = 0
    EtoE: int = 0
    CtoE_pct: float = float("nan")
    EtoC_pct: float = float("nan")
    CtoC_pct: float = float("nan")
    EtoE_pct: float = float("nan")
    times: list = field(default_factory=list)
    now_homeless_ts: list = field(default_factory=list)
    ever_homeless_ts: list = field(default_factory=list)
    ever_consecutive_ts: list = field(default_factory=list)
    ever_episodic_ts: list = field(default_factory=list)
    ever_chronic_ts: list = field(default_factory=list)
    consecutive_ts: list = field(default_factory=list)
    episodic_ts: list = field(default_factory=list)


def _find_undetected_chronic_vectorized(population, ph, pe, pu, simid):
    # Missed months = months a person was homeless (H) but NOT detected (~D).
    # Averaged over everyone who was ever homeless, for context.
    ever_homeless_people = [p for p in population if p.ever_homeless]
    if ever_homeless_people:
        H_all = np.array([p.months_homeless for p in ever_homeless_people], dtype=bool)
        D_all = np.array([p.months_detected for p in ever_homeless_people], dtype=bool)
        avg_missed_ever_homeless = float((H_all & ~D_all).sum(axis=1).mean())
    else:
        avg_missed_ever_homeless = float("nan")

    episodic_people = [p for p in population if p.ever_episodic]
    if not episodic_people:
        return 0, float("nan"), float("nan"), avg_missed_ever_homeless

    H = np.array([p.months_homeless for p in episodic_people], dtype=bool)
    D = np.array([p.months_detected for p in episodic_people], dtype=bool)
    detected_homeless = H & D            # detected_homeless is an array where each entry is True iff H and D are both True

    detected_num_months = detected_homeless.sum(axis=1)          # Counts the number of detected homeless months (Trues) in detected_homeless
    prev = np.zeros((detected_homeless.shape[0], 1), dtype=bool)   # Creates an array of zeroes but why is dtype bool?
    shifted = np.concatenate([prev, detected_homeless[:, :-1]], axis=1)     # What is going on here?
    new_episode_starts = detected_homeless & ~shifted
    detected_num_eps = new_episode_starts.sum(axis=1)

    would_be_missed = (detected_num_eps < 4) | (detected_num_months <= 12)     # "|" with numpy performs an element-wise logical OR. So if either condition is True, would_be_missed is also True.
    n_undetected = int(would_be_missed.sum())
    frac_undetected = n_undetected / len(episodic_people)

    missed_months = (H & ~D).sum(axis=1)       # missed months for each episodic person
    avg_missed_episodic = float(missed_months.mean())
    return n_undetected, frac_undetected, avg_missed_episodic, avg_missed_ever_homeless


def _count_status_conversions(currently_consecutive, currently_episodic):

    C = np.asarray(currently_consecutive, dtype=bool)
    E = np.asarray(currently_episodic, dtype=bool)
    chronic = C | E
    prev = np.zeros((chronic.shape[0], 1), dtype=bool)
    spell_starts = chronic & ~np.concatenate([prev, chronic[:, :-1]], axis=1)
    spell_id = np.cumsum(spell_starts, axis=1)      # 1st spell = 1, 2nd = 2, ...

    big = N_MONTHS + 1
    first_C = np.where(C, spell_id, big).min(axis=1)   # earliest spell with C
    last_C = np.where(C, spell_id, -1).max(axis=1)     # latest spell with C
    first_E = np.where(E, spell_id, big).min(axis=1)
    last_E = np.where(E, spell_id, -1).max(axis=1)

    return {
        "CtoE": int((first_C < last_E).sum()),
        "EtoC": int((first_E < last_C).sum()),
        "CtoC": int((first_C < last_C).sum()),
        "EtoE": int((first_E < last_E).sum()),
    }


def simulate_single_run(p_h, p_e, p_u, size_pop=200_000, T=DEFAULT_T, sim_id=0,
                          seed=None, record_timeseries=True, fix_known_bugs=True,
                          consec_check_all_eps=True):
    # consec_check_all_eps=True runs the consecutive check for people with 4+
    # episodes too (dual status possible). False reproduces earlier results.

    _start = time.perf_counter()
    rng = np.random.default_rng(seed)

    population = [Person() for _ in range(size_pop)]
    for i, person in enumerate(population):
        person.index = i
        if rng.random() < p_h:
            person.amIhomeless = True
            person.ever_homeless = True
            person.shouldIaddmonth(0)

    now_homeless_count = sum(1 for p in population if p.amIhomeless)
    ever_homeless_count = sum(1 for p in population if p.ever_homeless)

    event_queue = []
    for i, person in enumerate(population):
        if person.amIhomeless and rng.random() < p_e / (p_u + p_e):
            event_type = "exit"
        elif person.amIhomeless:
            event_type = "undetected"
        else:
            event_type = "homeless"
        tau = _draw_tau(rng, p_h, p_u, p_e, event_type)
        heapq.heappush(event_queue, (tau, i, event_type))

    times, now_ts, ever_ts, cons_ts, epis_ts = [], [], [], [], []
    homeless_event = "homeless"  # mirrors the ORIGINAL's single reused scalar (issue #3)

    while event_queue:
        t, idx, event = heapq.heappop(event_queue)
        if t >= T:
            break
        person = population[idx]

        if event == "homeless":
            if not person.amIhomeless:
                was_ever_h = person.ever_homeless
                homeless_event = person.makemehomeless(t, p_u, p_e, rng, fix_known_bugs=fix_known_bugs)
                # now_homeless_count += 1
                if person.ever_homeless and not was_ever_h:
                    ever_homeless_count += 1
            else:
                person.shouldIaddmonth(t)
                if fix_known_bugs:
                    homeless_event = "exit" if rng.random() < (p_e / (p_u + p_e)) else "undetected"
                # else: intentionally NOT reassigned - reproduces issue #3.
        elif event == "undetected" and person.amIhomeless:
            person.addundetectedmonth(t)
            homeless_event = "exit" if rng.random() < (p_e / (p_u + p_e)) else "undetected"
        elif event == "exit" and person.amIhomeless:
            was_cons, was_epis = person.ever_consecutive, person.ever_episodic
            person.exit_homelessness(t, fix_known_bugs=fix_known_bugs)
            # now_homeless_count -= 1
            homeless_event = "homeless"

        tau = _draw_tau(rng, p_h, p_u, p_e, homeless_event)
        heapq.heappush(event_queue, (t + tau, idx, homeless_event))

        # if record_timeseries:
        #     times.append(t)
        #     now_ts.append(now_homeless_count)
        #     ever_ts.append(ever_homeless_count)

    n_ever_homeless = sum(1 for p in population if p.ever_homeless)

    # Post-run pass: evaluate chronicity for every person and every month at once
    H = np.array([p.months_homeless for p in population], dtype=bool)
    S = np.array([p.episode_starts for p in population], dtype=int)
    eps_so_far = np.cumsum(S, axis=1)
    currently_consecutive = consecutive_test(H, fix_known_bugs=True)
    if not consec_check_all_eps:
        currently_consecutive &= (eps_so_far < 4)
    currently_episodic = episodic_test(H, episode_starts=S)

    # Latch each person's row: True from the first month they met the definition onward
    ever_cons_by_person = np.logical_or.accumulate(currently_consecutive, axis=1)
    ever_epis_by_person = np.logical_or.accumulate(currently_episodic, axis=1)
    ever_chronic_by_person = ever_cons_by_person | ever_epis_by_person  # combine BEFORE counting

    # Count people per month (each person adds 0 or 1 to each month)
    ever_cons_ts = ever_cons_by_person.sum(axis=0).tolist()
    ever_epis_ts = ever_epis_by_person.sum(axis=0).tolist()
    ever_chronic_ts = ever_chronic_by_person.sum(axis=0).tolist()

    for person, cons, epis in zip(population, ever_cons_by_person[:, -1], ever_epis_by_person[:, -1]):
        person.ever_consecutive = bool(cons)
        person.ever_episodic = bool(epis)
    n_undetected, frac_undetected, avg_missed_epis, avg_missed_ever_h = \
        _find_undetected_chronic_vectorized(population, p_h, p_e, p_u, sim_id)

    # --- Status conversions (C->E, E->C, C->C, E->E), true homelessness ---
    conv = _count_status_conversions(currently_consecutive, currently_episodic)
    n_cons_total, n_epis_total = ever_cons_ts[-1], ever_epis_ts[-1]
    pct = lambda n, d: 100.0 * n / d if d else float("nan")
    conv_pcts = {
        "CtoE_pct": pct(conv["CtoE"], n_cons_total), "CtoC_pct": pct(conv["CtoC"], n_cons_total),
        "EtoC_pct": pct(conv["EtoC"], n_epis_total), "EtoE_pct": pct(conv["EtoE"], n_epis_total),
    }
    # ---------------------------------------------------------------------------

    cons_ts.extend(currently_consecutive.sum(axis=0).tolist())
    epis_ts.extend(currently_episodic.sum(axis=0).tolist())

    wall = time.perf_counter() - _start
    return RunResult(
        p_h=p_h, p_e=p_e, p_u=p_u, sim=sim_id,
        n_consecutive=ever_cons_ts[-1], n_episodic=ever_epis_ts[-1], n_chronic=ever_chronic_ts[-1],
        n_ever_homeless=n_ever_homeless,
        n_undetected_chronic=n_undetected, frac_undetected_chronic=frac_undetected,
        wall_time_sec=wall,
        avg_missed_months_episodic=avg_missed_epis,
        avg_missed_months_ever_homeless=avg_missed_ever_h,
        # times=times, now_homeless_ts=now_ts, ever_homeless_ts=ever_ts,
        ever_chronic_ts=ever_chronic_ts,
        consecutive_ts=cons_ts, episodic_ts=epis_ts, ever_consecutive_ts = ever_cons_ts,
        ever_episodic_ts=ever_epis_ts,
        **conv, **conv_pcts,
    )
