#!/usr/bin/env python3
"""Writes report.md for one spike_check run and appends one line to results/index.csv."""
import sys, os, re, csv, subprocess
d, kind, B, S, sec, burst, gap, lock, start, end, rc = sys.argv[1:12]
log = open(os.path.join(d, 'run.log')).read() if os.path.exists(os.path.join(d, 'run.log')) else ''
def g(pat, default=''):
    m = re.search(pat, log); return m.group(1) if m else default
desc = log.splitlines()[0] if log else ''
step = g(r'one step = ([\d.]+) us'); queued = g(r'\((\d+) launches queued'); bursts = g(r'done: (\d+) bursts'); steps = g(r'bursts, (\d+) steps'); on = g(r'ON time ([\d.]+) ms'); instep = g(r'([\d.]+) us per step inside')
ok = rc == '0' and bursts != ''
rows = []
try:
    for r in csv.reader(open(os.path.join(d, 'nvml.csv'))):
        try: rows.append((float(r[1]), float(r[2]), float(r[3]), float(r[4])))
        except Exception: pass
except Exception: pass
def stat(i, sel):
    v = [r[i] for r in sel]; return (min(v), sum(v) / len(v), max(v)) if v else (float('nan'),) * 3
busy = [r for r in rows if r[2] >= 50]; idle = [r for r in rows if r[2] < 5]
gpu = subprocess.run(['nvidia-smi', '-i', os.environ.get('GPU', '0'), '--query-gpu=name,driver_version', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip().splitlines()[:1]
names = {'fwd': '학습 forward', 'bwd': '학습 backward', 'dec': 'decode'}
L = [f"# spike_check 결과: {names.get(kind, kind)}, B={B}, S={S}", '',
     f"- 상태: {'정상 종료' if ok else '실패 (종료 코드 ' + rc + ')'}",
     f"- 시작 / 끝: {start} / {end}",
     f"- GPU: {gpu[0] if gpu else '?'}",
     f"- 클록: {'고정 ' + lock + ' MHz' if lock else '기본 (고정 안 함)'}", '',
     '## 설정', '', '| 항목 | 값 |', '|---|---|',
     f"| 종류 | `{kind}` ({names.get(kind, kind)}) |", f"| 배치 B | {B} |", f"| 길이 S | {S} |", '| head / head dim / 자료형 | 16 / 128 / BF16 |',
     f"| 패턴 | {burst} ms 켜짐 / {gap} ms 꺼짐, {sec}초 |", f"| 커널 | {desc} |", '',
     '## 실행 결과', '', '| 항목 | 값 |', '|---|---|',
     f"| 커널 1회 시간 (준비 단계 측정) | {step} µs |", f"| burst 안에서의 1회 시간 | {instep} µs |", f"| 한 번에 쌓는 launch 수 | {queued} |",
     f"| burst 횟수 | {bursts} |", f"| 총 실행 횟수 | {steps} |", f"| burst당 실제 켜짐 시간 | {on} ms |", '',
     '## NVML 기록 (참고용)', '',
     'NVML은 100 ms마다 갱신되고 약 25 ms 평균이라 spike 판단에는 쓸 수 없습니다. 클록과 평균 전력 확인용입니다.', '',
     '| 구간 | 표본 수 | 클록 MHz (최소 / 평균 / 최대) | 전력 W (최소 / 평균 / 최대) | 온도 °C (최대) |', '|---|---|---|---|---|']
for nm, sel in (('사용률 50% 이상', busy), ('사용률 5% 미만', idle), ('전체', rows)):
    c, p, t = stat(0, sel), stat(1, sel), stat(3, sel)
    L.append(f"| {nm} | {len(sel)} | {c[0]:.0f} / {c[1]:.0f} / {c[2]:.0f} | {p[0]:.0f} / {p[1]:.0f} / {p[2]:.0f} | {t[2]:.0f} |" if sel else f"| {nm} | 0 | – | – | – |")
L += ['', '## 오실로스코프 측정값 (직접 기록)', '', '| 항목 | 값 |', '|---|---|', '| 측정 지점 / 프로브 | |', '| 유휴 기준 전압 / 전류 | |', '| 켜지는 순간 최대 변화 (droop) | |', '| 꺼지는 순간 최대 변화 (overshoot) | |',
      '| burst 안 ripple (peak-to-peak) | |', '| ripple 주기 | |', '| 캡처 파일 이름 | |', '', '## 파일', '', '- `run.log`: 실행 출력', '- `nvml.csv`: `nvidia-smi` 100 ms 기록 (시각, 클록 MHz, 전력 W, 사용률 %, 온도 °C)', '']
open(os.path.join(d, 'report.md'), 'w').write('\n'.join(L))
idx = os.path.join(os.path.dirname(d.rstrip('/')), 'index.csv'); new = not os.path.exists(idx)
pb = stat(1, busy); cb = stat(0, busy)
with open(idx, 'a') as f:
    if new: f.write('folder,kind,B,S,burst_ms,gap_ms,seconds,lock_mhz,status,step_us,step_in_burst_us,bursts,steps,nvml_clock_busy_avg_mhz,nvml_power_busy_avg_w,nvml_power_busy_max_w\n')
    f.write(f"{os.path.basename(d.rstrip('/'))},{kind},{B},{S},{burst},{gap},{sec},{lock},{'ok' if ok else 'fail'},{step},{instep},{bursts},{steps},{cb[1]:.0f},{pb[1]:.0f},{pb[2]:.0f}\n")
